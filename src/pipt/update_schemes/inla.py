"""Hierarchical Bayesian update: a few hyperparameters by numerical integration, the fields given them as a Gaussian."""

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd
from p_tqdm import p_imap
from scipy.linalg import cho_factor, cho_solve, lapack, solve_triangular
from scipy.optimize import minimize
from scipy.special import logsumexp, ndtr
from scipy.stats import chi2, multivariate_t

from misc.structures import PredictedData
from misc.structures.layout import StateLayout, _gen_real_limits, prior_given, prior_links
from pipt.ensembles.adjoint_weights import stack_vjps
from pipt.update_schemes.core import AssimilationScheme, StepReport, restart_options
from pipt.update_schemes.laplace_prior import apply_root, build_prior
from pipt.update_schemes.lowrank_gn import UNSUPPORTED_DATAASSIM, damped_step

__all__ = ["INLA"]

#: The share of the points that is drawn from the prior, and the degrees of freedom of the Student t of the others.
DEFENSIVE, DEGREES = 0.1, 4

#: Levenberg-Marquardt damping of a fit: the first, the factor it changes by, and its bounds.
DAMPING, DAMPING_FACTOR, DAMPING_BOUNDS = 1.0, 10.0, (1e-4, 1e8)

#: Share of its prior variance that the data before it must leave a datum without error, for it to enter the solve.
PIVOT = 1e-10

#: Fits ended at one mode if they are closer than this, in standard deviations of the fields given the data.
APART = 1.0

#: The data of a fit are unmet if data with their errors are as far off less often than this.
UNMET = 1e-3


@dataclass
class Fit:
    """What the data say at one value of the hyperparameters."""

    log_evidence: float
    mean: np.ndarray  # (nd,) of every datum given those observed
    variance: np.ndarray  # (nd,) likewise
    modes: np.ndarray | None  # (k, n) whitened fields where the fits linearised the simulator
    shares: np.ndarray  # (k,) of the evidence, one for each mode
    decrements: np.ndarray  # (k,) what another Gauss-Newton step of each fit expects to gain
    stalled: np.ndarray  # (k,) whether the fits that ended there took no step, with their data unmet


class INLA(AssimilationScheme):
    r"""Integration over the hyperparameters, with the other state variables integrated out as a Gaussian.

    The state has two levels: *hyperparameters* :math:`\theta` and, given them, Gaussian *fields* :math:`x`.
    The posterior is taken apart in the same way,

    .. math:: p(\theta, x \mid d) = p(\theta \mid d)\; p(x \mid \theta, d).

    A hyperparameter acts on the prior of a field, which then names it in place of a number (``range = "r"``,
    or ``var``, ``aniso``, ``angle``), or it is an input of the simulator, such as the position of a fault.
    The scheme is the same for both. For one :math:`\theta` the data are linear in the fields,
    :math:`d = m(\theta) + G(\theta)(x - \mu) + e` with errors of covariance R, or are linearised about the
    mode of :math:`x`. With :math:`S = G B(\theta) G^T` this gives

    .. math:: p(d \mid \theta) = N(d;\, m,\, S + R),

    the mean and variance of every datum given those observed, and the fields given :math:`\theta` and
    :math:`d`: draws of their prior, moved onto the data by :math:`B G^T (S + R)^{-1}`. Data without error are
    met exactly where the simulator offers ``run_moments``. There it may give a datum an infinite variance, as one
    that is not linear in the fields. The draws are then made without that datum, and weighted by how well each
    predicts it.

    A fit starts at the mean of the fields. Where the data are flat in the fields there, it takes no step, and it
    cannot tell fields that say nothing of the data from a start between two modes, as that of :math:`x^2` at
    zero. If the data are unmet as well, the fit has failed. With ``starts`` a point gets fits from other places
    too: its evidence is the sum over the modes that they end at, and its members come from these modes by their
    shares of it. A fit that took no step then stands if another ended at the same place.

    The integral over :math:`\theta` is a sum over points. Hyperparameters whose priors list ``values`` are
    enumerated. Otherwise the points are drawn: a tenth from the prior, the others from a Student t about the
    mode of :math:`p(\theta \mid d)`, and each is weighted by posterior over proposal, so the search for the
    mode decides how many draws the points are worth and not what they converge to. It starts at the best of
    other draws from the prior, a tenth as many as the points. The ensemble takes its members from the points
    by weight.

    This is INLA [1]_ with importance sampling for the hyperparameters [2]_, and for data that are linear in
    the fields it is the exact sampler of [3]_.

    Parameters
    ----------
    keys_da : dict
        Parsed ``dataassim`` configuration, with ``scheme = "inla"`` and ``analysis = "laplace"``.
    keys_en : dict
        Parsed ``ensemble`` configuration. Every hyperparameter needs a ``prior_<name>`` block: ``mean`` and
        ``var``, ``limits`` alone for a uniform prior, or ``values`` with optional ``weights``.
    sim : object
        Forward simulator with ``run_vjp``, and optionally ``run_moments``, ref
        :class:`ensemble.protocols.ForwardSimulator`.
    ensemble : optional
        A ready-made collaborator to run on instead of building one.

    Attributes
    ----------
    points, weights
        The values of each hyperparameter, ``{name: (size, m)}``, and the weights ``(m,)``, which sum to one.
    log_evidence, log_evidence_error
        :math:`\log p(d)`, which compares models of the same data, and its standard error from the sampling, which
        is estimated from the weights and too small where few points carry most of the weight.
    effective_size
        How many independent draws the weighted points are worth. If they are listed and some data weigh the
        draws from them, what these draws are worth.
    marginals
        Per datum the ``mean`` and ``sd`` of what it measures, given all data, without drawing a field, and the
        ``share`` of the variance that comes from the hyperparameters. A datum with infinite variance is
        predicted only. Data that weigh the draws have no marginal, and change the others only by what they
        say of the hyperparameters.

    Notes
    -----
    Configured through the ``inla`` block of ``keys_da``:

    ``hyper``
        Names of the hyperparameters that the simulator takes. Those that a prior names are added. ``[]`` for none.
    ``points``
        Number of points drawn (default 1000).
    ``draws``
        States drawn for each member at the end, where some data weigh them (default 4).
    ``step``
        Finite-difference step in the search for the mode, in prior standard deviations (default 0.01).
    ``tolerance``, ``max_iter``
        A fit ends when the next Gauss-Newton step expects to lower the objective by less than ``tolerance``
        (default 0.001), or after ``max_iter`` iterations (default 40).
    ``starts``
        Fits of each point, an odd number (default 1): the first from the mean of the fields, the others in pairs
        on opposite sides of it. Their directions are drawn. The first pair is as far out as a draw of the prior of
        the fields, by its root mean square, and each further pair one standard deviation more. The same starts
        serve every point.

    The prior of the fields takes the options of ``laplace``, whose ``posterior_samples`` sets the number of
    members at the end. Without ``run_moments`` every point costs a fit, with one backward sweep per datum in
    each of its iterations; ``parallel`` of the simulator runs the fits side by side.

    References
    ----------
    .. [1] Rue, Martino & Chopin (2009). Approximate Bayesian inference for latent Gaussian models by using
       integrated nested Laplace approximations. JRSS B 71(2), 319-392.
    .. [2] Berild, Martino, Gómez-Rubio & Rue (2022). Importance sampling with the integrated nested Laplace
       approximation. JCGS 31(4), 1225-1237.
    .. [3] Fox & Norton (2016). Fast sampling in a linear-Gaussian inverse problem. SIAM/ASA JUQ 4(1), 1191-1218.
    """

    RESULTS = ("points", "weights", "log_evidence", "log_evidence_error", "effective_size", "marginals")
    RESTART_ATTRIBUTES = (*RESULTS, "message", "_converged")
    TAKES_ANY_VARIANCE = True

    def __init__(self, keys_da, keys_en, sim, ensemble=None):
        ensemble = self.build_ensemble(keys_da, keys_en, sim, ensemble)
        # One update is all there is; check_convergence() says whether it can be trusted.
        super().__init__(ensemble, maxiter=1, misfit_tol=0.0, step_tol=0.0, **restart_options(ensemble.keys_da))

        unsupported = [key for key in UNSUPPORTED_DATAASSIM if self.keys_da.get(key)]
        unsupported += [key for key in ("multilevel",) if key in ensemble.keys_en]
        if unsupported:
            raise NotImplementedError(f"inla does not support the option(s) {unsupported}.")
        if not hasattr(self.sim, "run_vjp"):
            raise TypeError(f"inla needs a simulator with a run_vjp(state, weights) method; "
                            f"{type(self.sim).__name__} has none.")

        options = self.keys_da.get("inla", {})
        self.count = options.get("points", 1000)
        self.draws = options.get("draws", 4)
        self.step = options.get("step", 1e-2)
        self.tolerance = options.get("tolerance", 1e-3)
        self.max_iter = options.get("max_iter", 40)
        starts = options.get("starts", 1)
        laplace = self.keys_da.get("laplace", {})
        self.posterior_samples = laplace.get("posterior_samples", self.ne)
        for option, value, least in (("points", self.count, 2), ("draws", self.draws, 1), ("starts", starts, 1),
                                     ("posterior_samples", self.posterior_samples, 1)):
            if type(value) is not int or value < least:
                raise ValueError(f"`{option}` must be a whole number, {least} or more.")
        if starts % 2 == 0:
            raise ValueError("`starts` must be odd: the mean of the fields, and pairs on opposite sides of it.")
        self.lam = 0.0  # read by QA/QC
        self.message, self._converged = "", False
        for name in self.RESULTS:
            setattr(self, name, None)

        self._split_state(options.get("hyper"), laplace, "importstate" in ensemble.keys_en)
        self._read_errors()
        # Where the fits start, whitened: no pair so near the mean that it finds what the mean finds
        draws = self.ensemble.rng.randn(starts // 2, len(self.mean))
        draws *= ((np.sqrt(len(self.mean)) + np.arange(len(draws))) / np.linalg.norm(draws, axis=1))[:, None]
        self.starts = np.vstack([np.zeros(len(self.mean)), draws, -draws])
        self.ensemble.prior_enX = self.enX.copy()

    def _split_state(self, hyper, laplace, imported):
        """Tell the hyperparameters from the fields, and build what is fixed of their priors."""
        info, links = self.prior_info, prior_links(self.prior_info)
        named = set().union(*links.values())
        if hyper is None and not named:
            raise ValueError("inla needs the names of the hyperparameters in `hyper`, [] for none.")
        hyper = named.union([hyper] if isinstance(hyper, str) else hyper or ())
        if hyper - info.keys():
            raise ValueError(f"The hyperparameter(s) {sorted(hyper - info.keys())} are no state variables.")

        self.ensemble.enX = np.asarray(self.enX, dtype=float)
        self.hyper_rows, self.hyper_layout = self._part(name for name in self.idX if name in hyper)
        self.field_rows, self.field_layout = self._part(name for name in self.idX if name not in hyper)
        if not self.field_rows.size:
            raise ValueError("inla needs a state variable that is not a hyperparameter.")

        listed = [name for name in self.hyper_layout.variables if "values" in info[name]]
        self.enumerated = len(listed) == len(hyper)
        if listed and not self.enumerated:
            raise NotImplementedError(f"inla enumerates `values` or draws points, not both: {listed} have `values`.")
        gaussian = {n: r for n, r in self.hyper_layout.indices.items() if "variance" in info[n]}
        self.uniform = hyper - gaussian.keys() - set(listed)
        without = [name for name in self.uniform if info[name].get("limits") is None]
        if without:
            raise ValueError(f"The hyperparameter(s) {without} need a prior: `mean` and `var`, `limits`, or `values`.")
        self.hyper_mean, self.hyper_blocks = build_prior(
            self.enX[self.hyper_rows], StateLayout(gaussian), info, {}, False, False)

        limited = [n for n in self.field_layout.variables if info[n].get("limits") is not None]
        if limited:
            raise NotImplementedError(f"inla takes a Gaussian prior for the fields; {limited} have `limits`.")
        self.linked = StateLayout({n: r for n, r in self.field_layout.indices.items() if links[n]})
        self.dense = {"max_dense_size": laplace.get("max_dense_size", 4096)}
        for name, (start, stop) in self.linked.indices.items():
            if imported or stop - start > self.dense["max_dense_size"]:
                raise NotImplementedError(f"prior_{name} names a hyperparameter: {name} cannot be imported, "
                                          f"nor have more than `max_dense_size` cells.")
        free = StateLayout({n: r for n, r in self.field_layout.indices.items() if not links[n]})
        self.mean, self.blocks = build_prior(
            self.enX[self.field_rows], free, info, laplace, imported, not self.ensemble.disable_tqdm)
        for name in self.linked.variables:
            self.mean[self.linked.rows(name)] = info[name]["mean"]
        # A simulator cannot integrate over a prior that it does not know.
        self.linear = hasattr(self.sim, "run_moments") and not self.linked.indices

    def _part(self, names):
        """Where the variables ``names`` are in the state, and their layout on their own."""
        rows = {name: np.arange(*self.idX[name]) for name in names}
        stops = np.cumsum([len(some) for some in rows.values()], dtype=int)
        layout = StateLayout({name: (stop - len(some), stop) for (name, some), stop in zip(rows.items(), stops, strict=True)})
        return np.concatenate([np.empty(0, dtype=int), *rows.values()]), layout

    def _read_errors(self):
        """Sort the data by their errors: none, some, or so large that the datum is only predicted."""
        variance = self.obs_variance
        if np.any(variance < 0):
            raise ValueError("inla needs data variances that are zero or positive.")
        self.exact, self.uncertain = variance == 0, (variance > 0) & np.isfinite(variance)
        full = getattr(self.ensemble, "cov_data", None)
        self.error = np.diag(variance) if full is None or np.ndim(full) == 1 else full
        self.solved = None  # the rows to solve for: of data without error, those that others do not determine
        self.slack = np.zeros(len(variance))  # by how much a datum without error may be missed
        self.apart = np.zeros(len(variance), dtype=bool)  # data that are not linear in the fields, and weigh the draws
        if not self.linear:
            if self.exact.any():
                raise ValueError(f"inla needs run_moments of the simulator, and no prior that names a hyperparameter, for "
                                 f"data without error, such as {self._name(np.argmax(self.exact))}.")
            if self.sim.input_dict.get("hpc", False):
                raise NotImplementedError("inla runs its fits on the local machine, not with `hpc`.")
            self._solve_for(np.flatnonzero(self.uncertain))

    def _name(self, row):
        """How messages call the datum in ``row`` of the data vector."""
        cell = next(cell for cell in self.data_layout.rows if cell.start <= row < cell.stop)
        return f"{cell.datatype} at {cell.label}" + (f", entry {row - cell.start}" if cell.size > 1 else "")

    # ------------------------------------------------------------------
    # From standard normal numbers to a state
    # ------------------------------------------------------------------
    def _theta(self, u):
        """The hyperparameters ``(m, k)`` that the standard normal numbers ``u`` stand for under their prior."""
        theta = self.hyper_mean + apply_root(self.hyper_blocks, u.T).T
        for name in self.hyper_layout.variables:
            limits, rows = self.prior_info[name].get("limits"), self.hyper_layout.rows(name)
            if limits is None:
                continue
            ends = _gen_real_limits(limits, 0)
            if name in self.uniform:
                theta[:, rows] = ends["lower"] + (ends["upper"] - ends["lower"]) * ndtr(u[:, rows])
            else:  # as gen_real draws them
                theta[:, rows] = np.clip(theta[:, rows], ends["lower"], ends["upper"])
        return theta

    def _field_prior(self, theta):
        """Roots of the prior covariance of the fields given ``theta``; ``ValueError`` if it has none."""
        if not self.linked.indices:
            return self.blocks
        values = {name: theta[start] for name, (start, _) in self.hyper_layout.indices.items()}
        info = {name: prior_given(self.prior_info[name], values) for name in self.linked.variables}
        return self.blocks + build_prior(self.enX[self.field_rows], self.linked, info, self.dense, False, False)[1]

    def _states(self, theta, blocks, z):
        """The state, or one a column, of the hyperparameters ``theta`` and the whitened fields ``z``."""
        states = np.empty((len(self.enX), *z.shape[1:]))
        states.T[..., self.hyper_rows] = theta
        states.T[..., self.field_rows] = self.mean + apply_root(blocks, z).T
        return states

    # ------------------------------------------------------------------
    # The simulator, one state at a time
    # ------------------------------------------------------------------
    def _each(self, function, *arguments):
        """Iterate over ``function`` of each set of arguments and its number, side by side if the simulator runs in parallel."""
        parallel, count = int(self.sim.input_dict.get("parallel", 1)), len(arguments[0])
        if parallel > 1 and count > 1:
            return p_imap(function, *arguments, range(count), num_cpus=parallel, disable=self.ensemble.disable_tqdm)
        return map(function, *arguments, range(count))

    def _simulate(self, state, index=0):
        """The data ``(nd,)`` that one state predicts, or ``None`` if its simulation failed."""
        return self._read(self.sim.run_fwd_sim(self.ensemble._simulator_input(state[:, None], 1)[0], index))

    def _read(self, output):
        """The data ``(nd,)`` in what the simulator returned, or ``None`` if it failed. Data set apart may be missing."""
        if output is False:
            return None
        if getattr(self.sim, "compute_adjoints", False):
            output = output[0]
        predicted = PredictedData.from_members(self.data_layout, [output], position=self.ensemble._record_positions())
        predicted = predicted.matrix[:, 0]
        return predicted if np.isfinite(predicted[~self.apart]).all() else None

    def _pull(self, state, blocks, weights):
        """The gradients of weighted sums of the data, a column of ``weights`` each, in the whitened fields."""
        member = self.ensemble._simulator_input(state[:, None], 1)[0]
        products = self.sim.run_vjp(member, self.data_layout.to_frame(weights))
        products = {name: products[name] for name in self.field_layout.variables}
        return apply_root(blocks, stack_vjps(products, self.field_layout.indices, weights.shape[1]).T, transpose=True)

    # ------------------------------------------------------------------
    # Inner part: the fields and the data given the hyperparameters
    # ------------------------------------------------------------------
    def _moments(self, thetas):
        """For each row of ``thetas`` the mean and covariance of the data under the prior of the fields, or ``None``.

        A fit adds the point it linearised the simulator at, and what it had left to gain.
        """
        if self.linear:
            states = self.hyper_layout.member_dicts(thetas.T)
            return map(self._set_apart, self.sim.run_moments(states, self.data_layout.to_frame(np.eye(self.data_layout.nd))))
        return self._each(self._fit, thetas)

    def _set_apart(self, moments):
        """What ``run_moments`` returned for one point, with zeros for the data of infinite variance: they weigh the draws."""
        if moments is None:
            return None
        mean, cov = (np.array(part, dtype=float) for part in moments)
        apart = np.isinf(np.diag(cov))
        if self.solved is None:
            self.apart = apart
            if (apart & self.exact).any():
                raise ValueError(f"{self._name(np.argmax(apart & self.exact))} has no error, so it must be linear in the "
                                 f"fields, but run_moments gives it an infinite variance.")
        elif (apart != self.apart).any():
            raise ValueError("run_moments must give the same data an infinite variance at every point.")
        mean[apart] = cov[apart] = cov[:, apart] = 0.0
        return mean, cov

    def _fit(self, theta, index=0):
        """The modes of the fields given ``theta`` that the fits from the starts end at, and the data about each."""
        try:
            blocks = self._field_prior(theta)
        except ValueError:  # no covariance has these hyperparameters
            return None
        ends = [self._descend(theta, blocks, self.starts[0], index)]
        if ends[0] is None:
            return None
        ends += filter(None, (self._descend(theta, blocks, start, index) for start in self.starts[1:]))
        modes = []  # the best of the fits that ended at each
        for _, A, moments in sorted(ends, key=lambda end: end[0]):
            for B, best in modes:
                step = moments[2] - best[2]
                if step @ step + np.sum((B @ step)**2) < APART**2:
                    best[4] &= moments[4]  # a fit that came there from elsewhere shows that it is a mode
                    break
            else:
                modes.append((A, moments))
        return [moments for _, moments in modes]

    def _descend(self, theta, blocks, z, index):
        """Levenberg-Marquardt on the whitened fields from ``z``: the cost and the whitened Jacobian at its end, and the
        moments of the data about it with the end, what is left to gain and whether it stalled; ``None`` if ``z`` fails."""
        def whitened(values):
            return solve_triangular(self.error_root, values[self.solved], lower=True)

        damping = DAMPING
        state = self._states(theta, blocks, z)
        predicted = self._simulate(state, index)
        if predicted is None:
            return None
        for iteration in range(self.max_iter + 1):
            jacobian = self._pull(state, blocks, np.eye(len(predicted))).T
            A, residual = whitened(jacobian), whitened(predicted - self.obs_vector)
            cost = 0.5 * (residual @ residual + z @ z)
            gradient, gram = A.T @ residual + z, A @ A.T
            decrement = -0.5 * gradient @ damped_step(gradient, A, A.T, gram, 0.0)
            if decrement < self.tolerance or iteration == self.max_iter:
                break
            while damping <= DAMPING_BOUNDS[1]:
                trial = z + damped_step(gradient, A, A.T, gram, damping)
                trial_state = self._states(theta, blocks, trial)
                trial_predicted, trial_cost = self._simulate(trial_state, index), np.inf
                if trial_predicted is not None:
                    residual = whitened(trial_predicted - self.obs_vector)
                    trial_cost = 0.5 * (residual @ residual + trial @ trial)
                if trial_cost < cost:
                    break
                damping *= DAMPING_FACTOR
            else:
                break
            z, state, predicted = trial, trial_state, trial_predicted
            damping = max(damping / DAMPING_FACTOR, DAMPING_BOUNDS[0])
        stalled = iteration == 0 and decrement < self.tolerance and chi2.sf(2 * cost - z @ z, len(self.solved)) < UNMET
        return cost, A, [predicted - jacobian @ z, jacobian @ jacobian.T, z, decrement, stalled]

    def _evaluate(self, thetas):
        """A :class:`Fit` for each row of ``thetas``, or ``None`` where the hyperparameters are not possible."""
        fits = []
        for theta, moments in zip(thetas, self._moments(thetas), strict=True):
            fit = None
            if moments is not None:
                if self.solved is None:
                    self._choose_rows(theta, *moments)
                try:
                    fit = self._condition(*moments) if self.linear else summed([self._condition(*m) for m in moments])
                except ValueError:  # data without error that coincide here, or moments that are not finite
                    pass
                else:
                    fit = None if self._missed(fit.mean).size else fit
            fits.append(fit)
        return fits

    def _condition(self, mean, cov, mode=None, decrement=0.0, stalled=False):
        """The :class:`Fit` for data with this mean and covariance under the prior of the fields."""
        rows = self.solved
        factor = np.linalg.cholesky(cov[np.ix_(rows, rows)] + self.solved_error)
        half = solve_triangular(factor, self.obs_vector[rows] - mean[rows], lower=True)
        gain = solve_triangular(factor, cov[rows], lower=True)
        log_evidence = -0.5 * half @ half - np.sum(np.log(np.diag(factor))) - 0.5 * len(rows) * np.log(2 * np.pi)
        return Fit(log_evidence, mean + gain.T @ half, np.maximum(np.diag(cov) - np.sum(gain**2, axis=0), 0.0),
                   None if mode is None else mode[None], np.ones(1), np.array([decrement]), np.array([stalled]))

    # ------------------------------------------------------------------
    # Data without error
    # ------------------------------------------------------------------
    def _solve_for(self, rows):
        """Take ``rows`` of the data vector as those to solve for."""
        self.solved = rows
        self.left_out = np.setdiff1d(np.flatnonzero(self.exact), rows)
        self.solved_error = self.error[np.ix_(rows, rows)]
        self.error_root = np.zeros_like(self.solved_error)
        uncertain = np.flatnonzero(self.uncertain[rows])
        block = np.ix_(uncertain, uncertain)
        self.error_root[block] = np.linalg.cholesky(self.solved_error[block])

    def _missed(self, mean):
        """The rows left out of the solve that data with this ``mean`` do not meet all the same."""
        return self.left_out[np.abs(mean - self.obs_vector)[self.left_out] > self.slack[self.left_out]]

    def _choose_rows(self, theta, mean, cov):
        """Once, at the first possible ``theta``: check ``run_moments``, and leave out data that others determine."""
        self._check_moments(theta, mean, cov)
        sd = np.sqrt(np.diag(cov))
        self.slack = 1e-6 * sd + 1e-9 * np.abs(self.obs_vector)
        rows = np.flatnonzero(self.exact & (sd > 0))
        if rows.size:
            _, order, rank, _ = lapack.dpstrf(cov[np.ix_(rows, rows)] / np.outer(sd[rows], sd[rows]), tol=PIVOT, lower=1)
            rows = rows[order[:rank] - 1]
        self._solve_for(np.sort(np.concatenate([rows, np.flatnonzero(self.uncertain & ~self.apart)])))
        fit = self._condition(mean, cov)
        for row in self._missed(fit.mean)[:1]:
            like = ""
            if sd[row] > 0:
                other = self.solved[np.argmax(np.abs(cov[row, self.solved]) / np.maximum(sd[self.solved], 1e-300))]
                like = f" It is most correlated with {self._name(other)}."
            raise ValueError(f"{self._name(row)} has no error and cannot be met together with the other data, which put it "
                             f"{fit.mean[row] - self.obs_vector[row]:+.3g} off.{like} Remove one or give it an error.")

    def _check_moments(self, theta, mean, cov):
        """Compare ``run_moments`` with two runs of the simulator: at the mean of the fields, and beside it."""
        weights = self.ensemble.rng.randn(len(mean)) / np.sqrt(np.maximum(np.diag(cov), 1e-300))
        weights[np.diag(cov) <= 0] = 0.0
        centre = self._states(theta, self.blocks, np.zeros(len(self.mean)))
        beside = self._states(theta, self.blocks, self._pull(centre, self.blocks, weights[:, None])[:, 0])
        centre, beside = self._simulate(centre), self._simulate(beside)
        if centre is None or beside is None:
            raise RuntimeError("run_moments takes hyperparameters as possible that the simulator cannot run.")
        off = np.maximum(np.abs(centre - mean), np.abs(beside - centre - cov @ weights))
        off[self.apart] = 0.0
        scale = np.sqrt(np.diag(cov) + np.where(self.uncertain, np.diag(self.error), 0.0))
        worst = np.argmax(off - 1e-4 * scale)
        if off[worst] > 1e-4 * scale[worst] + 1e-9 * np.abs(mean).max():
            raise ValueError(f"run_moments does not match run_fwd_sim and run_vjp: {self._name(worst)} is {off[worst]:.3g} "
                             f"off. The data must be linear in the fields, whose prior must be that of the config.")

    # ------------------------------------------------------------------
    # Outer part: points of the hyperparameters
    # ------------------------------------------------------------------
    def _enumerate(self):
        """Every combination of the listed values, the log of its prior, and its :class:`Fit`."""
        infos = [self.prior_info[name] for name in self.hyper_layout.variables]
        values = [np.ravel(info["values"]) for info in infos]
        weights = [np.ravel(info.get("weights", np.ones(len(v)))) for info, v in zip(infos, values, strict=True)]
        prior = np.array([np.prod(w) for w in product(*(w / w.sum() for w in weights))])
        thetas = np.array(list(product(*values)), dtype=float).reshape(len(prior), len(infos))
        with np.errstate(divide="ignore"):
            return thetas, np.log(prior), self._evaluate(thetas)

    def _draw_points(self):
        """Points from the prior and about the mode, the log of prior over proposal and number, and their fits."""
        rng, size = self.ensemble.rng, len(self.hyper_rows)
        first = max(round(DEFENSIVE * self.count), 1)
        # These draws choose the proposal, so they are not summed as well: the sum would miss the modes that they missed
        trial = rng.randn(first, size)
        logs = log_evidences(self._evaluate(self._theta(trial))) - 0.5 * np.sum(trial**2, axis=1)
        if not np.isfinite(logs).any():
            raise ValueError(f"None of {first} prior draws of the hyperparameters is possible; more `points` may find one.")
        centre, scale = self._mode(trial[np.argmax(logs)])

        steps = rng.randn(self.count - first, size) @ np.linalg.cholesky(scale).T
        steps *= np.sqrt(DEGREES / np.sum(rng.randn(len(steps), DEGREES)**2, axis=1))[:, None]
        u = np.vstack([rng.randn(first, size), centre + steps])
        fits = self._evaluate(self._theta(u))
        normal = -0.5 * np.sum(u**2, axis=1) - 0.5 * size * np.log(2 * np.pi)
        student = multivariate_t(centre, scale, df=DEGREES).logpdf(u)
        share = first / len(u)
        proposal = np.logaddexp(np.log(share) + normal, np.log1p(-share) + student)
        return self._theta(u), normal - proposal - np.log(len(u)), fits

    def _mode(self, start):
        """The mode of the posterior of the standard normal hyperparameters, and their covariance about it."""
        size = len(start)
        steps = self.step * np.vstack([np.zeros(size), np.eye(size), -np.eye(size)])

        def objective(u):
            logs = log_evidences(self._evaluate(self._theta(u + steps))) - 0.5 * np.sum((u + steps)**2, axis=1)
            if not np.isfinite(logs[0]):
                return np.inf, np.zeros(size)
            logs = np.where(np.isfinite(logs), logs, logs[0])  # no slope towards what is not possible
            return -logs[0], (logs[size + 1:] - logs[1:size + 1]) / (2 * self.step)

        found = minimize(objective, start, jac=True, method="BFGS", options={"gtol": 1e-2})
        # No wider than the prior, which adds one to the curvature
        values, axes = np.linalg.eigh(found.hess_inv)
        return found.x, (axes * np.clip(values, 1e-12, 1.0)) @ axes.T

    # ------------------------------------------------------------------
    # The scheme contract
    # ------------------------------------------------------------------
    def score(self, pred_data=None):
        """The misfit of the data with an error, against the observations as they are: nothing here perturbs them."""
        pred = self._as_matrix(self.pred_data if pred_data is None else pred_data)
        return self._misfit(pred, np.flatnonzero(self.uncertain))[0]

    def _misfit(self, pred, rows):
        """The misfit of the ``rows`` of each column of ``pred``, and the log of the determinant of 2π times their errors."""
        error, residual = self.error[np.ix_(rows, rows)], pred[rows] - self.obs_vector[rows, None]
        return np.sum(residual * np.linalg.solve(error, residual), axis=0), np.linalg.slogdet(2 * np.pi * error)[1]

    def update_step(self) -> StepReport:
        """Weigh the points of the hyperparameters, and draw the members from them."""
        self.prev_data_misfit_mean = self.data_misfit_mean
        thetas, logs, fits = self._enumerate() if self.enumerated else self._draw_points()
        logs = logs + log_evidences(fits)
        if not np.isfinite(logs).any():
            raise ValueError("None of the points of the hyperparameters is possible.")
        self.points = self.hyper_layout.to_dict(thetas.T)
        self.log_evidence = float(logsumexp(logs))
        self.weights = np.exp(logs - self.log_evidence)
        self.effective_size, self.log_evidence_error = worth(self.weights)
        if self.enumerated:
            self.log_evidence_error = 0.0

        # shortcut: holds all `draws` of a member at once; make the chosen ones anew if the fields are too large for that
        count, weighed = self.posterior_samples, (self.apart & self.uncertain).any()
        chosen = self._resample(self.weights, count * self.draws if weighed else count)
        states = self._draw_states(thetas, fits, chosen)
        if weighed:
            states = states[:, self._weigh(states, chosen)]
        self.ensemble.forecast(states, member_count=count)
        self._check_members()

        used = np.flatnonzero(self.weights)
        self.marginals = self._mixture(self.weights[used], [fits[i] for i in used])
        why_stop = self._judge([fits[i] for i in used], self.weights[used], count)
        return StepReport(accepted=True, state=states, misfit=self.score(), why_stop=why_stop)

    def _mixture(self, weights, fits):
        """The marginals of the data: mixtures over the points."""
        means = np.array([fit.mean for fit in fits])
        mean = weights @ means
        between = weights @ (means - mean)**2
        total = between + weights @ np.array([fit.variance for fit in fits])
        cells = [(cell.label, cell.datatype) for cell in self.data_layout.rows for _ in range(cell.size)]
        labels, datatypes = zip(*cells)
        share = np.divide(between, total, out=np.zeros_like(total), where=total > 0)
        found = pd.DataFrame({"label": labels, "datatype": datatypes, "mean": mean, "sd": np.sqrt(total), "share": share})
        found.loc[self.apart, ["mean", "sd", "share"]] = np.nan
        return found

    def _resample(self, weights, count):
        """``count`` numbers of the ``weights``, each as often as its weight says, rounded up or down."""
        rng = self.ensemble.rng
        positions = (rng.uniform() + np.arange(count)) / count
        last = np.flatnonzero(weights)[-1]
        return rng.permutation(np.minimum(np.searchsorted(np.cumsum(weights), positions, side="right"), last))

    def _draw_states(self, thetas, fits, chosen):
        """A state for each of the points ``chosen``, about the modes of its fit by their shares."""
        rng, points, modes, groups = self.ensemble.rng, [], [], []
        for point in np.unique(chosen):
            members, shares = np.flatnonzero(chosen == point), fits[point].shares
            which = self._resample(shares, len(members)) if len(shares) > 1 else np.zeros(len(members), dtype=int)
            for mode in np.unique(which):
                points.append(point)
                modes.append(None if fits[point].modes is None else fits[point].modes[mode])
                groups.append(members[which == mode])
        z = (rng.randn(len(self.mean), len(group)) for group in groups)
        errors = (rng.randn(len(self.solved), len(group)) for group in groups)
        # shortcut: a linear simulator runs one draw after another, twice; let it run in parallel if that takes long
        drawn = (map if self.linear else self._each)(self._sample, thetas[points], modes, z, errors)
        states = np.empty((len(self.enX), len(chosen)))
        for group, some in zip(groups, drawn, strict=True):
            states[:, group] = some
        return states

    def _weigh(self, states, chosen):
        """The numbers of the members among the drawn ``states``, by what the data set apart say of each."""
        outputs = self._each(self.sim.run_fwd_sim, self.ensemble._simulator_input(states, states.shape[1]))
        failed = np.full(self.data_layout.nd, np.nan)
        predicted = np.column_stack([failed if found is None else found for found in map(self._read, outputs)])
        misfit, scale = self._misfit(predicted, np.flatnonzero(self.uncertain))
        drawn_misfit, drawn_scale = self._misfit(predicted, np.flatnonzero(self.uncertain & ~self.apart))
        logs = 0.5 * (drawn_misfit + drawn_scale - misfit - scale)
        logs[~np.isfinite(logs)] = -np.inf
        total = logsumexp(logs)
        if not np.isfinite(total):
            raise ValueError(f"None of {len(logs)} draws is possible for the data that weigh them; more `draws` may give one.")
        weights = np.exp(logs - total)
        self.weights = np.bincount(chosen, weights, len(self.weights))
        self.log_evidence += float(total - np.log(len(logs)))
        # Draws of one point share its hyperparameters, so they count as one where the points were drawn as well
        self.effective_size, self.log_evidence_error = worth(weights if self.enumerated else self.weights)
        return self._resample(weights, self.posterior_samples)

    def _sample(self, theta, mode, z, error, index=0):
        """States given ``theta`` and the data: the free draws ``z`` of the fields, moved onto the data with their ``error``.

        The data are those of ``run_moments``, or are linearised about the ``mode`` of a fit.
        """
        blocks = self._field_prior(theta)
        if mode is None:
            mean, cov = next(iter(self._moments(theta[None])))
            state = self._states(theta, blocks, np.zeros(len(self.mean)))

            def predict(z):
                found = [self._simulate(column) for column in self._states(theta, blocks, z).T]
                if any(one is None for one in found):
                    raise RuntimeError("The simulator failed at hyperparameters that run_moments takes as possible.")
                return np.column_stack(found)

            def pull(weights):
                return self._pull(state, blocks, weights)
        else:
            state = self._states(theta, blocks, mode)
            jacobian = self._pull(state, blocks, np.eye(self.data_layout.nd)).T
            mean, cov = self._simulate(state, index) - jacobian @ mode, jacobian @ jacobian.T

            def predict(z):
                return mean[:, None] + jacobian @ z

            def pull(weights):
                return jacobian.T @ weights

        rows, error = self.solved, self.error_root @ error
        factor = cho_factor(cov[np.ix_(rows, rows)] + self.solved_error, lower=True)
        for _ in range(2):  # the second pass takes away what rounding left of the first
            weights = np.zeros((self.data_layout.nd, z.shape[1]))
            weights[rows] = cho_solve(factor, self.obs_vector[rows, None] - predict(z)[rows] - error)
            z, error = z + pull(weights), error + self.solved_error @ weights[rows]
        return self._states(theta, blocks, z)

    def _check_members(self):
        """Raise if a member misses a datum without error."""
        rows = np.flatnonzero(self.exact)
        if rows.size:
            off = np.abs(self.pred_data.matrix[rows] - self.obs_vector[rows, None]).max(axis=1)
            worst = np.argmax(off / self.slack[rows])
            if off[worst] > self.slack[rows[worst]]:
                raise RuntimeError(f"A member misses {self._name(rows[worst])}, which has no error, by {off[worst]:.3g}: "
                                   f"the simulator is not linear in the fields.")

    def _judge(self, fits, weights, count):
        """Set the message and whether the run succeeded; returns what speaks against it."""
        shares = np.concatenate([weight * fit.shares for weight, fit in zip(weights, fits, strict=True)])
        decrements = np.concatenate([fit.decrements for fit in fits])
        loose, stalled = shares @ (decrements >= self.tolerance), shares @ np.concatenate([fit.stalled for fit in fits])
        sampled = not self.enumerated or (self.apart & self.uncertain).any()
        why = {"few_points": sampled and self.effective_size < count, "unfinished_fits": bool(loose > 0.01),
               "stalled_fits": bool(stalled > 0.01)}
        self._converged = not any(why.values())
        self.message = (f"{len(self.weights)} points worth {self.effective_size:.0f}, "
                        f"log evidence {self.log_evidence:.3f} ± {self.log_evidence_error:.3f}")
        if why["few_points"]:
            self.message += f"; worth less than {count} members, so give more `points`" + (" or `draws`" if self.apart.any() else "")
        if why["unfinished_fits"]:
            self.message += (f"; {100 * loose:.0f} % of the weight is on fits that ended with up to "
                             f"{decrements.max():.2g} to gain, `tolerance` is {self.tolerance:g}")
        if why["stalled_fits"]:
            self.message += (f"; {100 * stalled:.0f} % of the weight is on fits that ended where they began with their "
                             f"data unmet, so give more `starts`")
        return why

    def check_convergence(self) -> bool:
        return self._converged

    def log_columns(self, prior_run: bool = False) -> dict:
        return {"points": "" if prior_run else len(self.weights), "worth": "" if prior_run else self.effective_size,
                "log evidence": "" if prior_run else self.log_evidence}

    def after_loop(self, converged: bool) -> None:
        """Say what the update came to: that it was the only one is no reason to stop."""
        self.conv_msg = self.message
        self.why_stop.pop("maxiter", None)
        super().after_loop(converged)

    def _finalize(self, converged: bool):
        self.results.update({name: getattr(self, name) for name in self.RESULTS})
        return super()._finalize(converged)


def log_evidences(fits):
    """The log evidence of each fit, minus infinity where there is none."""
    return np.array([-np.inf if fit is None else fit.log_evidence for fit in fits])


def summed(fits):
    """One :class:`Fit` for those about the modes of the fields at one point: its evidence is the sum of theirs."""
    if len(fits) == 1:
        return fits[0]
    logs, means = log_evidences(fits), np.array([fit.mean for fit in fits])
    total = logsumexp(logs)
    shares = np.exp(logs - total)
    mean = shares @ means
    variance = shares @ (np.array([fit.variance for fit in fits]) + (means - mean)**2)
    modes, decrements, stalled = (np.concatenate([getattr(fit, name) for fit in fits])
                                  for name in ("modes", "decrements", "stalled"))
    return Fit(float(total), mean, variance, modes, shares, decrements, stalled)


def worth(weights):
    """How many independent draws ``weights`` that sum to one are worth, and the relative error of their mean before that."""
    return float(1 / np.sum(weights**2)), float(np.sqrt(len(weights)) * weights.std(ddof=1)) if len(weights) > 1 else 0.0
