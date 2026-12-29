"""Inexact Newton-CG on the posterior mode, with matrix-free Gauss-Newton Hessian actions."""

import numpy as np

import pipt.misc_tools.extract_tools as extract
from pipt.ensembles.adjoint_weights import stack_vjps
from pipt.update_schemes.core import StepReport
from pipt.update_schemes.laplace_prior import apply_cov, apply_precision, prior_cost
from pipt.update_schemes.lowrank_gn import LowRankGN

__all__ = ["LowRankCG"]

#: The damping of ``lowrankgn``, which a line search replaces here.
UNSUPPORTED_ITERATION = ("lambda", "lambda_factor", "lambda_min")


def conjugate_gradients(hessian, precondition, rhs, rel_tolerance, max_iter, reorthogonalize=False):
    """Solve ``H x = rhs`` from zero by CG preconditioned with ``B``; returns the iterate and the iterations taken.

    ``hessian`` applies the symmetric positive definite H and ``precondition``
    B. It stops once the B-norm of the residual, ``sqrt(rᵀ B r)``, is
    ``rel_tolerance`` of that of ``rhs``, or after ``max_iter`` iterations.

    The recurrence of CG keeps a residual B-orthogonal to the earlier ones only
    for one symmetric operator in exact arithmetic. A prior-preconditioned
    Hessian has a few large, well separated eigenvalues, for which rounding
    undoes that within a few tens of iterations, and an action computed by
    sweeps that are solved iteratively is not one symmetric operator at all:
    either way the solve is delayed, or stalls above its tolerance. With
    ``reorthogonalize`` every new residual is made B-orthogonal to all the
    earlier ones explicitly, as hIPPyMFEM's ``CGSolverSteihaug`` does: the
    iterations of exact arithmetic, also for an action that carries an error,
    at the price of two stored vectors an iteration.
    """
    x = np.zeros_like(rhs)
    r = rhs.copy()
    z = precondition(r)
    d = z.copy()
    rz = r @ z
    stop = rel_tolerance**2 * rz
    earlier = [(r.copy(), z, rz)] if reorthogonalize else []
    for iteration in range(1, max_iter + 1):
        Hd = hessian(d)
        alpha = rz / (d @ Hd)
        x += alpha * d
        r -= alpha * Hd
        for r_j, z_j, rz_j in earlier:
            r -= (r @ z_j) / rz_j * r_j
        z = precondition(r)
        rz_next = r @ z
        if rz_next <= stop:
            break
        if reorthogonalize:
            earlier.append((r.copy(), z, rz_next))
        d = z + (rz_next / rz) * d
        rz = rz_next
    return x, iteration


class LowRankCG(LowRankGN):
    r"""Inexact Newton-CG on the posterior mode, then its Laplace approximation.

    A sibling of :class:`~pipt.update_schemes.lowrank_gn.LowRankGN`: the same
    objective, prior, centre and final samples, with another way to the step.
    ``lowrankgn`` takes rows of the Jacobian, one backward sweep each, and
    solves for the step in the space they span. This scheme never holds a row.
    It solves the Gauss-Newton system

    .. math:: (Q + G^\mathsf{T} C_d^{-1} G)\, s = -g

    by conjugate gradients, which only ask for the Hessian applied to a
    vector: a forward (tangent) sweep for :math:`G v`, a backward sweep for
    :math:`G^\mathsf{T} C_d^{-1} (G v)`, and the prior precision :math:`Q v`.
    The prior covariance B preconditions the iteration, so that it works on
    the identity plus a term of rank at most the number of data, and ends
    when the data-informed directions are resolved. Modelled on the
    ``ReducedSpaceNewtonCG`` of hIPPYlib (Villa, Petra and Ghattas 2021),
    with its Gauss-Newton Hessian throughout.

    The CG solve is inexact (Eisenstat and Walker): it stops at a tolerance of
    :math:`\min(\tau, \sqrt{\|g\| / \|g_0\|})`, loose far from the mode and
    tight near it, with the gradient measured in the norm of B. The step is
    then shortened by halving until the objective has fallen by the Armijo
    share of what the gradient promises, at one simulation, of the trial
    centre, an attempt.

    With ``limits`` on the state, a state at a limit that the gradient pushes
    it against is held there for the iteration (the projected Newton method of
    Bertsekas 1982): the CG solve and the gradient's norm are those of the
    other states, and a trial is clipped to the limits.

    The samples are ``lowrankgn``'s, drawn about the final centre from its
    rows of the Jacobian (``energy``, ``max_rank``, ``full_jacobian``).

    Parameters
    ----------
    keys_da : dict
        Parsed ``dataassim`` configuration, with ``scheme = "lowrankcg"`` and
        ``analysis = "laplace"``.
    keys_en : dict
        Parsed ``ensemble`` configuration, as for ``lowrankgn``.
    sim : object
        Forward simulator with the optional ``run_vjp`` and ``run_jvp`` hooks,
        ref :class:`ensemble.protocols.ForwardSimulator`.
    ensemble : optional
        A ready-made collaborator to run on instead of building one.

    Notes
    -----
    Configured through the ``iteration`` block of ``keys_da``. ``max_iter``,
    ``data_misfit_tol``, ``energy``, ``max_rank`` and ``full_jacobian`` are as
    for ``lowrankgn``. In addition:

    ``gradient_tol``
        Converged once the gradient's norm is this share of its first
        (default 1e-6).
    ``cg_coarse_tol``
        The loosest tolerance of a CG solve, :math:`\tau` above (default 0.5).
    ``cg_max_iter``
        Upper bound on the CG iterations of a Newton step, each a forward and
        a backward sweep (default 100).
    ``cg_reorthogonalize``
        Keep the residuals of a CG solve orthogonal explicitly, ref
        :func:`conjugate_gradients` (default true). It matters for long
        solves, and for a simulator whose sweeps are solved iteratively; it
        stores two state vectors per CG iteration.
    ``c_armijo``
        Share of the decrease the gradient promises that a step must achieve
        (default 1e-4).
    ``max_inner_iter``
        Halvings of the step one iteration may make before the run gives up
        (default 10).
    """

    RESTART_ATTRIBUTES = (*LowRankGN.RESTART_ATTRIBUTES, "gradient_norm0")

    def __init__(self, keys_da, keys_en, sim, ensemble=None):
        super().__init__(keys_da, keys_en, sim, ensemble)
        if not hasattr(self.sim, "run_jvp"):
            raise TypeError(
                f"lowrankcg needs a simulator with a run_jvp(state, directions) method; "
                f"{type(self.sim).__name__} has none."
            )
        options = self.keys_da.get("iteration", {})
        unsupported = [key for key in UNSUPPORTED_ITERATION if key in options]
        if unsupported:
            raise NotImplementedError(f"lowrankcg takes a line search, not the damping option(s) {unsupported}.")
        self.gradient_tol = options.get("gradient_tol", 1e-6)
        self.cg_coarse_tol = options.get("cg_coarse_tol", 0.5)
        self.cg_max_iter = options.get("cg_max_iter", 100)
        self.cg_reorthogonalize = extract.is_enabled(options.get("cg_reorthogonalize", True))
        self.c_armijo = options.get("c_armijo", 1e-4)
        self.gradient_norm0 = None

    # ------------------------------------------------------------------
    # The pieces of an iteration
    # ------------------------------------------------------------------
    def _weighted_sensitivity(self, centre, weights):
        """Gᵀ applied to the ``(nd,)`` data weights, at one backward sweep."""
        products = self.sim.run_vjp(centre, self.data_layout.to_frame(weights[:, None]))
        return stack_vjps(products, self.idX, 1)[0]

    def _gradient(self, centre):
        """The gradient of the objective at the centre: Q (x − μ) + Gᵀ C_d⁻¹ (g(x) − d)."""
        residual = self._whiten(self._whiten(self.centre_pred - self.obs_vector), transpose=True)
        gradient = apply_precision(self.prior_blocks, self.centre - self.mu) + self._weighted_sensitivity(centre, residual)
        if not np.isfinite(gradient).all():
            raise ValueError(f"Nonfinite gradient at MAP iteration {self.iteration}.")
        return gradient

    def _hessian_action(self, centre, v):
        """The Gauss-Newton Hessian of the objective applied to ``v``: a forward sweep, then a backward one."""
        directions = {name: v[None, start:stop] for name, (start, stop) in self.idX.items()}
        change = self.data_layout.matrix(self.sim.run_jvp(centre, directions), 1)[:, 0]
        weights = self._whiten(self._whiten(change), transpose=True)
        return apply_precision(self.prior_blocks, v) + self._weighted_sensitivity(centre, weights)

    # ------------------------------------------------------------------
    # The scheme contract
    # ------------------------------------------------------------------
    def update_step(self) -> StepReport:
        """One Newton iteration: a CG solve for the direction, then halve the step until the objective falls enough."""
        centre = self.state_layout.member_dicts(self.centre)[0]
        gradient = self._gradient(centre)
        # A state held at a limit that the gradient pushes it against stays there: the step,
        # and the gradient that measures convergence, are those of the other states.
        limit = self._bounded(np.where(gradient > 0, -np.inf, np.inf))  # on the side the step goes to
        free = (self.centre != limit) | (gradient == 0)

        def precondition(r):
            return free * apply_cov(self.prior_blocks, free * r)

        norm = np.sqrt(gradient @ precondition(gradient))
        if self.gradient_norm0 is None:
            self.gradient_norm0 = norm
        self.prev_data_misfit_mean = self.data_misfit_mean
        if norm <= self.gradient_tol * self.gradient_norm0:
            self._converged = True
            self.conv_msg = f"Gradient norm satisfies |g| <= {self.gradient_tol} |g_0|"
            if not free.all():
                self.conv_msg += f", with {np.sum(~free)} state(s) at their limits"
            return StepReport(accepted=False, state=self.enX, misfit=self.ensemble_misfit)

        step, self.cg_iterations = conjugate_gradients(
            lambda v: free * self._hessian_action(centre, free * v),
            precondition,
            -(free * gradient),
            min(self.cg_coarse_tol, np.sqrt(norm / self.gradient_norm0)),
            self.cg_max_iter,
            self.cg_reorthogonalize,
        )
        if not np.isfinite(step).all():
            raise ValueError(f"Nonfinite Newton step at MAP iteration {self.iteration}.")

        misfit = self._misfit(self.centre_pred)
        objective = prior_cost(self.prior_blocks, self.centre - self.mu) + 0.5 * misfit
        centre_output = self.ensemble.member_outputs[0][0]
        valid_trial = False
        self.step_length = 1.0
        for _ in range(self.max_inner_iter):
            x = self._bounded(self.centre + self.step_length * step)
            forecast, trial_misfit, trial_objective = self._try(x)
            valid_trial = valid_trial or np.isfinite(trial_misfit)
            if trial_objective < objective + self.c_armijo * gradient @ (x - self.centre):
                return self._commit(x, forecast, trial_misfit, misfit)
            self.step_length /= 2
        self._give_up(valid_trial, centre_output)
        return StepReport(accepted=False, state=self.enX, misfit=self.ensemble_misfit)

    def log_columns(self, prior_run: bool = False) -> dict:
        return {"cg": "" if prior_run else self.cg_iterations, "α": "" if prior_run else self.step_length}
