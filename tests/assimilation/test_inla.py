"""inla against the posterior of small hierarchical models, integrated on a fine grid of the hyperparameters."""

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.optimize import minimize
from scipy.special import logsumexp, ndtr
from scipy.stats import norm

from misc.structures import PETDataFrame
from pipt import INLA

NE = 400
INF = np.inf


class Simulator:
    """One datum per index. A state variable that it does not know is an error, as it is for real simulators."""

    names = ("x",)

    def __init__(self, nd, parallel=1):
        self.input_dict = {"reporttype": "index", "reportpoint": list(range(nd)), "datatype": ["value"], "parallel": parallel}
        self.true_order = ["index", list(range(nd))]
        self.datatype = ["value"]

    def run_fwd_sim(self, state, member_index, *args, **kwargs):
        assert set(state) == set(self.names)
        return [{"value": np.array([y])} for y in self.predict(state)]

    def run_vjp(self, state, weights):
        assert set(state) == set(self.names)
        return {self.names[-1]: np.stack(list(weights["value"])).T @ self.jacobian(state)}


def run(sim, data, variance, priors, inla=None, **extra):
    """The scheme after its run, and the result; ``variance`` may be a covariance."""
    index = pd.Index(range(len(data)), name="index")
    PETDataFrame(pd.DataFrame({"value": np.asarray(data, dtype=float)}, index=index)).to_pickle("data.pkl")
    np.savez("cov.npz", variance)
    errors = [["abs", float(v)] if np.ndim(v) == 0 else ["cd", "cov.npz"] for v in variance]
    PETDataFrame(pd.DataFrame({"value": errors}, index=index)).to_pickle("var.pkl")
    keys_da = {"scheme": "inla", "analysis": "laplace", "obsname": "index", "datatype": ["value"], "nosave": True,
               "data": "data.pkl", "datavar": "var.pkl", "inla": inla or {}, **extra}
    keys_en = {"ne": NE, "state": list(priors), "seed": 1, "disable_tqdm": True, "save_prior": False,
               **{f"prior_{name}": prior for name, prior in priors.items()}}
    scheme = INLA(keys_da, keys_en, sim)
    return scheme, scheme.run_assimilation()


def reference(moments, log_weights, data, variance):
    """log p(d), the weights of the points, and the mean, sd and share of every datum, from ``(mean, cov)`` a point."""
    R = np.diag(variance) if np.ndim(variance) == 1 else variance
    seen = np.isfinite(np.diag(R))
    logs, means, variances = [], [], []
    for mean, cov in moments:
        S = cov[np.ix_(seen, seen)] + R[np.ix_(seen, seen)]
        residual, gain = data[seen] - mean[seen], np.linalg.solve(S, cov[seen]).T
        logs.append(-0.5 * (residual @ np.linalg.solve(S, residual) + np.linalg.slogdet(2 * np.pi * S)[1]))
        means.append(mean + gain @ residual)
        variances.append(np.diag(cov) - np.sum(gain * cov[:, seen], axis=1))
    logs = np.array(logs) + log_weights
    weights = np.exp(logs - logsumexp(logs))
    mean = weights @ np.array(means)
    between = weights @ (np.array(means) - mean)**2
    total = weights @ np.array(variances) + between
    return logsumexp(logs), weights, mean, np.sqrt(total), between / np.where(total > 0, total, 1.0)


# ----------------------------------------------------------------------
# Hyperparameters of PET's prior: the angle and the range of a field
# ----------------------------------------------------------------------
SHAPE = (6, 5)
FIELD = {"vario": "exp", "mean": [1.0] * 30, "var": 2.0, "range": 1.5, "aniso": 4.0, "grid": [*SHAPE, 1]}
G = np.random.default_rng(0).standard_normal((8, 30))
FIELD_DATA, FIELD_VARIANCE = G @ (1 + np.sin(np.arange(30))), np.array([0.01, 0.1, 0.5, 1.0, 0.1, 0.2, 0.3, INF])


class Linear(Simulator):
    def predict(self, state):
        return G @ state["x"]

    def jacobian(self, state):
        return G


def covariance(angle, reach=1.5):
    """The field's covariance: its long axis turned ``angle`` degrees clockwise from the first axis of the grid."""
    x, y = (axis.ravel() for axis in np.meshgrid(*map(np.arange, SHAPE), indexing="ij"))
    dx, dy, a = x - x[:, None], y - y[:, None], np.deg2rad(angle)
    lag = np.hypot((dx * np.cos(a) - dy * np.sin(a)) / 4.0, dx * np.sin(a) + dy * np.cos(a))
    return 2.0 * np.exp(-3 * (lag / reach)**1.9)


def test_the_listed_angles_of_a_field_are_enumerated():
    angles, prior = np.array([0.0, 30.0, 90.0, 120.0]), np.array([0.4, 0.3, 0.2, 0.1])
    scheme, result = run(Linear(8), FIELD_DATA, FIELD_VARIANCE,
                         {"a": {"values": list(angles), "weights": list(10 * prior)}, "x": {**FIELD, "angle": "a"}})
    covariances = [covariance(angle) for angle in angles]
    log_evidence, weights, mean, sd, share = reference(
        [(G.sum(axis=1), G @ C @ G.T) for C in covariances], np.log(prior), FIELD_DATA, FIELD_VARIANCE)

    assert result.success, result.message
    np.testing.assert_allclose(result.log_evidence, log_evidence, atol=1e-8)
    np.testing.assert_allclose(result.weights, weights, atol=1e-8)
    np.testing.assert_allclose(result.marginals[["mean", "sd", "share"]], np.column_stack([mean, sd, share]), atol=1e-8)
    np.testing.assert_array_equal(result.points["a"], [angles])

    # Each angle has the members that its weight says, and these the posterior that goes with it
    members, x = scheme.enX[0], scheme.enX[1:]
    assert all(abs(np.sum(members == angle) - NE * w) < 1 for angle, w in zip(angles, weights, strict=True))
    best = np.argmax(weights)
    x, C, R = x[:, members == angles[best]], covariances[best], np.diag(FIELD_VARIANCE[:7])
    K = np.linalg.solve(G[:7] @ C @ G[:7].T + R, G[:7] @ C).T
    exact = 1 + K @ (FIELD_DATA[:7] - G[:7].sum(axis=1))
    spread = np.sqrt(np.diag(C - K @ G[:7] @ C))
    assert np.abs((x.mean(axis=1) - exact) / spread).max() < 4 / np.sqrt(x.shape[1])
    np.testing.assert_allclose(x.var(axis=1, ddof=1) / spread**2, 1.0, atol=5 * np.sqrt(2 / x.shape[1]))


def test_an_angle_and_a_range_between_limits_are_sampled():
    scheme, result = run(Linear(8), FIELD_DATA, FIELD_VARIANCE,
                         {"a": {"limits": [0.0, 90.0]}, "r": {"mean": 1.5, "var": 0.25, "limits": [0.5, 4.0]},
                          "x": {**FIELD, "angle": "a", "range": "r"}}, {"points": 1500})
    u = np.linspace(-4.5, 4.5, 61)
    grid = [(covariance(90 * ndtr(a), np.clip(1.5 + 0.5 * r, 0.5, 4.0)), -0.5 * (a * a + r * r)) for a in u for r in u]
    log_prior = np.array([p for _, p in grid])
    log_evidence, _, mean, sd, _ = reference(
        [(G.sum(axis=1), G @ C @ G.T) for C, _ in grid], log_prior - logsumexp(log_prior), FIELD_DATA, FIELD_VARIANCE)

    assert result.success, result.message
    assert abs(result.log_evidence - log_evidence) < 4 * result.log_evidence_error < 0.2
    np.testing.assert_allclose(result.marginals["mean"], mean, atol=4 * sd.max() / np.sqrt(result.effective_size))
    np.testing.assert_allclose(result.marginals["sd"], sd, rtol=0.05)


# ----------------------------------------------------------------------
# Hyperparameters of the simulator: data that are linear in the field only once these are known
# ----------------------------------------------------------------------
H0, H1 = np.random.default_rng(3).standard_normal((2, 7, 12))
SOURCE = {"fault": {"mean": [0.0, 0.0], "var": 1.0}, "xi": {"mean": [0.0] * 12, "var": 1.0}}
SOURCE_DATA = np.array([1.0, -0.5, 2.0, 0.3, 1.2, -1.0, 0.0])
SOURCE_VARIANCE = np.array([0.0, 0.0, 0.1, 0.5, 0.1, 0.02, INF])


class Faulted(Simulator):
    names = ("fault", "xi")
    offset = 0.0  # of run_moments from the simulator
    apart = ()  # data that run_moments calls not linear in xi

    def pieces(self, fault):
        mean = np.array([fault[0], 2 * fault[1], fault[0] * fault[1], 0.0, 1.0, np.sin(fault[1]), 3 * fault[0]])
        gradients = np.exp(0.3 * fault[0]) * H0 + fault[1] * H1
        gradients[3] = 0.0  # a datum of the fault alone
        return mean, gradients

    def predict(self, state):
        mean, gradients = self.pieces(state["fault"])
        return mean + gradients @ state["xi"]

    def jacobian(self, state):
        return self.pieces(state["fault"])[1]

    def run_moments(self, states, weights):
        order = np.stack(list(weights["value"]))
        for state in states:
            mean, gradients = self.pieces(state["fault"])
            possible = state["fault"][0] > -2.5
            cov = order.T @ gradients @ gradients.T @ order
            cov[self.apart, self.apart] = np.inf
            yield (order.T @ mean + self.offset, cov) if possible else None


@pytest.mark.parametrize("together", [0.0, 0.9])
@pytest.mark.parametrize("apart", [[], [2]])
def test_hyperparameters_of_the_simulator_with_data_without_error(together, apart):
    """Beside data whose errors are independent or go together, one of which may be left to weigh the draws."""
    variance = np.diag(SOURCE_VARIANCE)
    variance[2:6, 2:6] *= 1 - together
    variance[2:6, 2:6] += together * np.sqrt(np.outer(SOURCE_VARIANCE[2:6], SOURCE_VARIANCE[2:6]))
    sim = Faulted(7)
    sim.apart = apart
    scheme, result = run(sim, SOURCE_DATA, variance, SOURCE, {"hyper": "fault", "points": 4000, "draws": 20})
    u = np.linspace(-5, 5, 101)
    points = np.array([(a, b) for a in u if a > -2.5 for b in u])
    pieces = [Faulted(7).pieces(point) for point in points]
    log_prior = -0.5 * np.sum(points**2, axis=1) - np.log(2 * np.pi) + 2 * np.log(u[1] - u[0])
    log_evidence, weights, mean, sd, share = reference(
        [(m, H @ H.T) for m, H in pieces], log_prior, SOURCE_DATA, variance)

    assert result.success, result.message
    assert abs(result.log_evidence - log_evidence) < 4 * result.log_evidence_error < 0.2
    assert list(np.flatnonzero(result.marginals["mean"].isna())) == apart
    if not apart:
        np.testing.assert_allclose(result.marginals["mean"], mean, atol=4 / np.sqrt(result.effective_size) * sd.max())
        np.testing.assert_allclose(result.marginals["share"], share, atol=0.05)

    np.testing.assert_allclose(scheme.pred_data.matrix[:2], SOURCE_DATA[:2, None] * np.ones(NE), atol=1e-12)
    fault, exact = scheme.enX[:2], weights @ points
    spread = np.sqrt(weights @ (points - exact)**2)
    np.testing.assert_allclose(fault.mean(axis=1), exact, atol=4 * spread.max() / np.sqrt(NE))
    np.testing.assert_allclose(fault.std(axis=1), spread, rtol=0.15)
    np.testing.assert_allclose(scheme.pred_data.matrix[6].mean(), mean[6], atol=4 * sd[6] / np.sqrt(NE))
    np.testing.assert_allclose(scheme.pred_data.matrix[6].std(), sd[6], rtol=0.15)


class Repeated(Faulted):
    """The third datum is the first a second time."""

    def pieces(self, fault):
        mean, gradients = super().pieces(fault)
        mean[2], gradients[2] = mean[0], gradients[0]
        return mean, gradients


def test_a_repeated_datum_without_error_changes_nothing_and_a_conflicting_one_is_named():
    variance = SOURCE_VARIANCE.copy()
    variance[2] = 0.0
    data = SOURCE_DATA.copy()
    data[2] = data[0]
    scheme, twice = run(Repeated(7), data, variance, SOURCE, {"hyper": "fault"})
    variance[2] = INF
    _, once = run(Repeated(7), data, variance, SOURCE, {"hyper": "fault"})
    assert abs(twice.log_evidence - once.log_evidence) < 4 * (twice.log_evidence_error + once.log_evidence_error)
    np.testing.assert_allclose(scheme.pred_data.matrix[2], data[0], atol=1e-12)

    variance[2], data[2] = 0.0, data[0] + 0.01
    with pytest.raises(ValueError, match="value at [02] has no error and cannot be met.*correlated with value at [02]"):
        run(Repeated(7), data, variance, SOURCE, {"hyper": "fault"})


def test_moments_of_another_model_are_refused():
    sim = Faulted(7)
    sim.offset = 0.01
    with pytest.raises(ValueError, match="run_moments does not match run_fwd_sim"):
        run(sim, SOURCE_DATA, SOURCE_VARIANCE, SOURCE, {"hyper": "fault"})
    prior = {**SOURCE, "xi": {"mean": [0.0] * 12, "var": 1.1}}
    with pytest.raises(ValueError, match="run_moments does not match run_fwd_sim"):
        run(Faulted(7), SOURCE_DATA, SOURCE_VARIANCE, prior, {"hyper": "fault"})


class Squared(Simulator):
    """The square of a hyperparameter is measured, which has two modes then. The proposal is about one of them."""

    names = ("h", "x")

    def predict(self, state):
        return state["h"]**2 + 0.1 * state["x"]

    def jacobian(self, state):
        return 0.1 * np.eye(1)

    def run_moments(self, states, weights):
        return ((state["h"]**2, 0.01 * np.eye(1)) for state in states)


def test_the_evidence_is_right_on_average_where_the_proposal_is_about_one_of_two_modes():
    data, variance = np.array([1.0]), np.array([0.01])
    priors = {"h": {"mean": 0.0, "var": 1.0}, "x": {"mean": [0.0], "var": 1.0}}
    scheme, _ = run(Squared(1), data, variance, priors, {"hyper": "h", "points": 100}, laplace={"posterior_samples": 1})
    h = np.linspace(-5, 5, 2001)
    log_evidence, *_ = reference([(u**2 * np.ones(1), 0.01 * np.eye(1)) for u in h],
                                 -0.5 * h**2 - logsumexp(-0.5 * h**2), data, variance)
    found = []
    for _ in range(300):
        scheme.update_step()
        found.append(np.exp(scheme.log_evidence - log_evidence))
    assert abs(np.mean(found) - 1) < 4 * np.std(found) / np.sqrt(len(found)) < 0.2


# ----------------------------------------------------------------------
# A simulator that is not linear in the field: a fit for each point
# ----------------------------------------------------------------------
class Curved(Linear):
    def predict(self, state):
        return np.sinh(0.3 * G @ state["x"])

    def jacobian(self, state):
        return 0.3 * np.cosh(0.3 * G @ state["x"])[:, None] * G


def fitted(sim, mean, root, data, variance, start=0.0):
    """The log evidence of a field with this mean and root of its covariance, about the mode that BFGS finds from ``start``."""
    seen, sd = np.isfinite(variance), np.sqrt(variance[np.isfinite(variance)])

    def whitened(z):
        state = {"x": mean + root @ z}
        return (sim.predict(state) - data)[seen] / sd, (sim.jacobian(state) @ root)[seen] / sd[:, None]

    def objective(z):
        residual, A = whitened(z)
        return 0.5 * (residual @ residual + z @ z), z + A.T @ residual

    found = minimize(objective, np.full(len(root), start), jac=True, method="BFGS", options={"gtol": 1e-9})
    _, A = whitened(found.x)
    return -found.fun - 0.5 * np.linalg.slogdet(2 * np.pi * (np.eye(len(sd)) + A @ A.T))[1] - np.sum(np.log(sd))


def test_the_fits_of_a_curved_simulator_are_the_modes_that_another_optimiser_finds():
    angles, data = [0.0, 60.0], np.sinh(0.3 * FIELD_DATA)
    prior = {"a": {"values": angles}, "x": {**FIELD, "angle": "a"}}
    logs = [fitted(Curved(8), 1.0, np.linalg.cholesky(covariance(angle)), data, FIELD_VARIANCE) for angle in angles]
    _, result = run(Curved(8, parallel=2), data, FIELD_VARIANCE, prior, {"tolerance": 1e-13})
    assert result.success, result.message
    np.testing.assert_allclose(result.log_evidence, logsumexp(logs) - np.log(2), atol=1e-7)
    np.testing.assert_allclose(result.weights, np.exp(logs - logsumexp(logs)), atol=1e-7)

    _, stopped = run(Curved(8), data, FIELD_VARIANCE, prior, {"max_iter": 1})
    assert not stopped.success and "100 % of the weight is on fits that ended" in stopped.message


class Overshot(Simulator):
    """Near the mode the Gauss-Newton step is some ten times too long, so that every step taken is a short one."""

    def predict(self, state):
        return np.array([1.0, 1.0]) * state["x"] - np.array([0.0, 10.0]) * state["x"]**2

    def jacobian(self, state):
        return np.array([[1.0], [1.0]]) - np.array([[0.0], [20.0]]) * state["x"]


def test_a_fit_does_not_end_where_a_short_step_gains_little():
    data, variance = np.array([-1.0, 1.0]), np.ones(2)
    _, result = run(Overshot(2), data, variance, {"x": {"mean": [1.0], "var": 1.0}}, {"hyper": []})
    assert result.success, result.message
    np.testing.assert_allclose(result.log_evidence, fitted(Overshot(2), 1.0, np.eye(1), data, variance), atol=0.01)


class Even(Simulator):
    """``scale`` times the square of the input: flat at zero, where a fit starts, and the same on both sides of it."""

    def __init__(self, scale):
        super().__init__(1)
        self.scale = scale

    def predict(self, state):
        return self.scale * state["x"]**2

    def jacobian(self, state):
        return 2 * self.scale * state["x"][None]


EVEN = np.ones(1), np.array([0.01]), {"x": {"mean": [0.0], "var": 1.0}}


def test_a_fit_that_ends_where_it_began_with_its_data_unmet_fails_unless_another_ends_there():
    for scale in (1.0, 0.0):
        _, result = run(Even(scale), *EVEN, {"hyper": []})
        assert not result.success
        assert "100 % of the weight is on fits that ended where they began with their data unmet" in result.message

    # The input says nothing of the datum, so every fit ends at its mean
    _, result = run(Even(0.0), *EVEN, {"hyper": [], "starts": 3})
    assert result.success, result.message
    np.testing.assert_allclose(result.log_evidence, norm.logpdf(1.0, 0.0, 0.1), atol=1e-12)


@pytest.mark.parametrize("mean", [0.0, 0.5])
def test_fits_from_several_starts_sum_over_the_modes_that_they_find(mean):
    """The fit from the mean stalls between the modes, or finds the one above zero alone."""
    data, variance, _ = EVEN
    scheme, result = run(Even(1.0), data, variance, {"x": {"mean": [mean], "var": 1.0}},
                         {"hyper": [], "starts": 3, "tolerance": 1e-13})
    assert result.success, result.message
    logs = [fitted(Even(1.0), mean, np.eye(1), data, variance, start=side - mean) for side in (-1.0, 1.0)]
    np.testing.assert_allclose(result.log_evidence, logsumexp(logs), atol=1e-7)
    integrated, _ = quad(lambda x: norm.pdf(1.0, x * x, 0.1) * norm.pdf(x, mean), -8, 8, points=[-1, 1])
    assert abs(result.log_evidence - np.log(integrated)) < 0.01

    # The members are about the modes by their shares of the evidence
    x = scheme.enX[0]
    assert abs(np.sum(x > 0) - NE * np.exp(logs[1] - logsumexp(logs))) <= 1
    np.testing.assert_allclose(np.abs(x).mean(), 1.0, atol=0.015)
    np.testing.assert_allclose(np.abs(x).std(), 0.05, rtol=0.15)


def test_without_hyperparameters_it_is_one_fit():
    _, result = run(Linear(8), FIELD_DATA, FIELD_VARIANCE, {"x": {**FIELD, "angle": 0.0}}, {"hyper": []})
    log_evidence, *_ = reference([(G.sum(axis=1), G @ covariance(0.0) @ G.T)], np.zeros(1), FIELD_DATA, FIELD_VARIANCE)
    np.testing.assert_allclose(result.log_evidence, log_evidence, atol=1e-8)


# ----------------------------------------------------------------------
# What is refused
# ----------------------------------------------------------------------
LINKED = {"a": {"limits": [0.0, 90.0]}, "x": {**FIELD, "angle": "a"}}


@pytest.mark.parametrize("priors, variance, inla, extra, match", [
    ({"x": {**FIELD, "angle": 0.0}}, None, {}, {}, "names of the hyperparameters in `hyper`"),
    ({"x": {**FIELD, "angle": 0.0}}, None, {"hyper": ["b"]}, {}, r"\['b'\] are no state variables"),
    ({"x": {**FIELD, "angle": "b"}}, None, {}, {}, "'b' where a number or the name of a state variable belongs"),
    ({"a": {"mean": [1.0, 2.0], "var": 1.0}, "x": {**FIELD, "angle": "a"}}, None, {}, {}, "must be a single number"),
    ({"a": {"mean": 1.0}, "x": {**FIELD, "angle": "a"}}, None, {}, {}, "variance|need a prior"),
    ({**LINKED, "r": {"values": [1.0, 2.0]}, "x": {**FIELD, "angle": "a", "range": "r"}}, None, {}, {}, "not both"),
    ({"a": {"limits": [0.0, 90.0]}, "x": {**FIELD, "angle": "a", "limits": [0.0, 2.0]}}, None, {}, {}, "`limits`"),
    ({"r": {"mean": -1.0, "var": 1e-6}, "x": {**FIELD, "angle": 0.0, "range": "r"}}, None, {}, {}, "`limits` above zero"),
    (LINKED, np.zeros(8), {}, {}, "data without error, such as value at 0"),
    (LINKED, None, {}, {"laplace": {"max_dense_size": 20}}, "`max_dense_size` cells"),
    (LINKED, None, {}, {"scale_data": True}, "does not support"),
    (LINKED, None, {"points": 1}, {}, "`points` must be a whole number"),
    (LINKED, None, {"starts": 2}, {}, "`starts` must be odd"),
])
def test_what_it_cannot_honour_is_refused(priors, variance, inla, extra, match):
    with pytest.raises((ValueError, KeyError, NotImplementedError), match=match):
        run(Linear(8), FIELD_DATA, FIELD_VARIANCE if variance is None else variance, priors, inla, **extra)
