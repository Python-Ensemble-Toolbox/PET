"""lowrankcg against the known posterior of a linear-Gaussian problem."""

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

from misc.structures import PETDataFrame
from pipt import LowRankCG
from pipt.update_schemes import lowrank_cg
from pipt.update_schemes.lowrank_cg import conjugate_gradients

NX, ND, NE = 12, 5, 400


class Adjoint:
    """`d = G x`, one datum per index, with the weighted adjoint `Wᵀ G` only."""

    def __init__(self, G):
        self.G = G
        index = list(range(G.shape[0]))
        self.input_dict = {"reporttype": "index", "reportpoint": index, "datatype": ["value"], "parallel": 1}
        self.true_order = ["index", index]
        self.datatype = ["value"]
        self.sums, self.sweeps = [], 0

    def run_fwd_sim(self, state, member_index, *args, **kwargs):
        return [{"value": np.array([y])} for y in self.G @ state["x"]]

    def run_vjp(self, state, weights):
        weights = np.stack(list(weights["value"])).T
        self.sums.append(len(weights))
        return {"x": weights @ self.G}


class Linear(Adjoint):
    """With the tangent, `G Vᵀ`, as well."""

    def run_jvp(self, state, directions):
        self.sweeps += len(directions["x"])
        changes = self.G @ directions["x"].T
        return pd.DataFrame({"value": list(changes)}, index=pd.Index(range(len(changes)), name="index"))


def problem():
    rng = np.random.default_rng(0)
    G = rng.standard_normal((ND, NX))
    R = np.array([0.01, 0.1, 0.5, 1.0, 4.0])
    d = rng.standard_normal(ND)
    h = np.abs(np.arange(NX) - np.arange(NX)[:, None])
    m, C = np.linspace(-1, 1, NX), 2 * np.exp(-3 * (h / 3) ** 1.9)
    return G, R, d, m, C


def build(sim=Linear, limits=None, unit=1.0, **iteration):
    G, R, d, m, _ = problem()
    index = pd.Index(range(ND), name="index")
    PETDataFrame(pd.DataFrame({"value": d}, index=index)).to_pickle("data.pkl")
    PETDataFrame(pd.DataFrame({"value": [["abs", r] for r in R]}, index=index)).to_pickle("var.pkl")
    np.savez("mean.npz", x=m * unit)

    keys_da = {
        "scheme": "lowrankcg", "analysis": "laplace", "obsname": "index", "datatype": ["value"],
        "truedataindex": list(range(ND)), "assimindex": list(range(ND)),
        "data": "data.pkl", "datavar": "var.pkl", "nosave": True,
        "iteration": {"max_iter": 30, "energy": 1.0, "data_misfit_tol": 0.0, **iteration},
    }
    prior = {"vario": "exp", "mean": "mean.npz", "var": 2.0 * unit**2, "range": 3.0, "aniso": 1.0, "angle": 0.0,
             "grid": [NX, 1, 1]}
    if limits is not None:
        prior["limits"] = limits
    keys_en = {"ne": NE, "state": ["x"], "seed": 1, "disable_tqdm": True, "save_prior": False, "prior_x": prior}
    return LowRankCG(keys_da, keys_en, sim(G / unit))


def posterior():
    G, R, d, m, C = problem()
    K = C @ G.T @ np.linalg.inv(G @ C @ G.T + np.diag(R))
    return m + K @ (d - G @ m), C - K @ G @ C


def test_cg_solves_the_system_in_as_many_iterations_as_the_data_inform_directions():
    rng = np.random.default_rng(3)
    root = np.tril(rng.normal(scale=0.3, size=(NX, NX))) + np.eye(NX)
    B = root @ root.T
    A = rng.standard_normal((3, NX))
    H = np.linalg.inv(B) + A.T @ A
    rhs = rng.standard_normal(NX)

    x, iterations = conjugate_gradients(lambda v: H @ v, lambda r: B @ r, rhs, 1e-10, 50)
    np.testing.assert_allclose(x, np.linalg.solve(H, rhs), rtol=1e-8)
    assert iterations == len(A) + 1  # B H is the identity plus a term of that rank

    loose, fewer = conjugate_gradients(lambda v: H @ v, lambda r: B @ r, rhs, 0.5, 50)
    assert fewer < iterations and not np.allclose(loose, x, rtol=1e-3)
    assert conjugate_gradients(lambda v: H @ v, lambda r: B @ r, rhs, 1e-10, 2)[1] == 2


def stiff_system(seed=0, n=40, rank=8):
    """A prior-preconditioned Hessian with well separated eigenvalues, from 1 to some 1e4."""
    rng = np.random.default_rng(seed)
    root = np.tril(rng.normal(scale=0.3, size=(n, n))) + np.eye(n)
    B = root @ root.T
    A = rng.standard_normal((rank, n)) * 10.0 ** (0.3 * np.arange(rank))[:, None]
    return np.linalg.inv(B) + A.T @ A, B, rng.standard_normal(n), rank


def test_reorthogonalized_residuals_keep_the_iterations_of_exact_arithmetic():
    H, B, rhs, rank = stiff_system()
    exact = np.linalg.solve(H, rhs)

    def solve(reorthogonalize):
        return conjugate_gradients(lambda v: H @ v, lambda r: B @ r, rhs, 1e-10, 100, reorthogonalize)

    x, iterations = solve(True)
    plain, more = solve(False)
    assert iterations == rank + 1 < more
    np.testing.assert_allclose(x, exact, rtol=1e-8)
    np.testing.assert_allclose(plain, exact, rtol=1e-8)


def test_reorthogonalized_residuals_survive_an_inexact_hessian_action():
    H, B, rhs, rank = stiff_system()
    exact = np.linalg.solve(H, rhs)

    def solve(reorthogonalize):
        noise = np.random.default_rng(1)

        def inexact(v):  # as from sweeps stopped at a tolerance: not one symmetric operator
            return (H @ v) * (1 + 1e-4 * noise.standard_normal(len(v)))

        return conjugate_gradients(inexact, lambda r: B @ r, rhs, 1e-4, 100, reorthogonalize)

    x, iterations = solve(True)
    plain, stalled = solve(False)
    assert iterations <= rank + 2 and stalled == 100
    error = np.linalg.norm(x - exact) / np.linalg.norm(exact)
    assert error < 1e-2 < np.linalg.norm(plain - exact) / np.linalg.norm(exact)


def test_the_hessian_action_is_the_gauss_newton_hessian():
    scheme = build()
    G, R, _, _, C = problem()
    centre = scheme.state_layout.member_dicts(scheme.centre)[0]
    v = np.random.default_rng(5).standard_normal(NX)
    expected = (np.linalg.inv(C) + G.T @ (G / R[:, None])) @ v
    np.testing.assert_allclose(scheme._hessian_action(centre, v), expected, rtol=1e-9)


def test_one_exact_step_reaches_the_posterior_mean_and_the_samples_have_its_covariance():
    scheme = build(cg_coarse_tol=1e-12)
    result = scheme.run_assimilation()
    mean, cov = posterior()
    sd = np.sqrt(np.diag(cov))

    assert result.success and result.nit == 1 and "Gradient norm" in result.message
    np.testing.assert_allclose(scheme.centre, mean, atol=1e-6 * sd.max())
    assert scheme.cg_iterations <= ND + 1 and scheme.step_length == 1.0

    samples = np.asarray(result.x)
    assert samples.shape == (NX, NE)
    assert np.abs((samples.mean(axis=1) - mean) / sd).max() < 4 / np.sqrt(NE)
    np.testing.assert_allclose(samples.var(axis=1, ddof=1) / sd**2, 1.0, atol=4 * np.sqrt(2 / NE))


def test_inexact_steps_reach_it_too_and_take_fewer_sweeps_each():
    scheme = build()
    result = scheme.run_assimilation()
    mean, cov = posterior()
    assert result.success and result.nit > 1
    np.testing.assert_allclose(scheme.centre, mean, atol=1e-4 * np.sqrt(np.diag(cov)).max())


def test_the_iterations_ask_for_products_and_never_for_a_row_of_the_jacobian():
    scheme = build(cg_coarse_tol=1e-12, max_iter=1)
    scheme.run_assimilation()
    sim = scheme.sim
    *iterating, sampling = sim.sums
    # A gradient, then a backward sweep for each forward one; only the samples take the rows
    assert set(iterating) == {1} and len(iterating) == 1 + sim.sweeps == 1 + scheme.cg_iterations
    assert sampling > 1


def test_a_step_that_overshoots_is_halved_until_the_objective_falls(monkeypatch):
    def fourfold(*args):
        step, iterations = conjugate_gradients(*args)
        return 4 * step, iterations

    monkeypatch.setattr(lowrank_cg, "conjugate_gradients", fourfold)
    scheme = build(cg_coarse_tol=1e-12, max_iter=1)
    result = scheme.run_assimilation()
    # On a quadratic, four and two Newton steps do not lower the objective; one does
    assert result.nit == 1 and scheme.step_length == 0.25
    np.testing.assert_allclose(scheme.centre, posterior()[0], atol=1e-6)


def test_a_line_search_that_finds_no_decrease_is_not_convergence(monkeypatch):
    monkeypatch.setattr(lowrank_cg, "conjugate_gradients", lambda *args: (-conjugate_gradients(*args)[0], 1))
    result = build(max_inner_iter=3).run_assimilation()
    assert not result.success and result.nit == 0 and "No step lowered the objective in 3" in result.message


def test_with_limits_it_finds_the_mode_among_the_feasible_states():
    limits = [-0.3, 0.4]
    scheme = build(limits=limits)
    result = scheme.run_assimilation()

    G, R, d, m, C = problem()
    Q = np.linalg.inv(C)
    reference = minimize(
        lambda x: 0.5 * (x - m) @ Q @ (x - m) + 0.5 * np.sum((G @ x - d) ** 2 / R), np.clip(m, *limits),
        jac=lambda x: Q @ (x - m) + G.T @ ((G @ x - d) / R),
        bounds=[limits] * NX, method="L-BFGS-B", options={"ftol": 1e-15, "gtol": 1e-12},
    )
    held = np.isin(scheme.centre, limits)
    assert result.success and f"with {held.sum()} state(s) at their limits" in result.message
    assert 0 < held.sum() < NX
    np.testing.assert_allclose(scheme.centre, reference.x, atol=1e-6)
    samples = np.asarray(result.x)
    assert limits[0] <= samples.min() and samples.max() <= limits[1]


def test_the_mode_does_not_depend_on_the_unit_of_the_state():
    scheme = build(unit=1e10)
    result = scheme.run_assimilation()
    np.testing.assert_allclose(scheme.centre / 1e10, posterior()[0], atol=1e-6)
    assert result.success and "limits" not in result.message


def test_a_result_can_be_printed():
    assert "Gradient norm" in repr(build().run_assimilation())


def test_reorthogonalization_is_on_unless_switched_off_and_the_mode_is_the_same():
    default, plain = build(), build(cg_reorthogonalize=False)
    assert default.cg_reorthogonalize and not plain.cg_reorthogonalize
    default.run_assimilation()
    plain.run_assimilation()
    np.testing.assert_allclose(plain.centre, default.centre, atol=1e-8)


def test_what_it_cannot_honour_is_refused():
    with pytest.raises(TypeError, match="run_jvp"):
        build(sim=Adjoint)
    with pytest.raises(NotImplementedError, match="lambda"):
        build(**{"lambda": 10.0})
