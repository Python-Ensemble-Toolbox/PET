"""With a full data covariance the ES step uses that covariance, not another one.

The analyses scale data with ``solve(scale_data, .)``. That is right only if
``scale_data`` is a factor ``L`` with ``C_d = L @ L.T``; with the upper
Cholesky factor the step used ``U @ U.T`` in place of ``C_d``.
"""

import types

import numpy as np
import pandas as pd
import pytest

from misc.sampling import gen_real
from misc.structures import PETDataFrame
from pipt.update_schemes.analysis.approx import approx_update
from pipt.update_schemes.registry import get_scheme


# Baseline plus two differences that share the baseline noise, and a
# correlated pair: the off-diagonal terms are what matter here.
CD = np.array([[1, -1, -1, 0, 0],
               [-1, 2, 1, 0, 0],
               [-1, 1, 2, 0, 0],
               [0, 0, 0, 1, 0.3],
               [0, 0, 0, 0.3, 1]], float)


def _problem(seed=1, nx=3, ne=50):
    rng = np.random.RandomState(seed)
    cd = CD
    nd = cd.shape[0]
    X = rng.randn(nx, ne)
    Y = rng.randn(nd, nx) @ X + 0.1 * rng.randn(nd, ne)
    E, factor = gen_real(rng.randn(nd), cd, ne, rng=rng, return_chol=True)
    proj = (np.eye(ne) - np.ones((ne, ne)) / ne) / np.sqrt(ne - 1)
    return X, Y, E, cd, factor, proj


def _scheme(cd, factor, proj, nx):
    return types.SimpleNamespace(
        cov_data=cd, state_scaling=np.ones(nx), scale_data=factor, proj=proj,
        trunc_energy=100.0, keys_da={}, lam=0.0,
        localization=types.SimpleNamespace(name='none', info={}))


def _exact_step(X, Y, E, cd, proj):
    Xa, Ya = X @ proj, Y @ proj
    return Xa @ Ya.T @ np.linalg.solve(Ya @ Ya.T + cd, E - Y)


def test_the_approx_step_uses_the_full_data_covariance():
    X, Y, E, cd, factor, proj = _problem()
    step = approx_update(_scheme(cd, factor, proj, X.shape[0])).update(X, Y, E).step

    np.testing.assert_allclose(step, _exact_step(X, Y, E, cd, proj), rtol=1e-10, atol=1e-12)


def test_the_upper_factor_would_give_a_different_step():
    """Guards the test above: with these data the two factors really differ."""
    X, Y, E, cd, factor, proj = _problem()
    step = approx_update(_scheme(cd, factor.T, proj, X.shape[0])).update(X, Y, E).step

    exact = _exact_step(X, Y, E, cd, proj)
    assert np.linalg.norm(step - exact) > 0.1 * np.linalg.norm(exact)


class _Linear:
    """`d = G x`: one datum per index, all of type `value`."""

    def __init__(self, G):
        self.G = G
        index = list(range(G.shape[0]))
        self.input_dict = {"reporttype": "index", "reportpoint": index, "datatype": ["value"], "parallel": 1}
        self.true_order = ["index", index]
        self.datatype = ["value"]

    def run_fwd_sim(self, state, member_index, *args, **kwargs):
        return [{"value": np.array([y])} for y in self.G @ state["x"]]


@pytest.mark.parametrize("analysis", ["approx", "full", "subspace2"])
def test_one_esmda_step_is_the_es_step_with_the_full_data_covariance(analysis):
    """The real scheme, with the full covariance set on the ensemble as a run would have it.

    `subspace` is left out: it uses the sample covariance of the perturbed data, not `C_d`.
    """
    nx, ne = 3, 40
    nd = CD.shape[0]
    rng = np.random.RandomState(2)
    G, d, prior = rng.randn(nd, nx), rng.randn(nd), rng.randn(nx, ne)
    np.savez("prior.npz", x=prior)
    index = pd.Index(range(nd), name="index")
    PETDataFrame(pd.DataFrame({"value": d}, index=index)).to_pickle("data.pkl")
    PETDataFrame(pd.DataFrame({"value": [["abs", v] for v in np.diag(CD)]}, index=index)).to_pickle("var.pkl")
    keys_da = {
        "scheme": "esmda", "analysis": analysis, "obsname": "index", "datatype": ["value"],
        "truedataindex": list(range(nd)), "assimindex": list(range(nd)),
        "data": "data.pkl", "datavar": "var.pkl", "energy": 1.0,
        "mda": {"tot_assim_steps": 1, "inflation_param": [1]},
    }
    keys_en = {"ne": ne, "state": ["x"], "importstate": "prior.npz", "seed": 0, "disable_tqdm": True,
               "prior_x": {"mean": [0.0] * nx, "var": 1.0, "grid": [nx, 1]}}
    run = get_scheme("esmda", analysis)(keys_da, keys_en, _Linear(G))
    run.ensemble.cov_data = CD      # no config gives a full covariance yet (#211)
    run.run_assimilation()

    proj = (np.eye(ne) - np.ones((ne, ne)) / ne) / np.sqrt(ne - 1)
    expected = prior + _exact_step(prior, G @ prior, run.enObs, CD, proj)
    np.testing.assert_allclose(np.asarray(run.enX, dtype=float), expected, rtol=1e-10, atol=1e-12)
