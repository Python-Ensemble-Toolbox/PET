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
from pipt.ensembles import AssimilationEnsemble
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


def _exact_step(X, Y, E, cd, proj, taper=1.0):
    Xa, Ya = X @ proj, Y @ proj
    gain = Xa @ Ya.T @ np.linalg.inv(Ya @ Ya.T + cd)
    return (taper * gain) @ (E - Y)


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


def _one_step(scheme, analysis="approx", cov_data=CD, **options):
    """The real scheme, about to take one step on `d = G x`, with `G` and the prior it starts from.

    The covariance is on the ensemble before the scheme perturbs the data, as a run would have it.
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
        "scheme": scheme, "analysis": analysis, "obsname": "index", "datatype": ["value"],
        "truedataindex": list(range(nd)), "assimindex": list(range(nd)),
        "data": "data.pkl", "datavar": "var.pkl", "energy": 1.0,
        "mda": {"tot_assim_steps": 1, "inflation_param": [1]}, **options,
    }
    keys_en = {"ne": ne, "state": ["x"], "importstate": "prior.npz", "seed": 0, "disable_tqdm": True,
               "prior_x": {"mean": [0.0] * nx, "var": 1.0, "grid": [nx, 1]}}
    ensemble = AssimilationEnsemble(keys_da, keys_en, _Linear(G))
    ensemble.cov_data = cov_data    # no config gives a full covariance yet (#211)
    return get_scheme(scheme, analysis)(keys_da, keys_en, ensemble.sim, ensemble=ensemble), G, prior


@pytest.mark.parametrize("scheme, analysis", [
    ("esmda", "approx"), ("esmda", "full"), ("esmda", "subspace2"), ("es", "approx"), ("enkf", "approx"),
])
def test_one_step_is_the_es_step_with_the_full_data_covariance(scheme, analysis):
    """`subspace` is left out: it uses the sample covariance of the perturbed data, not `C_d`."""
    run, G, prior = _one_step(scheme, analysis)
    run.run_assimilation()

    expected = prior + _exact_step(prior, G @ prior, run.enObs, CD, run.ensemble.proj)
    np.testing.assert_allclose(np.asarray(run.enX, dtype=float), expected, rtol=1e-10, atol=1e-12)


def _misfit(Y, E):
    """The mean over the members of `(y - e)^T C_d^{-1} (y - e)`."""
    r = Y - E
    return np.mean(np.sum(r * np.linalg.solve(CD, r), axis=0))


@pytest.mark.parametrize("scheme", ["es", "enkf"])
def test_the_prior_and_the_posterior_are_scored_with_the_full_data_covariance(scheme):
    run, G, prior = _one_step(scheme)
    prior_enObs = run.enObs     # the update draws new ones
    run.run_assimilation()

    assert run.prior_data_misfit_mean == pytest.approx(_misfit(G @ prior, prior_enObs), rel=1e-10)
    assert run.data_misfit_mean == pytest.approx(_misfit(G @ run.enX, run.enObs), rel=1e-10)


@pytest.mark.parametrize("cov_data, cd", [(CD, CD), (np.diag(CD), np.diag(np.diag(CD)))], ids=["full", "variances"])
def test_the_distance_taper_applies_to_the_gain_on_the_data(cov_data, cd):
    """`T[i, j]` is the taper between state `i` and datum `j`, and a full `C_d` mixes the data when they are scaled."""
    entries = [{"taper": "gc", "x": j % 3, "y": 0, "radius": 1, "data_type": "value", "time": j, "param": "x"}
               for j in range(len(cd))]
    run, G, prior = _one_step(
        "esmda", cov_data=cov_data, localization={"name": "distance_loc", "field": [1, 3, 1], "entries": entries})
    run.run_assimilation()

    expected = prior + _exact_step(prior, G @ prior, run.enObs, cd, run.ensemble.proj, run.localization().toarray())
    np.testing.assert_allclose(np.asarray(run.enX, dtype=float), expected, rtol=1e-10, atol=1e-12)
