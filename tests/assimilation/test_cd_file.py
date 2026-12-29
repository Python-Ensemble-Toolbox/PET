"""A full data covariance from a config: a variance file whose cells are ``['cd', file]``.

The rows of the matrix follow the data vector: report label by report label, the data
types within each, no row for an empty cell. The data here have two types on different
scales and one empty cell, so that a wrong order or a wrong scaling shows.
"""

import numpy as np
import pandas as pd
import pytest

from misc.read_input_csv import DataReader
from misc.structures import PETDataFrame
from pipt.update_schemes.registry import get_scheme

LABELS = pd.Index([0, 1, 2], name="index")
NX, NE = 3, 40

#: Of (0, a), (0, b), (1, a), (2, a), (2, b): `b` has the larger numbers, and is not observed at label 1.
VARIANCES = np.array([1.0, 200.0, 3.0, 4.0, 500.0])
CORRELATION = 0.6 ** np.abs(np.subtract.outer(np.arange(5), np.arange(5)))
CD = np.sqrt(np.outer(VARIANCES, VARIANCES)) * CORRELATION


class TwoTypes:
    """`d = G x`, as the data types `a` and `b` at three labels."""

    def __init__(self, G):
        self.G = G
        self.input_dict = {"reporttype": "index", "reportpoint": list(LABELS), "datatype": ["a", "b"], "parallel": 1}
        self.true_order = ["index", list(LABELS)]
        self.datatype = ["a", "b"]

    def run_fwd_sim(self, state, member_index, *args, **kwargs):
        return [{"a": np.array([a]), "b": np.array([b])} for a, b in (self.G @ state["x"]).reshape(3, 2)]


def write_variances(cells):
    """The variance file, with one cell for each label (rows) and type (columns)."""
    PETDataFrame(pd.DataFrame(cells, index=LABELS)).to_pickle("var.pkl")


def cd_cells(file="cov.npz"):
    return {"a": [["cd", file]] * 3, "b": [["cd", file]] * 3}


def assimilate(scheme="esmda", analysis="approx", **options):
    rng = np.random.RandomState(2)
    units = np.tile([1.0, 10.0], 3)
    G, d, prior = units[:, None] * rng.randn(6, NX), units * rng.randn(6), rng.randn(NX, NE)
    np.savez("prior.npz", x=prior)
    data = pd.DataFrame(d.reshape(3, 2), columns=["a", "b"], index=LABELS)
    data.loc[1, "b"] = np.nan
    PETDataFrame(data).to_pickle("data.pkl")
    keys_da = {
        "scheme": scheme, "analysis": analysis, "obsname": "index", "datatype": ["a", "b"],
        "data": "data.pkl", "datavar": "var.pkl", "energy": 1.0,
        "mda": {"tot_assim_steps": 2, "inflation_param": [2, 2]}, "iteration": {"max_iter": 2}, **options,
    }
    keys_en = {"ne": NE, "state": ["x"], "importstate": "prior.npz", "seed": 0, "disable_tqdm": True,
               "prior_x": {"mean": [0.0] * NX, "var": 1.0, "grid": [NX, 1]}}
    run = get_scheme(scheme, analysis)(keys_da, keys_en, TwoTypes(G))
    run.run_assimilation()
    return run


def assert_same_run(run, reference):
    np.testing.assert_allclose(np.asarray(run.enX, float), np.asarray(reference.enX, float), rtol=1e-9)
    assert run.prior_data_misfit_mean == pytest.approx(reference.prior_data_misfit_mean, rel=1e-9)
    assert run.data_misfit_mean == pytest.approx(reference.data_misfit_mean, rel=1e-9)


def test_the_variances_are_the_diagonal_in_the_order_of_the_data_vector():
    np.savez("vector.npz", np.array([30.0, 31.0]))
    data = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [10.0, None, "vector.npz"]}, index=LABELS, dtype=object)
    PETDataFrame(data).to_pickle("data.pkl")
    write_variances(cd_cells())
    cov = np.diag([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]) + 0.1
    np.savez("cov.npz", cov=cov)

    reader = DataReader({"data": "data.pkl", "datavar": "var.pkl"})
    variance = reader.get_variance(reader.get_data())

    np.testing.assert_array_equal(reader.cov, cov)
    np.testing.assert_allclose(list(variance["a"]), [1.1, 3.1, 4.1])
    assert variance.loc[0, "b"] == pytest.approx(2.1)
    assert variance.loc[1, "b"] is None
    np.testing.assert_allclose(variance.loc[2, "b"], [5.1, 6.1])


@pytest.mark.parametrize("scale_data", [False, True])
def test_a_diagonal_matrix_gives_the_run_of_its_variances(scale_data):
    v = [["abs", x] for x in VARIANCES]
    write_variances({"a": [v[0], v[2], v[3]], "b": [v[1], None, v[4]]})
    reference = assimilate(scale_data=scale_data)

    write_variances(cd_cells())
    np.savez("cov.npz", np.diag(VARIANCES))
    assert_same_run(assimilate(scale_data=scale_data), reference)


def test_max_min_scaling_leaves_the_run_as_it_is():
    """The observations, the predictions and the covariance are scaled alike, so the update is the same."""
    write_variances(cd_cells())
    np.savez("cov.npz", CD)
    run = assimilate()

    np.testing.assert_array_equal(run.cov_data, CD)
    assert_same_run(assimilate(scale_data=True), run)


@pytest.mark.parametrize("cells, matrix, options, match", [
    ({"a": [["cd", "cov.npz"]] * 3, "b": [["abs", 1.0]] * 3}, CD, {}, "same file"),
    ({"a": [["cd", "cov.npz"]] * 3, "b": [["cd", "other.npz"]] * 3}, CD, {}, "same file"),
    (cd_cells(), np.eye(6), {}, r"\(6, 6\).*5 observed"),
    (cd_cells(), 1e-6 * np.linalg.cholesky(CD), {}, "symmetric"),
    (cd_cells(), np.ones((5, 5)), {}, "positive definite"),
    (cd_cells(), CD - np.diag([1.0, 0, 0, 0, 0]), {}, "variance zero"),
    (cd_cells(), np.diag([0.0, 1, 1, 1, 1]), {}, "Only the scheme `inla`"),
    (cd_cells(), CD, {"emp_cov": True}, "emp_cov"),
], ids=["variances in some cells", "two files", "a row for the empty cell", "a factor", "singular", "without error but correlated", "without error", "emp_cov"])
def test_what_cannot_be_the_covariance_of_the_data_is_refused(cells, matrix, options, match):
    write_variances(cells)
    np.savez("cov.npz", matrix)
    np.savez("other.npz", matrix)
    with pytest.raises(ValueError, match=match):
        assimilate(**options)


def test_margis_takes_errors_that_are_correlated_within_a_data_type_only():
    """It gives each data type its own error scale; an error shared by two types has no scale of its own."""
    write_variances(cd_cells())
    types = np.array(["a", "b", "a", "a", "b"])
    np.savez("cov.npz", np.where(types[:, None] == types, CD, 0.0))
    run = assimilate("gnenrml", "margis")
    assert run.data_misfit_mean < run.prior_data_misfit_mean

    np.savez("cov.npz", CD)
    with pytest.raises(NotImplementedError, match="between data types"):
        assimilate("gnenrml", "margis")
