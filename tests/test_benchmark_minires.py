"""The MiniRes benchmark (benchmarks/pipt/minires) still runs: one tiny twin experiment per method."""

import sys
from pathlib import Path

import numpy as np
import pytest

tlm = pytest.importorskip("minires.tlm", reason="pip install PET[minires]")

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks" / "pipt" / "minires"))
from methods import METHODS  # noqa: E402
from run import experiment  # noqa: E402


@pytest.mark.slow
@pytest.mark.parametrize("method", METHODS, ids=[m["label"] for m in METHODS])
def test_a_twin_experiment_runs_and_scores(method):
    if method["dataassim"]["scheme"] == "lowrankcg" and not hasattr(tlm, "tlm"):
        pytest.skip("needs MiniRes's tangent linear model, minires.tlm.tlm")
    out = experiment("coarse", method, 0, ne=6)
    assert out["runs"] > 0
    for stage in ("prior", "posterior"):
        assert all(np.isfinite(v) for v in out[stage].values()), out[stage]
    # Not strictly: with so few members, a localization may find every correlation to be noise
    assert out["posterior"]["misfit"] <= out["prior"]["misfit"]
