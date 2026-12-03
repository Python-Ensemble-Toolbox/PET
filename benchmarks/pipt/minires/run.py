#!/usr/bin/env python3
"""Run the methods on the cases' twin experiments, and write the tables in RESULTS.md.

    python run.py                       # every method, every case, the default number of truths
    python run.py --case coarse         # one case
    python run.py --method "ES-MDA"     # the methods whose label contains this
    python run.py --quick               # a check while developing: the coarse case, a few truths

A run of fewer truths than the case's own is a check, printed and not written to results/:
its truths are the first of the official run's, so it is printed next to the official scores
on those same truths, and any difference is due to the code (the experiments are seeded).

Each (method, truth) is one twin experiment, run in its own process and its own
temporary directory, so that what PET writes there (results, logs) goes nowhere.
The scores of each are kept in ``results/<case>.json``; RESULTS.md is generated from those.
A run of a subset of the methods replaces their entries and leaves the others'.
"""

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")  # the parallelism is over experiments, not within them

import argparse
import contextlib
import io
import json
import logging
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from cases import CASES, DATATYPES, HISTORY, NSTEPS, OBS_STEPS, SCALARS, twin
from input_output.config import normalize
from methods import COMMON, METHODS
from pipt.update_schemes.registry import get_scheme
from scores import scores
from simulator.minires import MiniRes

HERE = Path(__file__).parent
TRUTH_SEED, ENSEMBLE_SEED = 1000, 2000  # truth i is drawn with TRUTH_SEED + i
QUICK = {"case": ["coarse"], "truths": 5}


class CountingMiniRes(MiniRes):
    """MiniRes, counting the simulations the method asks for: a member's, the one a state is
    linearized about, and the two of a scalar's sensitivity. A sweep costs about one more."""

    runs = 0

    def _simulate(self, state):
        self.runs += 1
        return super()._simulate(state)

    def run_vjp(self, state, weights):
        products = super().run_vjp(state, weights)
        self.runs += len(products[self.state_variable])  # backward sweeps
        return products

    def run_jvp(self, state, directions):
        self.runs += len(np.atleast_2d(directions[self.state_variable]))  # forward sweeps
        return super().run_jvp(state, directions)


def experiment(case_name: str, method: dict, i: int, ne: int) -> dict:
    """One twin experiment: the prior's and the posterior's scores, and the simulations spent."""
    case = CASES[case_name]
    with (
        tempfile.TemporaryDirectory() as tmp,
        contextlib.chdir(tmp),
        contextlib.redirect_stdout(io.StringIO()),
        contextlib.redirect_stderr(io.StringIO()),
    ):
        case.write_prior_mean("priormean.npz")
        tw = twin(case, TRUTH_SEED + i, "priormean.npz")

        index = pd.Index(OBS_STEPS, name="steps")
        pd.DataFrame(tw.obs, index=index, columns=DATATYPES).to_csv("data.csv")
        variance = [[str(["abs", float(s**2)]) for s in row] for row in tw.std]
        pd.DataFrame(variance, index=index, columns=DATATYPES).to_csv("var.csv")

        dataassim = {**COMMON, **method["dataassim"], "data": "data.csv", "datavar": "var.csv", "savefolder": "Results"}
        if "localization" in dataassim:  # the grid and the wells are the case's, not the method's
            loc = {"field": [case.n, case.n], **dataassim["localization"]}
            if loc["name"] == "distance_loc":
                loc["field"] = [1, case.n, case.n]
                loc["entries"] = [{"taper": loc["taper_func"], **e} for e in case.distance_entries(loc.pop("radius"))]
            dataassim["localization"] = loc
        keys_da, keys_sim, keys_en = normalize(
            dataassim,
            case.simulator(OBS_STEPS),
            case.ensemble(ne, ENSEMBLE_SEED + i, "priormean.npz"),
        )
        sim = CountingMiniRes(keys_sim)
        scheme = get_scheme(keys_da["scheme"], keys_da["analysis"])(keys_da, keys_en, sim)
        idX = scheme.ensemble.idX
        prior = np.array(scheme.ensemble.enX, copy=True)
        result = scheme.run_assimilation()
        if result.why_stop.get("all_trials_failed"):
            raise RuntimeError(result.message)
        posterior = np.array(scheme.ensemble.enX)

        out = {"runs": sim.runs}
        for label, enX in (("prior", prior), ("posterior", posterior)):
            states = {k: enX[a:b] for k, (a, b) in idX.items()}
            members = [{k: v[:, j] for k, v in states.items()} for j in range(enX.shape[1])]
            out[label] = scores(states, np.array([case.run(m) for m in members]), tw)
        return out


# ----------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------
COLUMNS = {
    "misfit": "misfit",
    "forecast_wwct_rmse": "RMSE forecast WWCT",
    "forecast_wwct_crps": "CRPS forecast WWCT",
    "logk_rmse": "logK RMSE",
    "logk_corr": "logK corr",
    "logk_spread": "logK spread",
    "logk_crps": "logK CRPS",
    **{f"{n}_{s}": f"{n} {t}" for n in SCALARS for s, t in [("error",) * 2, ("spread",) * 2, ("crps", "CRPS")]},
    "runs": "simulations",
}


def cell(values) -> str:
    """Mean, and its standard error over the truths."""
    values = np.asarray(values, dtype=float)
    if len(values) == 1:
        return f"{values[0]:.3g}"
    return f"{values.mean():.3g} ± {values.std(ddof=1) / np.sqrt(len(values)):.2g}"


def render_case(title: str, res: dict) -> list:
    meta, runs = res["meta"], res["methods"]
    lines = [
        "",
        title,
        "",
        f"{meta['truths']} truths, {meta['ne']} members; history of {HISTORY} of {NSTEPS} steps, "
        f"observed at steps {OBS_STEPS}. PET at `{meta['commit']}`, {meta['date']}.",
    ]
    any_method = next(iter(runs.values()))
    lines += ["", "| | " + " | ".join(COLUMNS.values()) + " |", "|---" * (len(COLUMNS) + 1) + "|"]
    prior = [cell(any_method["prior"][k]) if k in any_method["prior"] else "" for k in COLUMNS]
    lines += ["| prior | " + " | ".join(prior) + " |"]
    for label, r in runs.items():
        # A score added since the official results were run is blank in them
        post = [cell(r["posterior"][k]) if k in r["posterior"] else "" for k in COLUMNS]
        post[list(COLUMNS).index("runs")] = f"{np.mean(r['runs']):.0f}"
        lines += [f"| {label} | " + " | ".join(post) + " |"]
    return lines


def render(results: dict) -> str:
    lines = [
        "# MiniRes benchmark: results",
        "",
        "Generated by `run.py`; do not edit by hand. See `cases.py` for the cases, `methods.py` for the",
        "methods and their settings, and `scores.py` for what is scored. Each cell is the mean over",
        "the twin experiments (truths), ± its standard error. The rows are not ranked: which case",
        "and which score matters is for the reader to judge. See the [benchmark README](README.md) for dates and revisions of separately added rows.",
    ]
    for case_name, res in results.items():
        case = CASES[case_name]
        lines += render_case(f"## Case `{case_name}`: {case.n} x {case.n} cells", res)
    return "\n".join(lines) + "\n"


def first_truths(res: dict, truths: int, labels) -> dict:
    """The official results ``res``, of the methods ``labels``, cut down to their first ``truths``."""

    def cut(v):
        return {k: cut(w) for k, w in v.items()} if isinstance(v, dict) else v[:truths]

    methods = {label: cut(r) for label, r in res["methods"].items() if label in labels}
    return {"meta": {**res["meta"], "truths": truths}, "methods": methods}


def commit() -> str:
    def git(*args):
        return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True).stdout.strip()

    # The last commit of PET's code, which is what the numbers depend on (not of the benchmark itself)
    src = str(HERE.parents[2] / "src")
    return git("log", "-1", "--format=%h", "--", src) + ("-dirty" if git("status", "--porcelain", "--", src) else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", choices=list(CASES), action="append", help="default: all")
    parser.add_argument("--method", action="append", help="label substring; default: all")
    parser.add_argument("--truths", type=int, help="default: the case's own")
    parser.add_argument("--ne", type=int, default=50)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--quick", action="store_true", help=f"default to {QUICK}")
    args = parser.parse_args()
    if args.quick:
        args.case = args.case or QUICK["case"]
        args.truths = args.truths or QUICK["truths"]

    methods = [m for m in METHODS if not args.method or any(s in m["label"] for s in args.method)]
    quick = args.truths is not None and args.truths < min(CASES[c].truths for c in args.case or CASES)

    for case_name in args.case or CASES:
        truths = args.truths or CASES[case_name].truths
        jobs = [(m, i) for m in methods for i in range(truths)]
        print(f"{case_name}: {len(methods)} method(s) x {truths} truths ...", flush=True)
        with ProcessPoolExecutor(args.workers, initializer=logging.disable, initargs=(logging.WARNING,)) as pool:
            done = list(pool.map(experiment, *zip(*[(case_name, m, i, args.ne) for m, i in jobs])))

        res_file = HERE / "results" / f"{case_name}.json"
        meta = {"truths": truths, "ne": args.ne, "commit": commit(), "date": str(date.today())}
        old = json.loads(res_file.read_text()) if res_file.exists() else None
        compatible = old and (old["meta"]["truths"], old["meta"]["ne"]) == (truths, args.ne)
        results = {"meta": meta, "methods": dict(old["methods"]) if compatible else {}}
        for m in methods:
            mine = [d for (mm, _), d in zip(jobs, done) if mm is m]
            results["methods"][m["label"]] = {
                "runs": [d["runs"] for d in mine],
                **{s: {k: [d[s][k] for d in mine] for k in mine[0][s]} for s in ("prior", "posterior")},
            }
        results["methods"] = {m["label"]: results["methods"][m["label"]] for m in METHODS if m["label"] in results["methods"]}

        if quick:
            print("\n".join(render_case(f"## Case `{case_name}`: this run", results)))
            official = {"methods": {}}
            if old and old["meta"]["ne"] == args.ne and old["meta"]["truths"] >= truths:
                official = first_truths(old, truths, results["methods"])
            if official["methods"]:
                print("\n".join(render_case(f"## Case `{case_name}`: official, on the same truths", official)))
            print()
            continue
        res_file.parent.mkdir(exist_ok=True)
        res_file.write_text(json.dumps(results, indent=1) + "\n")

    if not quick:
        everything = {c: json.loads((HERE / "results" / f"{c}.json").read_text()) for c in CASES if (HERE / "results" / f"{c}.json").exists()}
        (HERE / "RESULTS.md").write_text(render(everything))
        print("Wrote RESULTS.md")


if __name__ == "__main__":
    main()
