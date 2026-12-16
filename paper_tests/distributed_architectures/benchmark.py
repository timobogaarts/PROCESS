"""The paper's distributed architectures on Helias, side by side: the optimum each finds
and what it costs, with only the architecture changed.

Every case is built by one chain of graph operations on the problem statement
(`chain.py`): the magnet | plasma split, each part done inside as SAND does it; then the
sequential split (the magnet minimising `0.2 R0` with `b_t >= 5`), ALC over the same two
parts (alpha = 0: the magnet minimising its penalty alone, equivalent to the file's
problem), ALC with the magnet's own objective (alpha = 1: `0.2 R0` and its penalty), and
SAND twice, each ALC case with every condition combined into one problem. Each case's
graph is exported, undriven, to `out/graphs/<case>.json` (what the paper's figures draw),
with every case's ops in `out/graphs/recipes.md`.

What is the same in every case:

- **The problem.** The statement, `problem.distributed_model`: the file's problem with
  every constraint and bound a requirement of its own.
- **The start.** The file's design; every coupling copy from the MDA at it.
- **The optimiser.** SLSQP (`SlsqpDriver`) for every optimisation problem, at its
  defaults (`ftol` 1e-8, scaled `x / x_start`), `max_iter` `study.MAX_ITER` (500), its
  coupling conditions scaled by the MDA (`study.condition_scale`); a problem holding
  several objectives minimises their sum. ALC's coordination is the paper baseline:
  `anderson.py`'s Anderson mixing at scipy's defaults, every weight 0.5, no inner loop,
  the multipliers updated every sweep (`alc_report.md` section 7).

Each case is built and compiled once; the first solve is reported as **cold** (it
includes compilation), then `runs` more solves of the same compiled graph are timed
(**warm**, mean and standard deviation). Every count is checked to be the same in every
run. Counts:

- **Overarching loop**: ALC's coordination sweeps and multiplier updates (one per sweep);
  none for the others.
- **Sub-optimisers**: per optimisation problem, its SLSQP solves and their iterations
  in total over a run (ALC solves each part once per sweep), and how many solves SLSQP
  did not report as converged.

Writes `out/benchmark.csv` (one row per case), `out/benchmark_problems.csv` (one per
problem), `out/benchmark.md` (the tables) and `out/graphs/`. Run with `run_benchmark.sh`, or

    python paper_tests/distributed_architectures/benchmark.py [--runs 5] [--cases sand sequential ...]
    python paper_tests/distributed_architectures/benchmark.py --export-only   # the graphs alone
"""

from __future__ import annotations

import argparse
import csv
import os
import platform
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np

import chain as K
import partition as C

OUT = Path(__file__).parent / "out"
GRAPHS = OUT / "graphs"


# ---------------------------------------------------------------- the cases, built


TITLES = {"sand": "SAND", "sequential": "sequential", "alc": "ALC",
          "alc_rmajor": "ALC, magnet min 0.2 R0", "sand_rmajor": "SAND, min COE + 0.2 R0"}


def build(case, s: K.Statement) -> dict:
    """`case` by the chain from the statement `s`, driven and valued."""
    traces: dict = {}
    log = [] if case.startswith("alc") else None
    plan = K.cases(s, (case,))[case]
    graph = K.driven(case, plan, s, traces, log=None if log is None else lambda *row: log.append(row))
    return {"graph": graph, "inputs": K.inputs(case, graph, s), "traces": traces,
            "problems": K.problems(case), "log": log}


CASES = {case: TITLES[case] for case in K.CASES}


# ---------------------------------------------------------------- one run, read


def counts(built) -> dict:
    """Per problem: SLSQP solves, their iterations in total, and the solves SLSQP did not
    call converged, off its callback (one call per iteration, then `-1` per solve with
    `0.0` for success)."""
    out = {}
    for name, label in built["problems"].items():
        trace = built["traces"][label]
        ends = [row for row in trace if row[0] == -1]
        out[name] = {"solves": len(ends), "iterations": sum(1 for row in trace if row[0] >= 1),
                     "failed": sum(1 for row in ends if row[1] != 0.0)}
    return out


def violation(configuration, out) -> float:
    """The largest violation of the file's constraints at the answer, in their own
    normalised residuals: `|c|` for an equality, `max(c, 0)` for an inequality."""
    problem = configuration.problem
    eq = [abs(C.number(out, C.held(c))) for c in problem.equalities]
    ie = [max(C.number(out, C.held(c)), 0.0) for c in problem.inequalities]
    return max(eq + ie)


def read(configuration, built, out) -> dict:
    row = {"coe": C.number(out, C.MERIT), "violation": violation(configuration, out),
           "merit_magnet": C.number(out, K.MAGNET_MERIT) if K.MAGNET_MERIT in out else None,
           "design": {C.short(x): C.number(out, x) for x in configuration.problem.design},
           "problems": counts(built), "sweeps": None, "updates": None}
    if built["log"] is not None:
        row["sweeps"] = len(built["log"])
        row["updates"] = sum(1 for r in built["log"] if r[3])
    return row


def clear(built) -> None:
    for trace in built["traces"].values():
        trace.clear()
    if built["log"] is not None:
        built["log"].clear()


def measure(configuration, s, case, runs) -> dict:
    title = CASES[case]
    began = time.perf_counter()
    built = build(case, s)
    seconds_build = time.perf_counter() - began
    out, cold = C.timed(built["graph"], built["inputs"])
    first = read(configuration, built, out)
    warm = []
    for i in range(runs):
        clear(built)
        out, seconds = C.timed(built["graph"], built["inputs"])
        again = read(configuration, built, out)
        if (again["problems"], again["sweeps"], again["updates"]) != (
                first["problems"], first["sweeps"], first["updates"]):
            raise RuntimeError(f"{case}: run {i + 1} counted {again} where the first counted {first}")
        warm.append(seconds)
        print(f"  {case} run {i + 1}/{runs}: {seconds:.2f} s", flush=True)
    return {"case": case, "title": title, "build_s": seconds_build, "cold_s": cold,
            "warm_s": warm, **first}


# ---------------------------------------------------------------- tables


def provenance() -> dict:
    def git(path):
        try:
            rev = subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
                                 capture_output=True, text=True, check=True).stdout.strip()
            dirty = subprocess.run(["git", "-C", str(path), "status", "--porcelain"],
                                   capture_output=True, text=True, check=True).stdout.strip()
            return rev + ("+dirty" if dirty else "")
        except (OSError, subprocess.CalledProcessError):
            return f"not a git checkout: {Path(path).name}"   # e.g. a `git archive` snapshot
    import cottax
    import jax
    import scipy
    return {"date": datetime.now().isoformat(timespec="seconds"), "host": platform.node(),
            "python": platform.python_version(), "jax": jax.__version__, "scipy": scipy.__version__,
            "process": git(Path(__file__).resolve().parents[2]),
            "cottax": git(Path(cottax.__file__).resolve().parents[2]),
            "threads": os.environ.get("OMP_NUM_THREADS", "unset")}


def write(rows, runs, statement_s) -> None:
    OUT.mkdir(exist_ok=True)
    ref = next((r["coe"] for r in rows if r["case"] == "sand"), None)
    with open(OUT / "benchmark.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "coe", "coe_vs_sand", "merit_magnet", "max_violation", "sweeps", "multiplier_updates",
                    "solves", "iterations", "failed_solves", "build_s", "cold_s",
                    "warm_mean_s", "warm_std_s", "runs", *rows[0]["design"]])
        for r in rows:
            p = r["problems"].values()
            w.writerow([r["case"], f"{r['coe']:.10g}",
                        "" if ref is None else f"{r['coe'] / ref - 1:.3e}",
                        "" if r["merit_magnet"] is None else f"{r['merit_magnet']:.10g}", f"{r['violation']:.3e}",
                        r["sweeps"] or "", r["updates"] or "", sum(x["solves"] for x in p),
                        sum(x["iterations"] for x in p), sum(x["failed"] for x in p),
                        f"{r['build_s']:.2f}", f"{r['cold_s']:.2f}", f"{np.mean(r['warm_s']):.3f}",
                        f"{np.std(r['warm_s'], ddof=1) if runs > 1 else 0.0:.3f}", runs,
                        *(f"{v:.8g}" for v in r["design"].values())])
    with open(OUT / "benchmark_problems.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "problem", "solves", "iterations", "iterations_per_solve", "failed_solves"])
        for r in rows:
            for name, x in r["problems"].items():
                w.writerow([r["case"], name, x["solves"], x["iterations"],
                            f"{x['iterations'] / max(x['solves'], 1):.1f}", x["failed"]])
    prov = provenance()
    lines = [f"# The distributed architectures on Helias", "",
             f"{prov['date']} on `{prov['host']}`; PROCESS `{prov['process']}`, cottax "
             f"`{prov['cottax']}`; jax {prov['jax']}, scipy {prov['scipy']}, Python "
             f"{prov['python']}; `OMP_NUM_THREADS` {prov['threads']}. Every case by the chain "
             f"of graph operations in `chain.py`, from the statement; the statement and one "
             f"MDA built once, before every case, in {statement_s:.1f} s. Every optimisation "
             f"problem: SLSQP, `ftol` 1e-8, `max_iter` {C.study.MAX_ITER}, scaled, from the "
             f"file's start; several objectives minimised as their sum. Warm: mean ± standard "
             f"deviation over {runs} runs of the compiled graph; cold: the first run, "
             f"compilation included. ALC is the paper baseline over the sequential split's "
             f"two parts (27 consistency constraints): its coordination is "
             f"`scipy.optimize.anderson` at scipy's defaults on the sweep (`anderson.py`), "
             f"every weight 0.5, stopping at 1e-6 on `c` and on the copies' movement. It "
             f"departs from Tosserams, Etman & Rooda (2008) in three choices: no inner loop, "
             f"with Anderson mixing of the sweeps; the weights are never raised (β = 1); and "
             f"the stopping test is on the copies' movement where the paper's is on `c`'s; "
             f"see `alc_report.md`. The SAND cases are the ALC cases collapsed: every "
             f"condition combined into one problem, every link still cut.", "",
             "| Case | COE | vs SAND | 0.2 R0 | Max violation | Overarching loop | Sub-optimiser iterations (solves) | Cold (s) | Warm (s) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        vs = "—" if ref is None or r["case"] == "sand" else f"{r['coe'] / ref - 1:+.2e}"
        loop = "—" if r["sweeps"] is None else f"{r['sweeps']} sweeps, {r['updates']} multiplier updates"
        subs = "; ".join(f"{n} {x['iterations']} ({x['solves']})" + (f", {x['failed']} failed" if x["failed"] else "")
                         for n, x in r["problems"].items())
        std = np.std(r["warm_s"], ddof=1) if runs > 1 else 0.0
        r0 = "—" if r["merit_magnet"] is None else f"{r['merit_magnet']:.5f}"
        lines.append(f"| {r['title']} | {r['coe']:.7f} | {vs} | {r0} | {r['violation']:.1e} | {loop} | "
                     f"{subs} | {r['cold_s']:.1f} | {np.mean(r['warm_s']):.2f} ± {std:.2f} |")
    names = list(rows[0]["design"])
    lines += ["", "| Case | " + " | ".join(f"`{n}`" for n in names) + " |",
              "|---|" + "---|" * len(names)]
    for r in rows:
        lines.append(f"| {r['title']} | " + " | ".join(f"{v:.6g}" for v in r["design"].values()) + " |")
    (OUT / "benchmark.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--cases", nargs="*", default=list(CASES), choices=list(CASES))
    ap.add_argument("--export-only", action="store_true",
                    help="write out/graphs (every case, undriven) and stop")
    args = ap.parse_args(argv)
    configuration = C.load(C.CONFIGURATION)
    began = time.perf_counter()
    s = K.statement(configuration)
    statement_s = time.perf_counter() - began
    plans = K.cases(s)
    for path in K.export(plans, GRAPHS):
        print(f"wrote {path}")
    recipes = ["# Each case's ops on the statement, in order", ""]
    for case, ops in K.recipe(plans).items():
        recipes += [f"## {case} ({len(ops)} ops)", "", *(f"    {op}" for op in ops), ""]
    (GRAPHS / "recipes.md").write_text("\n".join(recipes))
    if args.export_only:
        return
    rows = []
    for case in args.cases:
        print(f"== {case}", flush=True)
        rows.append(measure(configuration, s, case, args.runs))
    write(rows, args.runs, statement_s)


if __name__ == "__main__":
    main()
