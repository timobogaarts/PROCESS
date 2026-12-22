"""The paper's distributed architectures on Helias, side by side: the optimum each finds
and what it costs, with only the architecture changed.

Every case is built by one chain of graph operations from the file's problem under
SAND (`chain.py`): SAND; the sequential (`Opt` split into a magnet and a plasma stage, the
magnet with its own objective `0.2 R0` and floor `b_t >= 5`); ALC over those stages as they
are; ALC with the magnet's stage conditions split off and deleted (the file's problem,
distributed); and SAND again, the last ALC with every condition combined into one problem.
Two checks: the stages' ALC combined the same way, and the combined SAND with the
coordination split off and the links uncut (`sand`'s problem again). Each case's graph is
exported, undriven, to `out/graphs/<case>.json` (what the paper's figures draw), with every
case's ops in `out/graphs/recipes.md` (as printed) and `out/graphs/recipes.csv` (by kind,
what `table.py` counts).

What is the same in every case:

- **The problem.** The file's problem (`problem.problem_model`), under SAND as
  `tab:architectures` solves it; the sequential and the ALC cases add the magnet stage's
  conditions where they say.
- **The start.** The file's design; every coupling copy from the MDA at it.
- **The optimiser.** SLSQP (`SlsqpDriver`) for every optimisation problem, at its
  defaults (`ftol` 1e-8, scaled `x / x_start`), `max_iter` `study.MAX_ITER` (500), its
  coupling conditions scaled by the MDA (`study.condition_scale`); a problem holding
  several objectives minimises their sum. The ALC stages alone stop at `ftol`
  `chain.STAGE_FTOL` (1e-10). ALC is cottax's ALC preset, coordinated as Tosserams, Etman &
  Rooda (2008) do (`chain.py`, *Driving ALC*): the port's `MethodOfMultipliers` (Eqs.
  24-27) over the port's `InnerLoop` (Eq. 28, Anderson-mixed sweeps), every weight from
  `chain.INITIAL_WEIGHT`.

Each case is built and compiled once, in a process of its own; the first solve is reported as **cold** (it
includes compilation), then `runs` more solves of the same compiled graph are timed
(**warm**, mean and standard deviation). Every count is checked to be the same in every
run. Counts:

- **Overarching loop**: ALC's outer iterations, each an inner loop and a multiplier
  update (`sweeps` and `multiplier_updates` count them both); none for the others.
- **Sub-optimisers**: per optimisation problem, its SLSQP solves and their iterations
  in total over a run (ALC solves each part once per inner-loop sweep), and how many
  solves SLSQP did not report as converged.

Writes `out/benchmark.csv` (one row per case), `out/benchmark_problems.csv` (one per
problem), `out/benchmark.md` (the tables) and `out/graphs/`. Run with `run_benchmark.sh`, or

    python paper_tests/distributed_architectures/benchmark.py [--runs 5] [--cases sand sequential ...]
    python paper_tests/distributed_architectures/benchmark.py --export-only   # the graphs alone
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing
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


TITLES = {"sand": "SAND", "sequential": "sequential", "alc_stages": "ALC, the sequential's stages",
          "alc": "ALC", "sand_combined": "SAND, combined from ALC",
          "sand_stages": "SAND, combined from ALC over the stages",
          "sand_round": "SAND, round trip"}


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
             f"compilation included. ALC is over the sequential split's two parts (27 "
             f"consistency constraints), built by cottax's ALC preset and coordinated as "
             f"Tosserams, Etman & Rooda (2008) do: the port's `MethodOfMultipliers` (Eqs. "
             f"24-25, β {K.BETA}, γ {K.GAMMA}; stop Eqs. 26-27 at {K.TOLERANCE:g}) over the "
             f"port's `InnerLoop` (stop Eq. 28 at {K.TOLERANCE / 100:g}, at most "
             f"{K.MAX_SWEEPS} sweeps), each solve warm-started. Departures from their base "
             f"case, for convergence: every weight starts at {K.INITIAL_WEIGHT}; the inner "
             f"loop's sweeps are Anderson-mixed; the stages' SLSQP `ftol` is "
             f"{K.STAGE_FTOL:g}. The combined SAND cases hold `v = w = 0`, so every "
             f"penalty is zero; the round trip is `sand`'s problem again.", "",
             "| Case | COE | vs SAND | 0.2 R0 | Max violation | Overarching loop | Sub-optimiser iterations (solves) | Cold (s) | Warm (s) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        vs = "—" if ref is None or r["case"] == "sand" else f"{r['coe'] / ref - 1:+.2e}"
        loop = "—" if r["sweeps"] is None else f"{r['updates']} outer iterations"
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


def write_recipes(plans) -> None:
    """Every case's ops from the file's problem, in order: `recipes.md` as printed, and
    `recipes.csv` by kind (the op's class, a preset one op), one row per op, which
    `table.py` counts. Its first line is the provenance of the code that built them."""
    recipes = ["# Each case's ops from the file's problem, in order", ""]
    for case, ops in K.recipe(plans).items():
        recipes += [f"## {case} ({len(ops)} ops)", "", *(f"    {op}" for op in ops), ""]
    (GRAPHS / "recipes.md").write_text("\n".join(recipes))
    prov = provenance()
    with open(GRAPHS / "recipes.csv", "w", newline="") as f:
        f.write(f"# {prov['date']} on {prov['host']}; PROCESS {prov['process']}, "
                f"cottax {prov['cottax']}\n")
        w = csv.writer(f)
        w.writerow(["case", "position", "op"])
        for case, plan in plans.items():
            for i, op in enumerate(plan.ops):
                w.writerow([case, i, type(op).__name__])
    print(f"wrote {GRAPHS / 'recipes.md'}, {GRAPHS / 'recipes.csv'}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--cases", nargs="*", default=list(CASES), choices=list(CASES))
    ap.add_argument("--export-only", action="store_true",
                    help="write out/graphs (every case, undriven) and stop")
    args = ap.parse_args(argv)
    if args.export_only:
        exported()
        return
    # Each step in a process of its own: one process keeps every case's compiled program,
    # and the ALC cases need more memory than a workstation has left after the cases before.
    rows = []
    with multiprocessing.get_context("spawn").Pool(1, maxtasksperchild=1) as pool:
        statement_s = pool.apply(exported)
        for case in args.cases:
            print(f"== {case}", flush=True)
            rows.append(pool.apply(measured, (case, args.runs)))
    write(rows, args.runs, statement_s)


def exported() -> float:
    """The statement built, every case's graph and ops written (`out/graphs`); the seconds
    the statement took."""
    began = time.perf_counter()
    s = K.statement(C.load(C.CONFIGURATION))
    statement_s = time.perf_counter() - began
    plans = K.cases(s)
    for path in K.export(plans, GRAPHS):
        print(f"wrote {path}", flush=True)
    write_recipes(plans)
    return statement_s


def measured(case, runs) -> dict:
    """`measure` of `case`, from a statement of its own."""
    configuration = C.load(C.CONFIGURATION)
    return measure(configuration, K.statement(configuration), case, runs)


if __name__ == "__main__":
    main()
