"""What the sweep found, from `out/` alone, nothing run:

- `out/summary.csv`: one row per variant -- its structure (unknowns, equalities,
  problems, nesting), the solve from the file's start (status, iterations, model calls,
  objective, times), the random starts (valid, converged, successful, success rate,
  median iterations of the successful), and the eval/Jacobian times.
- `out/comparison_snellius.csv`: the corners beside the paper table's own rows
  (`../architectures/out`, Snellius), column by column, with the ratio this/there.
  Where IDF and SAND coincide the corner is set beside both: Snellius ran them in one
  process, so SAND's `cold_s` there is a compile-cache hit on IDF's and only IDF's is a
  cold compile, as every `cold_s` here is.
- `out/table.tex`: the paper's `tabular` of `summary.csv`, one block per machine
  (optimisations first, then root finds), one row per variant; with `--paper` also its
  copy `architecture_variants_table.tex` in `PAPER`, as `../architectures/table.py`
  writes the architecture table.

    $PY paper_tests/architecture_variants/table.py [--paper]
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path

import common

SOLVE = f"solve_{common.SCHEME}_{common.OPTIMISER}"
ITERATION = f"iteration_{common.SCHEME}"
STRUCTURE = f"structure_{common.SCHEME}"

SUMMARY = ("problem", "unknowns", "equalities", "inequalities", "nodes", "problems", "nested",
           "status", "exit_code", "exit_message", "iterations", "values", "jacobians", "fused", "objf",
           "inner", "inner_sizes", "top_models", "inner_steps", "inner_steps_values",
           "model_evals", "model_evals_values", "count_check",
           "assemble_s", "cold_s", "warm_s", "model_s",
           "starts", "starts_valid", "starts_converged", "starts_success", "success_rate",
           "starts_iterations_median", "starts_inner_steps_median", "starts_model_evals_median",
           "starts_exit_codes", "starts_count_check_max", "starts_s",
           "evaluate_ms", "jacobian_ms", "serial_us", "serial_jacobian_us", "compile_s")
COMPARED = {SOLVE: ("iterations", "objf", "cold_s", "warm_s", "model_s", "values", "jacobians", "fused"),
            ITERATION: ("evaluate_ms", "jacobian_ms", "serial_us", "serial_jacobian_us", "compile_s")}


def rows_of(folder: str, root=None) -> dict:
    root = common.OUT if root is None else root
    out = {}
    for path in sorted((root / folder).glob("*.csv")):
        for r in common.read_rows(path):
            out[(r["configuration"], r.get("label", r.get("arm")))] = r
    return out


def ratio(a, b):
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return ""
    return a / b if b else ""


PAPER = Path(os.environ.get("GRAPH_PAPER", Path.home() / "graph_paper")) / "listings" / "process_cases"
"""Where `--paper` puts the `tabular` the paper `\\input`s: the paper checkout's
`listings/process_cases`, the checkout taken from `$GRAPH_PAPER` (default `~/graph_paper`)."""
PAPER_NAME = "architecture_variants_table.tex"

RULE = r"@{\hspace{4pt}\vrule width 0.2pt\hspace{4pt}}"
SPEC = (r"l@{\hspace{6pt}\vrule width 0.8pt\hspace{6pt}}rrrrr" + RULE + "rrrrr" + RULE + "rrr"
        + RULE + "rrr" + RULE + "rr")
COLUMNS = 19


def fixed(v, digits=2):
    """`v` to `digits` significant figures as a plain decimal (`../architectures/table.py`'s
    `fixed`); `--` for a missing value."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "--"
    if x != x:
        return "--"
    if x == 0:
        return "0"
    x = float(f"{x:.{digits}g}")
    decimals = max(0, digits - 1 - math.floor(math.log10(abs(x))))
    return f"{x:.{decimals}f}"


def cell(row, key):
    return row.get(key) or "--"


def marked(row):
    """The iteration count behind a tick (converged) or a cross (anything else)."""
    if row.get("refused"):
        return "refused"
    if not row.get("status"):
        return "--"
    mark = r"\checkmark" if row["status"] == "converged" else r"$\times$"
    return f"{mark}\\ {row.get('iterations', '')}"


def latex(summary) -> str:
    """`summary` as the paper's `tabular`: a header row per machine, a row per variant."""
    multi = lambda n, text, last=False: (  # noqa: E731
        rf"\multicolumn{{{n}}}{{c{'' if last else RULE}}}{{{text}}}")
    lines = [r"\setlength{\aboverulesep}{0pt}\setlength{\belowrulesep}{0pt}",
             rf"\begin{{tabular}}{{{SPEC}}}", r"\toprule",
             r"\rule{0pt}{2.4ex} & " + " & ".join([
                 multi(5, "structure"), multi(5, "SLSQP from the file's start"), multi(3, "iteration"),
                 multi(3, "wall time (s)"), multi(2, "100 starts", last=True)]) + r" \\",
             r"Variant & $n$ & $m_\mathrm{eq}$ & $m_\mathrm{ineq}$ & nodes & nested & iter. & values & "
             r"jac. & inner steps & model evals & eval (ms) & jac (ms) & compile (s) & cold & warm & "
             r"model & success & $f^*$ \\[0.3ex]"]
    names = list(dict.fromkeys(r["configuration"] for r in summary))
    order = sorted(names, key=lambda n: (
        next(r.get("problem") for r in summary if r["configuration"] == n) != "optimise",
        common.bench.NAMES.index(n) if n in common.bench.NAMES else len(common.bench.NAMES)))
    for name in order:
        lines += [r"\midrule", rf"\rule{{0pt}}{{2.4ex}}\texttt{{{name.replace('_', chr(92) + '_')}}}"
                  + " &" * (COLUMNS - 1) + r" \\"]
        for r in (r for r in summary if r["configuration"] == name):
            label = r["label"] + (f" ({r['preset']})" if r.get("preset") else "")
            rate = r.get("success_rate", "")
            rate = f"{float(rate):.0%}".replace("%", r"\%") if rate not in ("", "None") else "--"
            objf = fixed(r.get("objf"), 4)
            lines.append(" & ".join([
                rf"\texttt{{{label}}}", cell(r, "unknowns"), cell(r, "equalities"),
                cell(r, "inequalities"), cell(r, "nodes"), cell(r, "nested"), marked(r),
                cell(r, "values"), cell(r, "jacobians"), cell(r, "inner_steps"),
                cell(r, "model_evals"), fixed(r.get("evaluate_ms")), fixed(r.get("jacobian_ms")),
                fixed(r.get("compile_s")), fixed(r.get("cold_s")), fixed(r.get("warm_s")),
                fixed(r.get("model_s")), rate, objf]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def write_table(text, paper: bool) -> None:
    """`out/table.tex`, and with `--paper` the paper's copy, each under the provenance of
    this run of `table.py` and the runs the rows were made in (their `made` stamps)."""
    made = sorted({r.split(" ", 1)[1] for folder in (STRUCTURE, SOLVE, ITERATION)
                   for path in (common.OUT / folder).glob("*.csv")
                   for r in (x.get("made", "") for x in common.read_rows(path)) if " " in r})
    stamped = "\n".join([common.provenance("table.py").replace("#", "%"),
                         *(f"% rows made on {m}" for m in made), text])
    (common.OUT / "table.tex").write_text(stamped)
    print(f"wrote {common.shown(common.OUT / 'table.tex')}")
    if paper:
        (PAPER / PAPER_NAME).write_text(stamped)
        print(f"wrote {PAPER / PAPER_NAME}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--paper", action="store_true", help=f"also write {PAPER / PAPER_NAME}")
    args = ap.parse_args()
    structure, solve, iteration = rows_of(STRUCTURE), rows_of(SOLVE), rows_of(ITERATION)
    summary = []
    for key, s in structure.items():
        row = {"configuration": key[0], "label": key[1], "preset": s.get("preset", ""),
               "refused": s.get("refused", "") or solve.get(key, {}).get("refused", "")}
        for source in (s, solve.get(key, {}), iteration.get(key, {})):
            row.update({k: source[k] for k in SUMMARY if k in source and source[k] != ""})
        summary.append(row)
    common.write_all("table.py", common.OUT / "summary.csv", summary)

    snellius = {folder: rows_of(folder, common.ARCH / "out") for folder in COMPARED}
    mine = {SOLVE: solve, ITERATION: iteration}
    comparison = []
    for key, s in structure.items():
        for arm in filter(None, s.get("preset", "").split("/")):
            row = {"configuration": key[0], "label": key[1], "arm": arm}
            for folder, columns in COMPARED.items():
                here, there = mine[folder].get(key, {}), snellius[folder].get((key[0], arm), {})
                for c in columns:
                    row[f"{c}_here"], row[f"{c}_snellius"] = here.get(c, ""), there.get(c, "")
                    row[f"{c}_ratio"] = ratio(here.get(c), there.get(c))
            comparison.append(row)
    common.write_all("table.py", common.OUT / "comparison_snellius.csv", comparison)

    print(f"\n{'machine':24s} {'variant':7s} {'preset':8s} {'it':>4s} {'calls':>6s} {'model evals':>11s} {'success':>8s} {'warm s':>7s}")
    for r in summary:
        calls = sum(int(r.get(k, 0) or 0) for k in ("values", "jacobians", "fused"))
        rate = r.get("success_rate", "")
        rate = f"{float(rate):.0%}" if rate not in ("", "None") else "-"
        print(f"{r['configuration']:24s} {r['label']:7s} {r['preset']:8s} {r.get('iterations', '-'):>4s} "
              f"{calls:>6d} {r.get('model_evals', '-'):>11s} {rate:>8s} {float(r['warm_s']) if r.get('warm_s') else float('nan'):>7.3f}"
              f"{'  ' + r['refused'][:60] if r['refused'] else ''}")

    write_table(latex(summary), args.paper)


if __name__ == "__main__":
    main()
