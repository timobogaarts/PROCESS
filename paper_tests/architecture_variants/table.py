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
- `out/table.tex`: the paper's `tabular` of `summary.csv`, one block per optimisation
  machine (the two root finds are left out), one row per variant, each machine's best
  value in a column on a terracotta ground (`PICKS`); its success rate is the converged
  one (`converged_rate`), not `summary.csv`'s `success_rate`. With `--paper` also its
  copy `architecture_variants_full_table.tex` in `PAPER` (the appendix's), as
  `../architectures/table.py` writes the architecture table.
- `out/table_example.tex`: the same, the `EXAMPLE` machine only. With `--paper` also its
  copy `architecture_variants_table.tex` (the main text's).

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

SUMMARY = ("problem", "unknowns", "equalities", "inequalities", "nodes", "block_nodes", "problems",
           "nested", "status", "exit_code", "exit_message", "iterations", "values", "jacobians", "fused", "objf",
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
"""The main text's table: the `EXAMPLE` machine's variants only."""
PAPER_FULL = "architecture_variants_full_table.tex"
"""The appendix's table: every optimisation machine's variants."""

EXAMPLE = ("low_aspect_ratio_DEMO",)
"""The machines of the main text's table: the tokamak whose hybrid `OOF` the section draws
(`HYBRID` in the paper's `figures/process_dsm/generate_process_dsm.py`)."""

RULE = r"@{\hspace{4pt}\vrule width 0.2pt\hspace{4pt}}"
SPEC = (r"l@{\hspace{6pt}\vrule width 0.8pt\hspace{6pt}}rrrrr" + RULE + "rrrr" + RULE + "rr"
        + RULE + "rr" + RULE + "rr")
COLUMNS = 16

BEST = "E6C6B9"
"""The ground of a machine's best value in a column: the tint the paper's PROCESS DSMs
(`figures/process_dsm/generate_process_dsm.py`) fill the response models' diagonal with,
their terracotta `#c1704f` lightened."""
HIGHLIGHT = (rf"\definecolor{{variantbest}}{{HTML}}{{{BEST}}}"
             r"\providecommand{\variantbest}[1]{{\setlength{\fboxsep}{1pt}\colorbox{variantbest}{#1}}}")
"""Set by the table itself, so the paper needs only `xcolor` loaded."""

NAMED = {"IDF/SAND": "IDF"}
"""A corner's preset as the paper names it. Where IDF and SAND coincide (no implicit
model on the optimiser's cycle) the corner is IDF, as `../architectures/table.py`'s
`IDF_IS_SAND` prints it: no implicit model is in the optimiser. `summary.csv` and
`structure_minimal/` keep `IDF/SAND`, the graph being both presets'."""

PICKS = {"iterations": min, "model_evals": min, "eval_ms": min, "jac_ms": min, "warm_s": min,
         "model_s": min, "converged_rate": max}
"""The columns that mark each machine's best variant, each column on its own, and which end
of it is best."""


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


def in_ms(row, key):
    """`row[key]`, in microseconds, printed in ms; `--` for a missing value."""
    try:
        return fixed(1e-3 * float(row.get(key)))
    except (TypeError, ValueError):
        return "--"


def calls(row) -> str:
    """The optimiser's calls into the model: its value, Jacobian and fused calls, each one
    pass over the optimiser's cycle however long the nested solves in it iterate -- what
    `model_evals` multiplies (`solve.InnerCounter`). One Jacobian per SLSQP iteration;
    the line search can take more than one value call."""
    try:
        return str(sum(int(row.get(k) or 0) for k in ("values", "jacobians", "fused")))
    except ValueError:
        return "--"


def marked(row, iterations):
    """The iteration count, as printed, behind a tick (converged) or a cross (anything else)."""
    if row.get("refused"):
        return "refused"
    if not row.get("status"):
        return "--"
    mark = r"\checkmark" if row["status"] == "converged" else r"$\times$"
    return f"{mark}\\ {iterations}"


def converged_rate(row):
    """The share of the valid random starts SLSQP converged from, at whichever optimum:
    `starts_converged / starts_valid`. `success_rate` (in `summary.csv`) asks for the
    reference optimum besides; on `st_regression` a second, lower one (-16.833 against
    -16.589) takes 7-10% of the starts on every variant, and on `stellarator_helias` a few
    starts stop at 1.220 against 1.218, outside that rate's 1e-3. `None` without starts."""
    try:
        valid = int(row.get("starts_valid") or 0)
        return int(row["starts_converged"]) / valid if valid else None
    except (KeyError, TypeError, ValueError):
        return None


def cells(row) -> dict:
    """The cells of `PICKS`, as printed. `eval` and `jac` are in-program (`serial_us`,
    `serial_jacobian_us`: no dispatch in them), as the architecture table prints them."""
    rate = converged_rate(row)
    return {"iterations": row.get("iterations") or "--", "model_evals": cell(row, "model_evals"),
            "eval_ms": in_ms(row, "serial_us"), "jac_ms": in_ms(row, "serial_jacobian_us"),
            **{k: fixed(row.get(k)) for k in ("warm_s", "model_s")},
            "converged_rate": f"{rate:.0%}".replace("%", r"\%") if rate is not None else "--"}


def number(text):
    """The number a printed cell shows; `None` for `--`."""
    try:
        return float(text.replace(r"\%", ""))
    except (AttributeError, ValueError):
        return None


def counted(row, key) -> bool:
    """Whether `row` competes in column `key`: an iteration count only of a converged solve."""
    return key != "iterations" or row.get("status") == "converged"


def bests(rows) -> dict:
    """Per column of `PICKS`, the number the machine's best variant prints there, compared as
    printed, so values that print alike tie and are all marked. No entry where every
    variant prints the same: that column has no best."""
    out = {}
    for key, pick in PICKS.items():
        values = {number(cells(r)[key]) for r in rows if counted(r, key)} - {None}
        if len(values) > 1:
            out[key] = pick(values)
    return out


def latex(summary, machines=None) -> str:
    """`summary` as the paper's `tabular`: a header row per optimisation machine (only
    `machines`, when given), a row per variant, each column of `PICKS` marking the
    machine's best (`HIGHLIGHT`)."""
    multi = lambda n, text, last=False: (  # noqa: E731
        rf"\multicolumn{{{n}}}{{c{'' if last else RULE}}}{{{text}}}")
    lines = [HIGHLIGHT, r"\setlength{\aboverulesep}{0pt}\setlength{\belowrulesep}{0pt}",
             rf"\begin{{tabular}}{{{SPEC}}}", r"\toprule",
             r"\rule{0pt}{2.4ex} & " + " & ".join([
                 multi(5, "structure"), multi(4, "iteration counts"), multi(2, "iter. time (ms)"),
                 multi(2, "wall time (s)"), multi(2, "convergence", last=True)]) + r" \\",
             r"Variant & $n$ & $m_\mathrm{eq}$ & $m_\mathrm{ineq}$ & nodes & nested & opt. & "
             r"calls & inner & model & eval & jac & warm & model & rate & $f^*$ \\[0.3ex]"]
    optimisations = [r for r in summary if r.get("problem") == "optimise"]
    names = [n for n in dict.fromkeys(r["configuration"] for r in optimisations)
             if machines is None or n in machines]
    order = sorted(names, key=lambda n: (
        common.bench.NAMES.index(n) if n in common.bench.NAMES else len(common.bench.NAMES)))
    for name in order:
        lines += [r"\midrule", rf"\rule{{0pt}}{{2.4ex}}\texttt{{{name.replace('_', chr(92) + '_')}}}"
                  + " &" * (COLUMNS - 1) + r" \\"]
        rows = [r for r in optimisations if r["configuration"] == name]
        best = bests(rows)
        for r in rows:
            preset = NAMED.get(r.get("preset"), r.get("preset"))
            label = r["label"] + (f" ({preset})" if preset else "")
            shown = {k: rf"\variantbest{{{t}}}" if k in best and counted(r, k) and number(t) == best[k] else t
                     for k, t in cells(r).items()}
            lines.append(" & ".join([
                rf"\texttt{{{label}}}", cell(r, "unknowns"), cell(r, "equalities"),
                # the optimiser's cycle (`bench.block_nodes`), as the architecture table prints it
                cell(r, "inequalities"), cell(r, "block_nodes"), cell(r, "nested"),
                marked(r, shown["iterations"]), calls(r), cell(r, "inner_steps"), shown["model_evals"],
                shown["eval_ms"], shown["jac_ms"], shown["warm_s"], shown["model_s"],
                shown["converged_rate"], fixed(r.get("objf"), 4)]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def write_table(name, paper_name, text, paper: bool) -> None:
    """`out/<name>`, and with `--paper` the paper's copy `paper_name`, each under the
    provenance of this run of `table.py` and the runs the rows were made in (their `made`
    stamps)."""
    made = sorted({r.split(" ", 1)[1] for folder in (STRUCTURE, SOLVE, ITERATION)
                   for path in (common.OUT / folder).glob("*.csv")
                   for r in (x.get("made", "") for x in common.read_rows(path)) if " " in r})
    stamped = "\n".join([common.provenance("table.py").replace("#", "%"),
                         *(f"% rows made on {m}" for m in made), text])
    (common.OUT / name).write_text(stamped)
    print(f"wrote {common.shown(common.OUT / name)}")
    if paper:
        (PAPER / paper_name).write_text(stamped)
        print(f"wrote {PAPER / paper_name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--paper", action="store_true",
                    help=f"also write {PAPER / PAPER_NAME} and {PAPER / PAPER_FULL}")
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

    write_table("table.tex", PAPER_FULL, latex(summary), args.paper)
    write_table("table_example.tex", PAPER_NAME, latex(summary, EXAMPLE), args.paper)


if __name__ == "__main__":
    main()
