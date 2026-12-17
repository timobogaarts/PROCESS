"""The paper's `tabular` of the distributed architectures (`chain.py`), from `benchmark.py`'s rows.

Reads `out/benchmark.csv` (one row per case) and `out/benchmark_problems.csv` (one per
problem), writes `out/table.tex` (a booktabs `tabular` for `\\input`) and prints it, as
`../architectures/table.py` does for the architecture table. With `--paper` it also
writes the paper's copy, `distributed_architectures_table.tex`, into `PAPER`.

One block per case: a row `all` with the whole case (coordination counts, solves and
iterations summed over its problems, the answer, the times), then one row per problem
with its own solves and iterations. Columns:

- **coordination**: ALC's sweeps and multiplier updates; `--` for a case with no
  overarching loop.
- **SLSQP solves**: solves, iterations, iterations per solve (per problem only) and
  solves SLSQP did not report as converged.
- **answer**: COE, its relative difference to SAND's, the major radius `R_0` (the
  magnet's own objective is `0.2 R_0`) and the largest constraint violation, from the
  case's first run.
- **wall time (s)**: building the graph, the first solve (cold, compilation included)
  and the mean of the warm solves.

The stamp on the first line is the rows' own: `benchmark.md`'s provenance, not this
script's run.

    python paper_tests/distributed_architectures/table.py [--paper]
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path

OUT = Path(__file__).parent / "out"

PAPER = Path(os.environ.get("GRAPH_PAPER", Path.home() / "graph_paper")) / "listings" / "process_cases"
"""Where `--paper` puts the `tabular` the paper `\\input`s: the paper checkout's
`listings/process_cases`, the checkout taken from `$GRAPH_PAPER` (default `~/graph_paper`)."""
PAPER_NAME = "distributed_architectures_table.tex"

TITLES = {"sand": "SAND", "sequential": "Sequential", "alc_stages": r"ALC (stages)",
          "alc": "ALC", "sand_combined": r"SAND (combined)", "sand_stages": r"SAND (stages)",
          "sand_round": r"SAND (round trip)"}
"""Working names, the paper's to choose. `(stages)`: the magnet stage's own objective,
`0.2 R_0`, and floor, `b_t \\geq 5`, kept (`chain.stage_conditions`); `(combined)`: an ALC case
with every condition combined into one problem (`chain.combine`)."""

RULE = r"@{\hspace{4pt}\vrule width 0.2pt\hspace{4pt}}"
SPEC = (r"ll@{\hspace{6pt}\vrule width 0.8pt\hspace{6pt}}rr" + RULE + "rrrr" + RULE + "rrrr"
        + RULE + "rrr")
COLUMNS = 15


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


def sci(v, digits=2):
    """`v` to `digits` significant figures in scientific notation, set as
    `$m\\times10^{e}$`; `--` for a missing value, `0` for zero."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "--"
    if x != x:
        return "--"
    if x == 0:
        return "0"
    mantissa, exponent = f"{x:.{digits - 1}e}".split("e")
    return rf"${mantissa}\times10^{{{int(exponent)}}}$"


def per_solve(p):
    """Iterations per solve: in full where it is a whole number (exact), else to two
    significant figures, as the times."""
    try:
        iterations, solves = int(p["iterations"]), int(p["solves"])
    except (TypeError, ValueError):
        return fixed(p.get("iterations_per_solve"))
    if not solves:
        return "--"
    return str(iterations // solves) if iterations % solves == 0 else fixed(iterations / solves)


def count(v):
    return v if v not in ("", None) else "--"


def read(name):
    with open(OUT / name, newline="") as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def stamp():
    """The provenance line of the run the rows come from, off `benchmark.md`."""
    md = (OUT / "benchmark.md").read_text().splitlines()
    line = next((x for x in md if x and not x.startswith(("#", "|"))), "")
    return "% benchmark.py, " + line.split(". Every")[0].replace("`", "")


def table(cases, problems):
    multi = lambda n, text, last=False: (  # noqa: E731
        rf"\multicolumn{{{n}}}{{c{'' if last else RULE}}}{{{text}}}")
    lines = [r"\setlength{\aboverulesep}{0pt}\setlength{\belowrulesep}{0pt}",
             rf"\begin{{tabular}}{{{SPEC}}}", r"\toprule",
             r"\rule{0pt}{2.4ex} & & " + " & ".join([
                 multi(2, "coordination"), multi(4, "SLSQP solves"), multi(4, "answer"),
                 multi(3, "wall time (s)", last=True)]) + r" \\",
             r"Architecture & problem & sweeps & updates & solves & iter. & iter./solve & "
             r"failed & COE & vs SAND & $R_0$ (m) & max viol. & build & cold & warm \\[0.3ex]"]
    for case in cases:
        name = case["case"]
        vs = "--" if name == "sand" else sci(case["coe_vs_sand"])
        lines += [r"\midrule",
                  rf"\rule{{0pt}}{{2.4ex}}{TITLES.get(name, name)} & all & "
                  + " & ".join([count(case["sweeps"]), count(case["multiplier_updates"]),
                                case["solves"], case["iterations"], "--", case["failed_solves"],
                                fixed(case["coe"], 4), vs, fixed(case["rmajor"], 4),
                                sci(case["max_violation"]),
                                fixed(case["build_s"]), fixed(case["cold_s"]),
                                fixed(case["warm_mean_s"])]) + r" \\"]
        for p in (p for p in problems if p["case"] == name):
            lines.append(rf" & \texttt{{{p['problem']}}} & & & {p['solves']} & {p['iterations']} & "
                         rf"{per_solve(p)} & {p['failed_solves']} & & & & & & & \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--paper", action="store_true", help=f"also write {PAPER / PAPER_NAME}")
    args = ap.parse_args(argv)
    text = stamp() + "\n" + table(read("benchmark.csv"), read("benchmark_problems.csv"))
    (OUT / "table.tex").write_text(text)
    print(f"wrote {OUT / 'table.tex'}")
    if args.paper:
        (PAPER / PAPER_NAME).write_text(text)
        print(f"wrote {PAPER / PAPER_NAME}")
    print(text)


if __name__ == "__main__":
    main()
