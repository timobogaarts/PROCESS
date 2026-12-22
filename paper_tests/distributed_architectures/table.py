"""The paper's `tabular` of the distributed architectures (`chain.py`), from `benchmark.py`'s rows.

Reads `out/benchmark.csv` (one row per case), `out/benchmark_problems.csv` (one per
problem) and `out/graphs/recipes.csv` (every case's ops by kind, written by `benchmark.py`,
`--export-only` included), writes `out/table.tex` (a booktabs `tabular` for `\\input`) and prints it, as
`../architectures/table.py` does for the architecture table. With `--paper` it also
writes the paper's copy, `distributed_architectures_table.tex`, into `PAPER`.

One block per case of `benchmark.csv`, but for those in `DROPPED`: a row under the case's
title with the whole case (solves and iterations summed over its problems, the answer),
then, for a case of more than one problem, one indented row per problem with its own
solves and iterations. A case of one problem (SAND's `Opt`) is its one row. Set across
both columns of the paper (`table*`): one column for the case and its problems, each
header on one line, the lines around the `tabular` ended with `%` so that no space
widens the box the paper sets it in. The `tabular` keeps its natural width. Columns:

- **Operations from previous**: the ops that take the row above's case to this one's,
  by `recipes.csv` (the first row's, from the file's problem), counted and listed by kind
  in the order each kind first comes, a preset one op. With a case in `DROPPED` between
  two rows, its ops are the row below's. Each row's ops must continue the row above's
  (`steps`). Every list is set in a ragged-right `\\parbox` of one width, the least at
  which every list takes at most two lines broken between ops: measured by LaTeX where
  the table is set, so in its font (`measure`). Beside a case's problem rows its list
  is smashed to its first line's depth, so its second line sits beside the first problem
  rather than pushing it down; a case of one problem takes its list's two lines.
- **SLSQP** (not `SLSQP solves`, which widens its two columns): solves and iterations.
  ALC's solves count its sweeps: each stage is solved once per sweep, plus once.
- **answer**: COE, its relative difference to the preset SAND's, the major radius `R_0`
  (the magnet's own objective is `0.2 R_0`) and the largest constraint violation, from
  the case's first run.

The benchmark's other columns (ALC's sweeps and multiplier updates, the solves SLSQP did
not report as converged, the wall times) stay in `out/benchmark.csv` and `benchmark.md`.

The stamp on the first line is the rows' own: `benchmark.md`'s provenance, not this
script's run; the second, the ops': `recipes.csv`'s.

    python paper_tests/distributed_architectures/table.py [--paper]
"""

from __future__ import annotations

import argparse
import collections
import csv
import math
import os
from pathlib import Path

OUT = Path(__file__).parent / "out"
RECIPES = OUT / "graphs" / "recipes.csv"

PAPER = Path(os.environ.get("GRAPH_PAPER", Path.home() / "graph_paper")) / "listings" / "process_cases"
"""Where `--paper` puts the `tabular` the paper `\\input`s: the paper checkout's
`listings/process_cases`, the checkout taken from `$GRAPH_PAPER` (default `~/graph_paper`)."""
PAPER_NAME = "distributed_architectures_table.tex"

TITLES = {"sand": "SAND", "sequential": "Sequential", "alc_stages": r"ALC (MOO)",
          "alc": "ALC", "sand_combined": r"SAND (bare combine)", "sand_stages": r"SAND (stages)",
          "sand_round": r"SAND"}
"""Working names, the paper's to choose. `SAND` names both ends of the chain: the file's
problem under the SAND preset, and the same problem again where the chain ends
(`chain.uncombine`: the coordination split off and deleted, the links uncut); `MOO`: the
magnet stage's own objective, `0.2 R_0`, and floor, `b_t \\geq 5`, kept beside COE
(`chain.stage_conditions`); `(bare combine)`: an ALC case with every condition combined
into one problem, the links still cut (`chain.combine`)."""

DROPPED = ("sand_combined", "sand_stages")
"""Cases the benchmark runs that the table leaves out: `sand_combined`, the step between
`alc` and `sand_round`, and `sand_stages`, the check of `alc_stages`' answer."""

RULE = r"@{\hspace{4pt}\vrule width 0.2pt\hspace{4pt}}"
SPEC = r"l@{\hspace{6pt}\vrule width 0.8pt\hspace{6pt}}rl" + RULE + "rr" + RULE + "rrrr"
COLUMNS = 9

MEASURE = r"""% The ops' lists: each in a \parbox of \opslistwidth, the least width at which every list
% takes at most two lines broken between ops (\opsbreak: one way to break a list, line 1
% then line 2; \opslistdone: the list's best way, the widest list's taken).
\ifdefined\opslistwidth\else\newlength\opslistwidth\newlength\opslistbest\newlength\opslistone\newlength\opslisttwo\fi
\def\opsbreak#1#2{\settowidth\opslistone{#1}\settowidth\opslisttwo{#2}%
\ifdim\opslisttwo>\opslistone\opslistone=\opslisttwo\fi\ifdim\opslistone<\opslistbest\opslistbest=\opslistone\fi}%
\def\opslistdone{\ifdim\opslistbest>\opslistwidth\opslistwidth=\opslistbest\fi\opslistbest=\maxdimen}%
\def\opslist#1{\parbox[t]{\opslistwidth}{\raggedright\hyphenpenalty=10000 #1}}%
\opslistwidth=0pt\opslistbest=\maxdimen"""
"""What `measure` writes before the `tabular`. The lists are measured in the font the
paper sets the table in; `\\hyphenpenalty` keeps a word whole, so a list breaks only
between ops, as measured."""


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
    """`v` to `digits` significant figures in E notation, `4.4e-2`, set as plain text so
    both signs print as hyphens, shorter than a math minus; `--` for a missing value, `0`
    for zero."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "--"
    if x != x:
        return "--"
    if x == 0:
        return "0"
    mantissa, exponent = f"{x:.{digits - 1}e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def read(name):
    with open(OUT / name, newline="") as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def stamp():
    """The provenance line of the run the rows come from, off `benchmark.md`, and that of
    the ops, off `recipes.csv`."""
    md = (OUT / "benchmark.md").read_text().splitlines()
    line = next((x for x in md if x and not x.startswith(("#", "|"))), "")
    with open(RECIPES) as f:
        ops = f.readline().removeprefix("#").strip()
    return ("% benchmark.py, " + line.split(". Every")[0].replace("`", "")
            + "\n% ops: benchmark.py (recipes.csv), " + ops)


def steps(shown, recipes) -> dict:
    """`{case: [op, ...]}` for each case of `shown`, in order: the ops after those of the
    case before it (the first case's, all of them). Refuses a case whose ops do not
    continue those of the case before."""
    ops = collections.defaultdict(list)
    for r in sorted(recipes, key=lambda r: int(r["position"])):
        ops[r["case"]].append(r["op"])
    out, before = {}, []
    for case in shown:
        mine = ops[case]
        if mine[:len(before)] != before:
            raise SystemExit(f"{case}: its ops do not continue those of the row above")
        out[case], before = mine[len(before):], mine
    return out


NAMES = {"UncutStated": "Uncut", "Extract": "Uncombine", "Split": "Uncombine"}
"""cottax's op classes by the paper's names: the paper's Cut is cottax's `StatedCut` (the
cut and its statement `copy = place`), so its inverse, Uncut, is `UncutStated`; the paper's
Uncombine, the inverse of Combine, is cottax's `Extract` (the conditions over given places
into a new node) and `Split` (one node per relation and objective)."""


def kinds(ops) -> list:
    """`ops` by kind (`NAMES`), in the order each kind first comes: `[54$\\times$\\op{Cut}, ...]`."""
    return [(f"{n}$\\times$" if n > 1 else "") + rf"\op{{{kind}}}"
            for kind, n in collections.Counter(NAMES.get(op, op) for op in ops).items()]


def measure(lists) -> list:
    """The lines that set `\\opslistwidth` from `lists` (each a list of `kinds`): for each,
    every way to set it on one line or two, broken between ops."""
    lines = [MEASURE]
    for items in lists:
        ways = [(", ".join(items), "")] + [(", ".join(items[:k]) + ",", ", ".join(items[k:]))
                                          for k in range(1, len(items))]
        lines.append("".join(rf"\opsbreak{{{a}}}{{{b}}}" for a, b in ways) + r"\opslistdone%")
    return lines


def table(cases, problems, recipes):
    multi = lambda n, text, last=False: (  # noqa: E731
        rf"\multicolumn{{{n}}}{{c{'' if last else RULE}}}{{{text}}}")
    shown = [c for c in cases if c["case"] not in DROPPED]
    step = steps([c["case"] for c in shown], recipes)
    lines = [*measure([kinds(step[c["case"]]) for c in shown]),
             r"\setlength{\aboverulesep}{0pt}\setlength{\belowrulesep}{0pt}%",
             rf"\begin{{tabular}}{{{SPEC}}}", r"\toprule",
             r"\rule{0pt}{2.4ex} & " + " & ".join([
                 multi(2, "Operations from previous"), multi(2, "SLSQP"),
                 multi(4, "answer", last=True)]) + r" \\",
             r"Architecture & \# & list & solves & iter. & COE & vs preset & $R_0$ (m) "
             r"& max viol. \\[0.3ex]"]
    for case in shown:
        name = case["case"]
        vs = "--" if name == "sand" else sci(case["coe_vs_sand"])
        own = [p for p in problems if p["case"] == name]
        ops = rf"\opslist{{{', '.join(kinds(step[name]))}}}"
        if len(own) > 1:  # its second line beside the first problem's row
            ops = rf"\raisebox{{0pt}}[\height][0pt]{{{ops}}}"
        lines += [r"\midrule",
                  rf"\rule{{0pt}}{{2.4ex}}{TITLES.get(name, name)} & "
                  + " & ".join([str(len(step[name])), ops,
                                case["solves"], case["iterations"],
                                fixed(case["coe"], 4), vs, fixed(case["rmajor"], 4),
                                sci(case["max_violation"])]) + r" \\"]
        # One problem: the case's row is its row already.
        for p in (own if len(own) > 1 else []):
            lines.append(rf"\quad\texttt{{{p['problem']}}} & & & {p['solves']} & "
                         rf"{p['iterations']} & & & & \\")
    lines += [r"\bottomrule", r"\end{tabular}%"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--paper", action="store_true", help=f"also write {PAPER / PAPER_NAME}")
    args = ap.parse_args(argv)
    text = stamp() + "\n" + table(read("benchmark.csv"), read("benchmark_problems.csv"),
                                  read(RECIPES.relative_to(OUT)))
    (OUT / "table.tex").write_text(text)
    print(f"wrote {OUT / 'table.tex'}")
    if args.paper:
        (PAPER / PAPER_NAME).write_text(text)
        print(f"wrote {PAPER / PAPER_NAME}")
    print(text)


if __name__ == "__main__":
    main()
