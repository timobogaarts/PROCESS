"""The two problems of the sequential split, as the paper's table: read off its graph.

`sequential.plan` builds the split on Helias: `OptMagnet`, then `OptPlasma`, each a
condition node at the root. This reads each node's condition from the planned graph --
its unknowns, objective and relations, and the values its bounds are read from -- and
sets them in the four columns of the scenario tables (`../reference_problems.py`, whose
short forms and layout it reuses): design variables with their bounds, objective,
equality and inequality constraints, each by its PROCESS number (`ixc`,
`i_figure_merit`, `icc`).

What SAND adds inside a stage has no PROCESS number and is marked `$\\dagger$`:

- the magnet's coil intersect root find, absorbed: its unknown, the winding-pack radial
  width, and its residual;
- the plasma's three coupling copies and their consistency equalities `^copy.x = x`.

A bound that is the stage's own, not the file's (the magnet's `rmajor <= 27 m`), is marked
`$\\ast$`. A key under the table says both, and names the symbols the scenario tables'
symbol table (`tab:problem-symbols`) does not have.

Every relation of both nodes is accounted for, and the result is checked against the
module's own statement of the split (`partition.partition`, `MAGNET_CONSTRAINTS`,
`sequential.RMAJOR_MAX`) and against the file's problem: the two stages together hold its
variables, bounds and constraints, each once.

    python paper_tests/distributed_architectures/sequential_problems.py [--paper]

writes `out/sequential_problems.tex`, and with `--paper` the paper's copy, which the
paper `\\input`s at the end of its scenario appendix.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # `reference_problems`, beside this folder

import cottax.assemblies.jax as cx  # noqa: E402

import partition as C  # noqa: E402
import reference_problems as R  # noqa: E402
import sequential as S  # noqa: E402

OUT = HERE / "out"
PAPER = Path(os.environ.get("GRAPH_PAPER", Path.home() / "graph_paper")) / "listings" / "process_cases"
"""Where `--paper` puts the `.tex`: the paper checkout's `listings/process_cases`, the
checkout taken from `$GRAPH_PAPER` (default `~/graph_paper`)."""
PAPER_NAME = "sequential_problems.tex"

STAGES = {"magnet": S.MAGNET, "plasma": S.PLASMA}
"""The two problems, in the order they run, by the names `table.py` gives them."""

MERITS = {S.MAGNET_MERIT: 10}
"""Figures of merit a stage optimises that are not the file's: the magnet's
`merit_magnet`, `sequential.magnet_merit`'s `objective_metric_10` (PROCESS's figure of
merit 10, toroidal field; the stage maximises it). The file's own merit is read off the
configuration."""

PAPER_CONSTRAINT_SHORT = {65: R._m(r"\sigma_\mathrm{VV,quench} \le\mathrm{max}")}
"""Constraints the paper's copy of `reference_problems.tex` prints differently from
`reference_problems.CONSTRAINT_SHORT` (edited there by hand): the paper's form, so the
two tables agree."""

AUXILIARY = {
    ".stellarator.wp_width_r_min": (
        ("w", "WP"), ("r", "WP"), "TF winding-pack radial width, coil intersect residual"),
    ".physics.nd_plasma_fuel_ions_vol_avg": (
        ("n", "fuel"), None, "volume-averaged fuel ion density"),
    ".physics.nd_plasma_ions_total_vol_avg": (
        ("n", "i"), None, "volume-averaged total ion density"),
    ".fwbs.f_ster_div_single": (
        ("f", "div"), None, "solid-angle fraction of one divertor"),
}
"""`place -> ((letter, subscript), residual's (letter, subscript), meaning)` for each
unknown SAND adds inside a stage: an implicit model's unknown (with its residual), or a
coupling variable (its copy hatted on the letter, as the paper's `\\hat{y}_2`). An
unknown not here stops the script."""


def _symbol(x: str, hat: bool = False, which: int = 0) -> str:
    """`x`'s symbol (`which=1`: its residual's) as LaTeX maths, without `$`."""
    letter, sub = AUXILIARY[x][which]
    return (rf"\hat{{{letter}}}" if hat else letter) + rf"_\mathrm{{{sub}}}"

DAGGER = r"$\dagger$"
STAR = r"$^\ast$"


@dataclasses.dataclass
class Stage:
    """One stage's condition, sorted into the table's columns."""

    design: list = dataclasses.field(default_factory=list)
    """`(ixc, lower, upper, own_lower, own_upper)`, in the node's order."""
    merit: int | None = None
    """PROCESS figure of merit, negative where maximised."""
    equalities: list = dataclasses.field(default_factory=list)
    inequalities: list = dataclasses.field(default_factory=list)
    residuals: list = dataclasses.field(default_factory=list)
    """Unknowns an implicit model's residual (`^cond.x = 0`) determines."""
    copies: list = dataclasses.field(default_factory=list)
    """Coupling variables `x` whose copy `^copy.x` is an unknown, closed by `^copy.x = x`."""


def _prefixed(place, prefix: str):
    """`place` without its leading `^prefix` segment, as a spelling, else `None`."""
    head = f"^{prefix}."
    return place.spelling[len(head) - 1:] if place.spelling.startswith(head) else None


def read_stage(condition, values: dict, file_merit: int, file_bounds: dict) -> Stage:
    """`condition` sorted into a `Stage`; every relation and unknown accounted for."""
    stage = Stage()
    unknowns = {u.spelling: u for u in condition.unknowns}
    lower, upper = {}, {}
    for r in condition.relations:
        lhs, rhs = r.lhs, r.rhs
        if r.op is cx.Le and rhs is not None and rhs.spelling in unknowns and lhs is not None:
            lower[rhs.spelling] = lhs
        elif r.op is cx.Le and lhs is not None and lhs.spelling in unknowns and rhs is not None:
            upper[lhs.spelling] = rhs
        elif rhs is None and lhs.spelling.startswith(".constraints.c"):
            icc = int(lhs.spelling.rsplit(".c", 1)[1])  # the place `C.cid` reads off a declaration
            {cx.Eq: stage.equalities, cx.Le: stage.inequalities}[r.op].append(icc)
        elif r.op is cx.Eq and rhs is None and (x := _prefixed(lhs, "cond")) in unknowns:
            stage.residuals.append(x)
        elif r.op is cx.Eq and rhs is not None and _prefixed(lhs, "copy") == rhs.spelling:
            stage.copies.append(rhs.spelling)
        else:
            raise ValueError(f"a relation the table has no column for: {r!r}")

    for spelling, place in unknowns.items():
        if place in R.IXC:
            if spelling not in lower or spelling not in upper:
                raise ValueError(f"{spelling} is not bounded on both sides")
            lo, hi = values[lower[spelling]], values[upper[spelling]]
            own_lo = _prefixed(lower[spelling], "lower") != spelling
            own_hi = _prefixed(upper[spelling], "upper") != spelling
            if not own_lo and lo != file_bounds[place][0]:
                raise ValueError(f"{spelling}: lower bound {lo}, the file's {file_bounds[place][0]}")
            if not own_hi and hi != file_bounds[place][1]:
                raise ValueError(f"{spelling}: upper bound {hi}, the file's {file_bounds[place][1]}")
            stage.design.append((R.IXC[place], float(lo), float(hi), own_lo, own_hi))
        elif spelling in stage.residuals or _prefixed(place, "copy") in stage.copies:
            if spelling in lower or spelling in upper:
                raise ValueError(f"{spelling}, an unknown SAND adds, is bounded")
        else:
            raise ValueError(f"{spelling}: neither a design variable nor an unknown SAND adds")
    for x in (*stage.residuals, *stage.copies):
        if x not in AUXILIARY:
            raise KeyError(f"no symbol for {x}: add it to AUXILIARY")

    (objective,) = condition.objectives
    fom = file_merit if objective.place == C.MERIT else MERITS[objective.place]
    stage.merit = abs(fom) if objective.sense is cx.Min else -abs(fom)
    return stage


def read(configuration) -> tuple[dict, dict]:
    """`({name: Stage}, given)` off the sequential split's planned graph."""
    part = C.partition(configuration)
    model, plan, given = S.plan(configuration, part)
    values = {**dict(model.given), **given}
    problem = configuration.problem
    file_merit = R._figure_of_merit(problem)
    file_bounds = dict(problem.design)
    stages = {name: read_stage(plan.graph[label].condition, values, file_merit, file_bounds)
              for name, label in STAGES.items()}
    check(stages, part, problem, file_merit)
    return stages, given


def check(stages: dict, part, problem, file_merit: int) -> None:
    """The table against the module's own statement of the split and the file's problem."""
    magnet, plasma = stages["magnet"], stages["plasma"]
    ixc = lambda places: [R.IXC[p] for p in places]  # noqa: E731
    assert [d[0] for d in magnet.design] == ixc(part.magnet_design), "magnet design"
    assert [d[0] for d in plasma.design] == ixc(part.plasma_design), "plasma design"
    assert not magnet.equalities and sorted(magnet.inequalities) == sorted(C.MAGNET_CONSTRAINTS)
    assert sorted(plasma.equalities) == sorted(C.cid(c) for c in part.plasma_equalities)
    assert sorted(plasma.inequalities) == sorted(C.cid(c) for c in part.plasma_inequalities)
    # together: the file's problem, each variable and constraint once
    assert sorted(d[0] for s in stages.values() for d in s.design) == sorted(ixc(problem.design))
    assert sorted(i for s in stages.values() for i in s.equalities) == \
        sorted(C.cid(c) for c in problem.equalities)
    assert sorted(i for s in stages.values() for i in s.inequalities) == \
        sorted(C.cid(c) for c in problem.inequalities)
    assert magnet.merit == -MERITS[S.MAGNET_MERIT] and plasma.merit == file_merit  # maximised
    own = [(d[0], "lower", d[1]) for s in stages.values() for d in s.design if d[3]]
    own += [(d[0], "upper", d[2]) for s in stages.values() for d in s.design if d[4]]
    assert own == [(R.IXC[part.magnet_design[1]], "upper", S.RMAJOR_MAX)], f"stage-own bounds {own}"


# ---------------------------------------------------------------------- LaTeX


def _variable(ixc: int, lower: float, upper: float, own_lo: bool, own_hi: bool,
              docs: dict) -> str:
    """`form ∈ [lower, upper] unit`, as `reference_problems.short_variable`, a bound
    starred where it is the stage's own."""
    form, unit = R.VARIABLE_SHORT.get(ixc) or (R.tex_label(R.variable_description(ixc, docs)), "")
    lo = rf"\num{{{lower:g}}}" + (STAR if own_lo else "")
    hi = rf"\num{{{upper:g}}}" + (STAR if own_hi else "")
    return rf"{form} $\in$ [{lo}, {hi}]" + (f" {unit}" if unit else "")


def _constraint(icc: int) -> str:
    return PAPER_CONSTRAINT_SHORT.get(icc) or R.short_constraint(icc)


def _lists(stage: Stage, docs: dict) -> list:
    """The four columns' `(number, text)` entries; SAND's additions last, daggered."""
    design = [(i, _variable(i, lo, hi, own_lo, own_hi, docs))
              for i, lo, hi, own_lo, own_hi in stage.design]
    design += [(DAGGER, R._m(_symbol(x))) for x in stage.residuals]
    design += [(DAGGER, R._m(_symbol(x, hat=True))) for x in stage.copies]
    objective = [(abs(stage.merit), R.short_objective(stage.merit))]
    equalities = [(i, _constraint(i)) for i in sorted(stage.equalities)]
    equalities += [(DAGGER, R._m(f"{_symbol(x, which=1)}({_symbol(x)}) = 0"))
                   for x in stage.residuals]
    equalities += [(DAGGER, R._m(f"{_symbol(x, hat=True)} = {_symbol(x)}")) for x in stage.copies]
    inequalities = [(i, _constraint(i)) for i in sorted(stage.inequalities)]
    return [entries or [("", "none")] for entries in (design, objective, equalities, inequalities)]


def _key(stages: dict, given: dict, file_bounds: dict) -> str:
    """The line under the table: what the dagger and the star mark, and the symbols
    `tab:problem-symbols` does not define."""
    added = [x for s in stages.values() for x in (*s.residuals, *s.copies)]
    implicit = [x for s in stages.values() for x in s.residuals]
    symbols = []
    for x in added:
        sym = _symbol(x) if AUXILIARY[x][1] is None else f"{_symbol(x)}, {_symbol(x, which=1)}"
        symbols.append(R._m(sym) + f": {AUXILIARY[x][2]}")
    (stage_bound,) = given
    side, at = next((s, i) for s, i in (("lower", 0), ("upper", 1))
                    if _prefixed(stage_bound, f"stage{s}") is not None)
    file_value = next(b[at] for p, b in file_bounds.items()
                      if p.spelling == _prefixed(stage_bound, f"stage{side}"))
    return (
        rf"{DAGGER}\,added by SAND inside the stage, no PROCESS number: "
        + ("the implicit model's unknown and residual" if implicit else "")
        + ("; " if implicit and len(added) > len(implicit) else "")
        + (r"the coupling copies $\hat{x}$ and their consistency $\hat{x} = x$"
           if len(added) > len(implicit) else "")
        + ". "
        + rf"{STAR}\,the stage's own {side} bound (input file: \num{{{file_value:g}}}). "
        + "; ".join(symbols) + "."
    )


def provenance() -> str:
    def head(repo: Path) -> str:
        def run(*a):
            return subprocess.run(["git", "-C", str(repo), *a], capture_output=True,
                                  text=True, check=False).stdout.strip()
        return (run("log", "-1", "--format=%h") or "unknown") + ("+dirty" if run("status", "--porcelain") else "")
    import cottax
    return f"PROCESS {head(HERE)}, cottax {head(Path(cottax.__file__).resolve().parent)}"


def latex(stages: dict, given: dict, file_bounds: dict, docs: dict) -> str:
    """One `table*`: the scenario tables' four columns, a block per stage in run order,
    the key under it."""
    widths = R._widths(R.WIDTHS, R.SEPARATORS)
    full = r"\multicolumn{4}{@{}l@{}}"
    body = []
    for n, (name, stage) in enumerate(stages.items()):
        if n:
            body.append(r"\midrule")
        body += [
            full + rf"{{{R._TOP}\texttt{{{name}}}}} \tabularnewline",
            " &\n".join(R._tex_list(entries, w)
                        for entries, w in zip(_lists(stage, docs), widths, strict=True))
            + r" \tabularnewline",
        ]
    return "\n".join([
        "% Generated by PROCESS's paper_tests/distributed_architectures/sequential_problems.py",
        f"% -- regenerate, do not edit. {provenance()}. Needs booktabs and siunitx.",
        "",
        r"\begin{table*}[htbp]",
        r"\centering\scriptsize",
        r"\caption{}  % TODO: caption -- the two problems of the sequential split of "
        r"stellarator_helias, magnet stage then plasma stage, as read off its graph",
        r"\label{tab:problem-sequential}",
        R._UNBROKEN,
        r"\begin{tabular}{" + R._spec(R.WIDTHS, R.SEPARATORS) + "}",
        r"\toprule",
        R._tex_row(
            (
                r"design variables (\texttt{ixc})",
                "objective",
                r"equality constraints (\texttt{icc})",
                r"inequality constraints (\texttt{icc})",
            ),
            R._TOP + R._BOTTOM,
        ),
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\multicolumn{4}{@{}p{\textwidth}@{}}{\raggedright" + R._TOP + " "
        + _key(stages, given, file_bounds) + r"} \tabularnewline",
        r"\end{tabular}",
        r"\end{table*}",
        "",
    ])


def summary(stages: dict) -> str:
    """The table in plain text, for the terminal."""
    lines = []
    for name, s in stages.items():
        lines += [
            f"{name}: figure of merit {s.merit:+d} (+ minimised, - maximised)",
            "  ixc  " + ", ".join(f"{i} [{lo:g}{'*' if own_lo else ''}, {hi:g}{'*' if own_hi else ''}]"
                                   for i, lo, hi, own_lo, own_hi in s.design),
            f"  eq   {sorted(s.equalities)}   ineq {sorted(s.inequalities)}",
            f"  SAND residuals {s.residuals}   copies {s.copies}",
        ]
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--paper", action="store_true", help=f"also write {PAPER / PAPER_NAME}")
    args = ap.parse_args(argv)
    configuration = C.load(C.CONFIGURATION)
    stages, given = read(configuration)
    print(summary(stages))
    tex = latex(stages, given, dict(configuration.problem.design), R.field_docs())
    OUT.mkdir(exist_ok=True)
    (OUT / PAPER_NAME).write_text(tex)
    print(f"wrote {OUT / PAPER_NAME}")
    if args.paper:
        PAPER.mkdir(parents=True, exist_ok=True)
        (PAPER / PAPER_NAME).write_text(tex)
        print(f"wrote {PAPER / PAPER_NAME}")


if __name__ == "__main__":
    main()
