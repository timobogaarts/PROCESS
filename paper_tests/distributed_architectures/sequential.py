"""Two optimisers in sequence on one graph: the magnet, then the plasma.

PROCESS states one problem over all eight of Helias's iteration variables. Here it is
split into two, solved one after the other on the same models:

- **OptMagnet** sizes the coil: the variables the TF constraints reach (`b_t`,
  `rmajor`, `tdmptf`, `fcutfsu`), those constraints, and its own objective,
  figure of merit 10 (`b_t`) maximised, with `rmajor <= 27 m`.
- **OptPlasma** finds the operating point: the remaining variables (`te`, `dene`,
  `hfact`, `f_alpha`), the remaining constraints, and the file's merit, COE.

No variable belongs to both, and nothing the plasma computes is read by the magnet, so
the run order is derived: magnet, then plasma, which reads the magnet's answer as
given. Not equivalent to the file's problem: the magnet stage optimises its own
objective, not COE.

The recipe starts from the base problem (`partition.base`) and follows the three steps of
jaxgraph's `examples/sellar_plans.py`, one op at a time; inside each stage it does what
SAND does to the whole problem (the same cuts and closures, the coil solve
absorbed). A split whose two problems lie on one cycle is refused (`refused_split`).

Re-implemented from `functional_process/architecture_examples/two_opt_driver` (removed
in a62a1fac, last run 2026-09-16 at cottax a3e4c56), which minimised `rmajor` with
`b_t >= 5 T`. The magnet stage now does the reverse: it maximises `b_t` with `rmajor`
bounded by the stage's own `RMAJOR_MAX`. Bounded at `rmajor <= 26.29 m`, that problem's
answer, it returns the same point (the 2026-12-16 sweep).

    python paper_tests/distributed_architectures/sequential.py [--rmajor-max 27.0] [--no-sand]
"""

from __future__ import annotations

import argparse

import cottax.assemblies.jax as cx
from cottax.core import Delete, FunctionalNode, Mint, Plan
from cottax.consumers.architectures import Combine
from cottax.relational import Determine, Undetermine
from cottax.core.realisation import implemented

from functional_process.cottax.models.constraints import NUMERICS, CostOfElectricity, area_of
from functional_process.models import objectives as O

import partition as C

MAGNET = C.node("OptMagnet")
PLASMA = C.node("OptPlasma")
MAGNET_MERIT_NODE = C.node("merit_magnet")

MAGNET_MERIT = NUMERICS.place("merit_magnet")
"""Where the magnet stage's objective is computed, beside the file's merit."""

B_T = area_of("b_plasma_toroidal_on_axis").place("b_plasma_toroidal_on_axis")


class StageUpper(Mint):
    """A stage's own upper bound on a variable, where it is not the file's."""


RMAJOR_MAX = 27.0
"""The magnet stage's upper bound on `rmajor` (m; the file's is 30). Without it the magnet
drives `rmajor` to 30 m and `b_t` to 9.1 T, and the plasma stage stops at SLSQP's
iteration cap, infeasible. The plasma stage converges up to 27 m (`b_t` 5.9 T) and not
at 28 m (7.1 T): the 2026-12-16 sweep."""


def magnet_merit():
    """Figure of merit 10, `b_t`, at `MAGNET_MERIT`, which the magnet stage maximises.
    WORKAROUND(FR-10): a plain body for the inserted function."""
    return implemented(FunctionalNode((B_T,), (MAGNET_MERIT,)),
                       lambda b_t: O.objective_metric_10(b_t))


def _with_upper(relations, x, upper):
    """`relations` with `x`'s upper bound read from `upper` instead."""
    out = []
    for r in relations:
        if r.op is cx.Le and r.lhs == x and r.rhs is not None and r.rhs.spelling.startswith("^upper."):
            out.append(cx.Relation(x, upper, cx.Le))
        else:
            out.append(r)
    return tuple(out)


def recipe(b: C.Base, part: C.Partition, rmajor_max=RMAJOR_MAX) -> tuple:
    """The sequential split as a recipe on the base problem, in the Sellar plans' three steps.

    1. **Remove.** SAND's cuts of the cycles inside the plasma; `Opt` and the coil solve
       undetermined, and `Opt` deleted (its relations are split between the stages).
    2. **Assemble.** The magnet stage (`Opt`'s bounds of its design, `rmajor`'s upper one
       at `rmajor_max`, and the coil constraints) and its objective function, the plasma
       stage (`Opt`'s bounds of its design, the other constraints, `Opt`'s objective),
       SAND's closures; the closures combined into the plasma, the coil solve into the
       magnet.
    3. **Add.** Each stage determined: its design and what was combined into it. Both
       at the root: the plasma reads the magnet's answer, so it runs after.
    """
    stages = {"magnet": part.magnet_nodes, "plasma": part.plasma_nodes}
    label = {"magnet": MAGNET, "plasma": PLASMA}
    design = {"magnet": part.magnet_design, "plasma": part.plasma_design}
    ids = {"magnet": tuple(C.cid(c) for c in part.magnet_constraints),
           "plasma": tuple(C.cid(c) for c in (*part.plasma_equalities, *part.plasma_inequalities))}
    owner = {c.at: b.owner(stages, c.at) for c in b.closures}
    owner |= {s: b.owner(stages, s) for s in b.solves}

    # 1. Remove
    ops = [cut for c in b.closures for cut in c.cuts]
    ops.append(Undetermine(C.TOP))
    ops += [Undetermine(s) for s in b.solves]
    ops.append(Delete((C.TOP,)))

    # 2. Assemble
    magnet = b.share(design["magnet"], ids["magnet"])
    extra = ()
    if rmajor_max is not None:
        rmajor = design["magnet"][1]
        magnet = _with_upper(magnet, rmajor, StageUpper()(rmajor))
        extra = (StageUpper()(rmajor),)
    ops.append(C.insert(MAGNET, C.condition(MAGNET_MERIT, magnet,
                                            (*C.held_parameters(b, magnet), *extra),
                                            sense=cx.Max)))
    ops.append(C.insert(MAGNET_MERIT_NODE, magnet_merit()))
    plasma = b.share(design["plasma"], ids["plasma"])
    ops.append(C.insert(PLASMA, C.condition(b.objective.place, plasma,
                                            C.held_parameters(b, plasma))))
    ops += [C.insert(c.at, C.requirement_of(c)) for c in b.closures]
    for k in ("magnet", "plasma"):
        if mine := tuple(n for n, o in owner.items() if o == k):
            ops.append(Combine(label[k], (label[k], *mine), cx.RelationalCondition))

    # 3. Add
    for k in ("magnet", "plasma"):
        absorbed = (*(u for s in b.solves if owner[s] == k for u in b.graph[s].owns_inside),
                    *(m for c in b.closures if owner[c.at] == k for m in c.copies))
        ops.append(Determine(label[k], (*design[k], *absorbed)))
    return tuple(ops)


def plan(configuration, part, rmajor_max=RMAJOR_MAX) -> tuple:
    """`(base model, plan, given)`: the base problem, the recipe on it, and the values the
    recipe adds (the magnet stage's `rmajor` bound)."""
    b = C.base(configuration)
    assert b.objective.place == C.MERIT and configuration.problem.minimise is CostOfElectricity
    p = Plan(b.graph)
    for op in recipe(b, part, rmajor_max):
        p = p + op
    C.refuse_shared_cycles(p.graph, (MAGNET, PLASMA))
    rmajor = part.magnet_design[1]
    given = {} if rmajor_max is None else {StageUpper()(rmajor): float(rmajor_max)}
    return b.model, p, given


def _slsqp():
    """The port's SLSQP driver, imported where a stage is driven by it.

    WORKAROUND, until the port's driver layer follows cottax's reworked driver API (as
    `partition`'s): the port's drivers do not import on cottax `da-tower`. Then: import
    `SlsqpDriver` at the top again and restore the defaults `optimiser=SlsqpDriver`."""
    return C._drivers()[1].SlsqpDriver


def driven(configuration, part, env, traces, rmajor_max=RMAJOR_MAX, optimiser=None,
           max_iter=C.MAX_ITER) -> tuple:
    """`(model, graph, given)`: the recipe applied, each stage answered by `optimiser`
    (the port's SLSQP by default)."""
    optimiser = _slsqp() if optimiser is None else optimiser
    m, p, given = plan(configuration, part, rmajor_max)
    graph = C.drive(p, (MAGNET, PLASMA), env, traces, max_iter=max_iter, optimiser=optimiser).graph
    return m, graph, given


def graph(configuration, rmajor_max=RMAJOR_MAX):
    """The recipe as drawn: each stage, and every other problem, driven by cottax's shipped
    drivers (SLSQP, Picard, Newton), not solved.

    WORKAROUND, until the port's driver layer follows cottax's reworked driver API (as
    `partition`'s): `driven` drives the stages with the port's SLSQP, which does not import
    on cottax `da-tower`; the drawing shows the same problems, driven by cottax's own.
    Then: draw `driven(configuration, C.partition(configuration), {}, {})[1]` and delete
    this."""
    _m, p, _given = plan(configuration, C.partition(configuration), rmajor_max)
    return (p + cx.absolute.drive(cx.ScipyMinimize(), cx.Picard(), cx.Newton())).graph


def run(configuration, rmajor_max=RMAJOR_MAX, env=None, state=None, optimiser=None,
        max_iter=C.MAX_ITER) -> dict:
    part = C.partition(configuration)
    if env is None:
        state, env = C.mda_env(configuration)
    traces: dict = {}
    m, graph, given = driven(configuration, part, env, traces, rmajor_max, optimiser, max_iter)
    inputs = C.values(graph, state, {**dict(m.given), **given}, env, set(part.design))
    out, seconds = C.timed(graph, inputs)
    rows = {str(t): C.report(graph, out, t, traces[t]) for t in (MAGNET, PLASMA)}
    return {"graph": graph, "out": out, "seconds": seconds, "rows": rows, "part": part,
            "design": {C.short(d): C.number(out, d) for d in part.design},
            "coe": C.number(out, C.MERIT), "magnet_merit": C.number(out, MAGNET_MERIT)}


def refused_split(configuration):
    """The obvious alternative, machine `{b_t, rmajor, te, dene, hfact, f_alpha}` against
    TF conductor `{tdmptf, fcutfsu}`, as the same recipe: COE reads the conductor and the
    conductor constraints read `b_t` and `rmajor`, so both problems land on one cycle.
    Returns the refusal."""
    part = C.partition(configuration)
    tf = part.magnet_local
    machine = tuple(d for d in part.design if d not in tf)
    split = C.Partition(**{**part.__dict__, "magnet_design": tf, "plasma_design": machine})
    try:
        plan(configuration, split, rmajor_max=None)
    except (ValueError, TypeError) as refusal:
        return refusal
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rmajor-max", type=float, default=RMAJOR_MAX)
    ap.add_argument("--no-sand", action="store_true")
    args = ap.parse_args(argv)
    configuration = C.load(C.CONFIGURATION)
    print(C.reach_table(configuration), "\n")
    part = C.partition(configuration)
    print("magnet design:", [C.short(d) for d in part.magnet_design],
          " shared:", [C.short(d) for d in part.shared])
    print("plasma design:", [C.short(d) for d in part.plasma_design])
    print("magnet constraints:", [C.cid(c) for c in part.magnet_constraints])
    print("plasma constraints:", [C.cid(c) for c in (*part.plasma_equalities, *part.plasma_inequalities)])
    print(f"{len(part.magnet_nodes)} magnet models, {len(part.plasma_nodes)} plasma models, "
          f"{len(part.crossing)} places cross magnet -> plasma, {len(part.back)} back\n")

    _, p, _ = plan(configuration, part, args.rmajor_max)
    print("the recipe, on the base problem:")
    for op in p.ops:
        text = repr(op)
        print("  ", text if len(text) < 140 else text[:137] + "...")
    print()

    result = run(configuration, args.rmajor_max)
    print(f"solved in {result['seconds']:.1f} s (cold: includes compilation)")
    for name, row in result["rows"].items():
        print(f"  {name:14s} {row['status']:10s} status {row['vmcon_status']} "
              f"iterations {row['iterations']:3d}  max|eq| {row['max_eq']:.1e}  min ie {row['min_ie']:+.1e}")
    print("  design:", {k: round(v, 4) for k, v in result["design"].items()})
    print(f"  COE {result['coe']:.6f}   magnet merit (b_t, maximised) {result['magnet_merit']:.4f}")

    refusal = refused_split(configuration)
    print("\nthe split {b_t, rmajor, te, dene, hfact, f_alpha} | {tdmptf, fcutfsu}:",
          "scheduled -- unexpected" if refusal is None else f"refused:\n  {str(refusal)[:600]}")

    if not args.no_sand:
        ref = C.sand(configuration, optimiser=_slsqp())
        print(f"\nSAND (SLSQP): {ref['status']}, {ref['iterations']} iterations, COE {ref['objf']:.6f}")
        print(f"sequential: COE {result['coe']:.6f} ({100 * (result['coe'] / ref['objf'] - 1):+.2f} %)")
    return result


if __name__ == "__main__":
    main()
