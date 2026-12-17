"""The paper's distributed architectures on Helias: one chain of graph operations that
leaves SAND, passes a sequential and two ALC architectures, and comes back to SAND.

    sand                   the file's problem under SAND: `tab:architectures`' graph
    └── sequential         Extract(Opt -> OptMagnet), then the magnet stage's own conditions,
        │                  min 0.2 R0 and B_t >= 5 T, combined into the magnet
        └── alc_stages     the 27 links cut, their consistency relaxed into both stages and
            │              coordinated: ALC over the sequential's stages, as they are
            ├── sand_stages     (check) every condition combined into one problem
            └── alc        Extract(the stage conditions off the magnet), Delete them: the
                │          file's problem, distributed
                └── sand_combined   every condition combined into one problem: SAND,
                    │               with the 27 links cut as well
                    └── sand_round  (check) the coordination split off and deleted, the
                                    links uncut: `sand`'s problem again (`same_problem`)

Each step changes one thing, so neighbours in the table differ by it alone:
`sequential` -> `alc_stages` the coordination (the same stages, the same conditions);
`alc_stages` -> `alc` the stage conditions (both of them, at one node); `alc` ->
`sand_combined` the structure (the same conditions, nested apart or combined).

**Extract** (cottax `Extract(node, at, places)`, the inverse of `Combine(node, (node,
at), kind)`) takes every relation and objective a node states over the given places alone
to a new node at `at`; the rest stays at `node`. It never divides a relation (one over
places on both sides is refused) and never moves an unknown: a problem is undetermined
first and each side determined after. It needs the node unnested and undriven.

**sand -> sequential.** SAND's `Opt` holds the file's problem whole: every bound and
constraint, `min COE`, the coil's winding-pack residual and the plasma's three closures,
over the eight design variables, the winding-pack width and the closures' copies.
`Undetermine(Opt)`; `Extract(Opt -> OptMagnet)` over the magnet's places (`partition.parts`):
`b_t`, `rmajor`, `tdmptf`, `fcutfsu` (so their bounds), the coil constraints' outputs
(c32, c34, c35, c65, c82, c83) and the winding-pack residual; `Determine` of each: the
magnet over its four variables and the winding-pack width, `Opt` (the plasma, `min COE`
among what it keeps) over the rest. The data flows one way, magnet to plasma, so the two
problems share no cycle and run in that order, with no Cut and no Nest. The magnet then
minimises nothing: the stage conditions give it its own objective, figure of merit 1
(`0.2 rmajor`), and the floor `b_t >= 5 T`, without which it drives `b_t` to the file's
4 T and leaves the plasma no feasible point. Each is a function and a condition on its
output, `Insert`ed, and both `Combine`d into the magnet. The floor is stated as PROCESS
states a limit, `g = 1 - b_t / 5 <= 0`, not as a bound: a bound on `b_t` is stated over
`b_t` alone, as the file's own bounds are, and no `Extract` could take it apart from them
(cottax's `Split`, which atomises a node, could, with a `Combine` of the atoms after).

**sequential -> alc_stages.** The stages stay as they are; only the coordination changes.
Every link the plasma reads of the magnet is `Cut` onto the plasma's own copy, which the
plasma's problem also determines. The penalty `phi(c) = v'c + |w o c|^2`, `c = (copy -
value) / |reference|`, is inserted once per stage (each reads every link, so each `phi`
holds all 27) and minimised by it: `Insert` of the function and of the condition
minimising it, `Combine` into the stage's problem. The consistency `c` is inserted as a
function. The magnet's penalty reads the plasma's copies as last swept (`Cut` onto
`^copy`): Gauss-Seidel, magnet first. The coordination is `Insert`ed (each swept copy
equal to the copy it reads, `c = 0`), `Determine`d over the swept copies, the multipliers
`v` and the weights `w`, and both stages are `Nest`ed in it. Its driver (`anderson.py`)
moves the copies and updates `v`: the alternating direction, the inner fixed point
combined into the coordination. At `c = 0` this is `min COE + 0.2 R0` with the floor,
not the file's problem.

**alc_stages -> alc.** The magnet `Unnest`ed and undetermined; `Extract(OptMagnet ->
stage_magnet)` over `0.2 rmajor` and the floor's `g`, taking `min 0.2 R0` and `g <= 0`;
the magnet determined and nested again; `Delete` of `stage_magnet` and of the two
functions. The floor goes with the objective: it stood in for the plasma's constraints,
which ALC now carries to the magnet through the penalty. With no objective of its own the
magnet minimises its penalty alone, and at `c = 0` the two problems' optimality
conditions are the file's.

**alc -> sand_combined.** Both stages `Unnest`ed from the coordination, `v` and `w`
undetermined, and the coordination and the magnet `Combine`d into `Opt`. Undetermined, `v`
and `w` are inputs, held at zero (`HELD`): each `phi` is then zero everywhere, so `Opt`
minimises COE alone, subject to every condition of `sand` and to the links' consistency.
That is SAND by the paper's definition (every consistency and residual condition in the
one optimiser) with a different cut: the 27 links, and the copies the sweep read, cut as
well. `sand_stages` is the same step on `alc_stages`: the check of its answer.

**sand_combined -> sand_round.** `Undetermine(Opt)`; `Extract(Opt -> Coordination)` over the
swept copies, the links' copies, `c` and both `phi`, taking the coordination's relations
and both `min phi`; `Opt` determined over SAND's unknowns; `Delete` of what was split off
and of `phi` and `c`; `Uncut` of each of the 27 links. What remains is `sand`'s problem: the same
nodes, `Opt` the same relations, objective and unknowns, in another order (`same_problem`).

The two `Mint`s are hand-written (FR-5), the function bodies plain jax (FR-10), as in `alc.py`. A problem
holding several objectives is answered by the port's SLSQP minimising their sum
(`contracts.PortMinimisation`).
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

import cottax.assemblies.jax as cx
from cottax.consumers.json import write_json
from cottax.consumers.architectures import Combine
from cottax.core import Cut, Delete, FunctionalNode, Insert, Mint, Nest, Plan, Uncut, Unnest
from cottax.core.conditional import DriverChoice, Steps
from cottax.core.realisation import implemented
from cottax.relational import Determine, Undetermine

from functional_process.cottax import study
from functional_process.cottax.architectures.drivers import SlsqpDriver
from functional_process.cottax.models.constraints import NUMERICS, area_of
from functional_process.cottax.problem import bound_values
from functional_process.models import objectives as O

import alc as A
import anderson
import partition as C

MAGNET, PLASMA = C.MAGNET, C.PLASMA
PARTS = C.PARTS
KIND = cx.RelationalCondition
"""The condition class every `Combine` of the chain folds into."""

CASES = ("sand", "sequential", "alc_stages", "alc", "sand_combined", "sand_stages", "sand_round")
"""In table order: the chain, then its two checks."""

COMBINED = ("sand_combined", "sand_stages")
"""The cases that combine a coordination into one problem: `v` and `w` held (`HELD`)."""

# ---------------------------------------------------------------- the names the chain adds

TOP = C.TOP
"""SAND's problem: where the chain starts, the plasma's problem once split, and where it
combines back."""
PROBLEM = {MAGNET: C.node("OptMagnet"), PLASMA: TOP}

MAGNET_MERIT = NUMERICS.place("merit_magnet")
"""The magnet's own objective, figure of merit 1, beside the file's merit."""
RMAJOR = area_of("rmajor").place("rmajor")
MAGNET_MERIT_NODE = C.node("merit_magnet")
MIN_MAGNET_MERIT = C.node("min_merit_magnet")

BT_MIN = 5.0
"""The magnet stage's floor on `b_t`, above the file's 4 T: without it the magnet drives
`b_t` to 4 T and leaves the plasma no feasible point."""
FLOOR_PLACE = NUMERICS.place("floor_magnet")
"""The floor as PROCESS states a limit: `1 - b_t / BT_MIN`, held `<= 0`."""
FLOOR_NODE = C.node("floor_magnet")
FLOOR = C.node("require_floor_magnet")
STAGE = C.node("stage_magnet")
"""Where `unstage` takes the stage conditions, to delete them."""


class StageLower(Mint):
    """A stage's own lower bound on a variable, beside the file's."""


class PlasmaCopy(Mint):
    """The plasma's own copy of a quantity the magnet computes. WORKAROUND(FR-5)."""


COPY = PlasmaCopy()
OBJECTIVE = {k: A.ALC.place(f"objective_{k}") for k in PARTS}
"""What each stage's penalty function computes: its `phi`."""
PENALTY = {k: C.node(f"objective_{k}") for k in PARTS}
MIN_PENALTY = {k: C.node(f"min_objective_{k}") for k in PARTS}
CONSISTENCY, COORDINATION = A.CONSISTENCY, A.COORDINATION
MULTIPLIER, WEIGHT, INCONSISTENCY = A.MULTIPLIER, A.WEIGHT, A.INCONSISTENCY

HELD = (MULTIPLIER, WEIGHT)
"""What a combined coordination no longer determines: inputs, valued at zero (`inputs`),
so that every `phi` is zero everywhere."""


# ---------------------------------------------------------------- what every step reads


@dataclasses.dataclass(frozen=True)
class Statement:
    """The file's problem (`problem_model`, as SAND starts from it) and what the steps
    read of it: the two stages, SAND's work inside them, the consistency's scales, and one
    MDA at the file's design."""

    configuration: object
    model: object
    parts: C.Disciplines
    sand: C.Base
    """SAND's recipe on the file's problem: its relations by bound and constraint, its
    closures and solves."""
    cons: A.Consistency
    state: object
    env: object

    @property
    def owner(self) -> dict:
        """The stage each closure (by its `at`) and each solve belongs to."""
        b, nodes = self.sand, self.parts.nodes
        return ({c.at: b.owner(nodes, c.at) for c in b.closures}
                | {s: b.owner(nodes, s) for s in b.solves})

    @property
    def links(self) -> dict:
        """`{the plasma's copy: the magnet's place}`, every link."""
        return dict(zip(self.cons.copies, self.cons.values, strict=True))

    @property
    def swept(self) -> tuple:
        """The plasma's copies the magnet's penalty reads as last swept: those of every
        link touching the magnet (all 27)."""
        return tuple(self.cons.copies[j] for j in self.cons.touching(MAGNET, self.parts.links))


def statement(configuration) -> Statement:
    d = C.parts(configuration)
    state, env = C.mda_env(configuration)
    b = C.base(configuration)
    return Statement(configuration, b.model, d, b, consistency(d, env), state, env)


def consistency(d: C.Disciplines, env, floor=1e-6) -> A.Consistency:
    """The 27 consistency constraints, as `alc.consistency` makes them, the copies the
    plasma's."""
    return A.Consistency(tuple(COPY(k.place) for k in d.links), tuple(k.place for k in d.links),
                         np.asarray([max(abs(float(np.asarray(env[k.place]))), floor)
                                     for k in d.links]))


def function(body, reads, owns):
    """A function node's definition (not a graph operation). WORKAROUND(FR-10)."""
    return implemented(FunctionalNode(tuple(reads), tuple(owns)), body)


def moved(s: Statement) -> tuple:
    """The coordination's relations that move its unknowns each sweep: each swept copy to
    the copy it reads."""
    return tuple(cx.Relation(cx.Copy()(x), x, cx.Eq) for x in s.swept)


def coordination_relations(s: Statement) -> tuple:
    """Every relation of the coordination: `moved`, then the consistency held at zero."""
    return (*moved(s), cx.Relation(INCONSISTENCY, None, cx.Eq))


def penalty_body(index, reference):
    """`phi` over the consistency constraints at `index`: `body(v, w, copy_0, value_0,
    ...)`. Not divided by its curvature, as `alc.penalty_body` is: the objectives it is
    summed with are separate conditions here, and `v = w = 0` makes it zero."""
    idx = np.asarray(index)
    scale = 1.0 / np.asarray(reference)[idx]

    def body(v, w, *flat):
        c = A._mismatch(flat, scale)
        return jnp.sum(v[idx] * c) + jnp.sum((w[idx] * c) ** 2)

    return body


def floor_body(lower, b_t):
    """`1 - b_t / lower`: the floor as PROCESS normalises a limit. WORKAROUND(FR-10)."""
    return 1.0 - b_t / lower


def _unique(places) -> tuple:
    return tuple(dict.fromkeys(x for x in places if x is not None))


# ---------------------------------------------------------------- the steps


def sand(s: Statement) -> Plan:
    """The file's problem under SAND, as `tab:architectures` builds it (`study.block_plan`)."""
    return Plan(s.model.graph) + cx.absolute.sand(TOP, study.RULE)


def _relations_of(b: C.Base, at) -> tuple:
    """The relations a closure (by its `at`) or a solve brought into SAND's `Opt`."""
    closure = next((c for c in b.closures if c.at == at), None)
    node = closure.definition if closure is not None else b.graph[at]
    return tuple(node.condition.relations)


def magnet_places(s: Statement, parameters) -> tuple:
    """What the magnet's share of SAND's `Opt` is stated over: its design variables (so
    their bounds), its constraints' outputs, and whatever its closures and solves state
    over (the winding-pack residual), the parameters left out."""
    b, d, owner = s.sand, s.parts, s.owner
    mine = (*(r for x in d.designs[MAGNET] for r in b.bounds[x]),
            *(b.constraints[C.cid(c)] for c in d.constraints[MAGNET]),
            *(r for at, o in owner.items() if o == MAGNET for r in _relations_of(b, at)))
    return _unique(x for r in mine for x in (r.lhs, r.rhs) if x not in parameters)


def stages(p: Plan, s: Statement) -> Plan:
    """`Undetermine(Opt)`; `Extract(Opt -> OptMagnet)` over the magnet's places; each side
    determined, the magnet over its design and the winding-pack width, `Opt` (the plasma)
    over the rest."""
    b, d, owner = s.sand, s.parts, s.owner
    cond = p.graph[TOP].condition
    owned = tuple(cond.owns_inside)
    absorbed = (*(u for x in b.solves if owner[x] == MAGNET for u in b.graph[x].owns_inside),
                *(m for c in b.closures if owner[c.at] == MAGNET for m in c.copies))
    magnet = tuple(u for u in owned if u in (*d.designs[MAGNET], *absorbed))
    p = p + Undetermine(TOP)
    p = p + cx.Extract(TOP, PROBLEM[MAGNET], magnet_places(s, cond.parameters))
    p = p + Determine(PROBLEM[MAGNET], magnet)
    return p + Determine(TOP, tuple(u for u in owned if u not in magnet))


def stage_conditions(p: Plan, s: Statement) -> Plan:
    """The magnet stage's own objective, `0.2 rmajor`, and its floor, `1 - b_t / BT_MIN
    <= 0`: each a function and a condition on its output, inserted, and both combined into
    the magnet's problem."""
    b_t = s.parts.designs[MAGNET][0]
    p = p + Insert({
        MAGNET_MERIT_NODE: function(O.objective_metric_1, (RMAJOR,), (MAGNET_MERIT,)),
        MIN_MAGNET_MERIT: C.condition(MAGNET_MERIT),
        FLOOR_NODE: function(floor_body, (StageLower()(b_t), b_t), (FLOOR_PLACE,)),
        FLOOR: C.condition(relations=(cx.Relation(FLOOR_PLACE, None, cx.Le),)),
    })
    return p + Combine(PROBLEM[MAGNET], (PROBLEM[MAGNET], MIN_MAGNET_MERIT, FLOOR), KIND)


def sequential(p: Plan, s: Statement) -> Plan:
    p = stage_conditions(stages(p, s), s)
    C.refuse_shared_cycles(p.graph, tuple(PROBLEM.values()))
    return p


def coordinate(p: Plan, s: Statement) -> Plan:
    """The links cut, their consistency relaxed into both stages, and coordinated (ALC).

    TODO: built by hand on `alc.py`'s coordination (`c = 0` held), not as the paper's ALC
    recipe (`StatedCut`, `Duplicate`, `Relax`). cottax's distributed presets may be updated
    for this; once they are, build this step (and `uncombine`, by `Split` and
    `UncutStated`) on them."""
    d, cons = s.parts, s.cons
    for k in d.links:
        p = p + Cut(k.place, k.readers, COPY)
    owned = tuple(p.graph[PROBLEM[PLASMA]].owns_inside)
    p = p + Undetermine(PROBLEM[PLASMA]) + Determine(PROBLEM[PLASMA], (*owned, *cons.copies))
    index = {k: cons.touching(k, d.links) for k in PARTS}
    p = p + Insert({
        **{node: definition for k in PARTS for node, definition in (
            (PENALTY[k], function(penalty_body(index[k], cons.reference),
                                  (MULTIPLIER, WEIGHT, *cons.pairs(index[k])), (OBJECTIVE[k],))),
            (MIN_PENALTY[k], C.condition(OBJECTIVE[k])))},
        CONSISTENCY: function(A.consistency_body(cons.reference),
                              cons.pairs(range(len(cons))), (INCONSISTENCY,)),
    })
    for k in PARTS:
        p = p + Combine(PROBLEM[k], (PROBLEM[k], MIN_PENALTY[k]), KIND)
    for copy in s.swept:
        p = p + Cut(copy, (PENALTY[MAGNET],), cx.Copy())
    p = p + Insert({COORDINATION: C.condition(relations=coordination_relations(s))})
    p = p + Determine(COORDINATION, (*(r.lhs for r in moved(s)), MULTIPLIER, WEIGHT))
    for k in PARTS:
        p = p + Nest(PROBLEM[k], COORDINATION)
    return p


def unstage(p: Plan, s: Statement) -> Plan:
    """The magnet unnested and undetermined; `Extract(OptMagnet -> stage_magnet)` over `0.2
    rmajor` and the floor's `g`; the magnet determined and nested again; the stage
    conditions deleted with their functions."""
    magnet = PROBLEM[MAGNET]
    owned = tuple(p.graph[magnet].owns_inside)
    p = p + Unnest(magnet) + Undetermine(magnet)
    p = p + cx.Extract(magnet, STAGE, (MAGNET_MERIT, FLOOR_PLACE))
    p = p + Determine(magnet, owned) + Nest(magnet, COORDINATION)
    return p + Delete((STAGE, MAGNET_MERIT_NODE, FLOOR_NODE))


def combine(p: Plan, s: Statement) -> Plan:
    """Every condition of a coordinated case combined into one problem at `Opt`: the
    stages unnested, `v` and `w` undetermined (`HELD`), then `Combine`."""
    for k in PARTS:
        p = p + Unnest(PROBLEM[k])
    owned = tuple(p.graph[COORDINATION].owns_inside)
    p = p + Undetermine(COORDINATION)
    p = p + Determine(COORDINATION, tuple(u for u in owned if u not in HELD))
    return p + Combine(TOP, (TOP, PROBLEM[MAGNET], COORDINATION), KIND)


def uncombine(p: Plan, s: Statement) -> Plan:
    """`Undetermine(Opt)`; `Extract(Opt -> Coordination)` over the swept copies, the links'
    copies, `c` and both `phi`; `Opt` determined over the rest; what was split off deleted
    with `phi` and `c`; the links uncut."""
    owned = tuple(p.graph[TOP].owns_inside)
    copies = (*s.cons.copies, *(r.lhs for r in moved(s)))
    p = p + Undetermine(TOP)
    p = p + cx.Extract(TOP, COORDINATION, (*copies, INCONSISTENCY, *OBJECTIVE.values()))
    p = p + Determine(TOP, tuple(u for u in owned if u not in copies))
    p = p + Delete((COORDINATION, *PENALTY.values(), CONSISTENCY))
    for place in s.cons.values:
        p = p + Uncut(place, COPY)
    return p


def cases(s: Statement, which=CASES) -> dict:
    """`{case: plan}` for `which`, each built by the chain above (undriven)."""
    out = {"sand": sand(s)}
    out["sequential"] = sequential(out["sand"], s)
    out["alc_stages"] = coordinate(out["sequential"], s)
    out["alc"] = unstage(out["alc_stages"], s)
    out["sand_combined"] = combine(out["alc"], s)
    out["sand_stages"] = combine(out["alc_stages"], s)
    out["sand_round"] = uncombine(out["sand_combined"], s)
    return {case: out[case] for case in which}


def same_problem(a, b, label=TOP) -> list:
    """What differs between graphs `a` and `b`: the nodes they bind, each node but `label`
    as defined, and `label`'s relations, objectives, unknowns and parameters, each as a
    set (a split and a combine keep each item, not its place in the order). Empty if they
    state the same problem."""
    out = []
    na, nb = set(a.nodes), set(b.nodes)
    if na != nb:
        out.append(f"nodes only in the first: {sorted(map(str, na - nb))}; "
                   f"only in the second: {sorted(map(str, nb - na))}")
    for n in sorted(na & nb, key=str):
        if n == label:
            ca, cb = a[n].condition, b[n].condition
            for field in ("relations", "objectives", "owns_inside", "reads_outside"):
                sa, sb = set(getattr(ca, field)), set(getattr(cb, field))
                if sa != sb or len(getattr(ca, field)) != len(getattr(cb, field)):
                    out.append(f"{n} {field}: only in the first {sorted(map(str, sa - sb))}; "
                               f"only in the second {sorted(map(str, sb - sa))}")
        elif a[n] != b[n]:
            out.append(f"{n} defined differently")
    return out


# ---------------------------------------------------------------- driven and valued


INITIAL_WEIGHT = anderson.INITIAL_WEIGHT


def tops(case) -> tuple:
    return (TOP,) if case.startswith("sand") else tuple(PROBLEM.values())


def problems(case) -> dict:
    """`{name: problem}` an SQP answers, as the benchmark counts them."""
    return {"Opt": TOP} if case.startswith("sand") else {k: PROBLEM[k] for k in PARTS}


def driven(case, plan: Plan, s: Statement, traces: dict, log=None):
    """`plan`'s graph, every problem of `tops(case)` answered by SLSQP; a coordination by
    `anderson.py`'s Anderson mixing (the paper baseline), which carries no COE here."""
    also = ()
    if case.startswith("alc"):
        also = ((COORDINATION, DriverChoice(A.AugmentedLagrangian, (Steps,)),
                 anderson.coordinator(log, merit=None)),)
    return C.drive(plan, tops(case), s.env, traces, optimiser=SlsqpDriver, also=also).graph


def inputs(case, graph, s: Statement, initial_weight=INITIAL_WEIGHT):
    """A value at every boundary input: the bounds, the floor, the multipliers and weights
    (`v = 0`; `w = initial_weight` where the coordination starts them, zero where a
    combined case holds them), every start as `partition.values` takes it."""
    n = len(s.cons)
    v = np.zeros(n)
    w = np.zeros(n) if case in COMBINED else np.full(n, float(initial_weight))
    b_t = s.parts.designs[MAGNET][0]
    given = {**dict(s.model.given), **bound_values(s.configuration), StageLower()(b_t): BT_MIN,
             MULTIPLIER: v, WEIGHT: w}
    return C.values(graph, s.state, given, s.env, set(s.parts.design),
                    start={MULTIPLIER: v, WEIGHT: w})


def export(plans: dict, folder: Path) -> list:
    """Each case's graph, undriven and without implementations, as `<case>.json`: what the
    paper's figures draw (`graph_paper/figures/process_dsm`)."""
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for case, plan in plans.items():
        path = folder / f"{case}.json"
        path.write_text(json.dumps(write_json(plan.graph, implementations=False), indent=1) + "\n")
        written.append(path)
    return written


def recipe(plans: dict) -> dict:
    """`{case: [op, ...]}`: each case's ops from the file's problem, as printed."""
    return {case: [repr(op) for op in plan.ops] for case, plan in plans.items()}


def main():
    """Build every case, check that the round trip states `sand`'s problem, and drive
    each (executable)."""
    s = statement(C.load(C.CONFIGURATION))
    plans = cases(s)
    for case, plan in plans.items():
        print(f"{case:14s} {len(plan.ops):4d} ops, {len(plan.graph.nodes)} nodes")
    diff = same_problem(plans["sand"].graph, plans["sand_round"].graph)
    print("sand_round states sand's problem" if not diff
          else "sand_round differs:\n  " + "\n  ".join(diff))
    for case in CASES:
        driven(case, plans[case], s, {})
    print("every case driven")


if __name__ == "__main__":
    main()
