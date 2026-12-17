"""The paper's distributed architectures on Helias, as one chain of graph operations.

Every case starts from the problem statement (`problem.distributed_model`): the machine,
each constraint a requirement node of its own, each design variable's bounds one, and
the merit minimised at `min_merit`; nothing combined. Each case is the statement plus
ops, and each extends another, so what sets two cases apart is the ops between them:

    statement
    └── split            magnet | plasma, each done inside as SAND does it
        │                (not a case: the magnet has no objective yet)
        ├── sequential   + the magnet's own objective, 0.2 R0, and its floor, B_t >= 5
        └── alc          + the 27 links cut, their consistency relaxed into both
            │              problems and coordinated (ALC, alternating direction)
            ├── alc_rmajor   + the magnet's own objective: the sequential's ops   (alpha = 1)
            ├── sand         + every condition combined into one             (the file's problem)
            └── sand_rmajor  alc_rmajor + every condition combined into one  (COE + 0.2 R0)

The two parts are the sequential split's (`partition.parts`): the magnet owns `b_t`,
`rmajor`, `tdmptf`, `fcutfsu` and the coil constraints (c32, c34, c35, c65, c82, c83);
the plasma owns `te`, `dene`, `hfact`, `f_alpha`, every other constraint, and the merit.
The data flows one way, magnet to plasma.

**split.** SAND's own work inside each part (read off `cx.absolute.sand` on the file's
problem, `partition.base`): the plasma's three feedback loops cut and closed
(`^copy.x = x`), the coil intersection's solve undetermined. Then each part's problem is
the `Combine` of its requirements (bounds, constraints, closures or solve; the plasma's
`min_merit`), and is `Determine`d over its design and what it absorbed.

**sequential.** The magnet's objective (figure of merit 1, `0.2 rmajor`, a function node
and the condition minimising it) and its floor (`b_t >= 5 T`, a requirement reading
`^stage_lower.b_t`), each `Insert`ed and combined into the magnet's problem. No cut and
no nesting: the plasma reads the magnet's answer, so it runs after.

**alc.** Every link the plasma reads of the magnet `Cut` onto the plasma's own copy, which
the plasma's problem also determines. The penalty `phi(c) = v'c + |w o c|^2`, `c = (copy -
value) / |reference|`, inserted once per part (each part reads every link, so each `phi`
holds all 27) and minimised by its part: `Insert` of the function and of the condition
minimising it, `Combine` into the part's problem. The consistency `c` inserted as a
function. The magnet's penalty reads the plasma's copies as last swept (`Cut` onto
`^copy`): Gauss-Seidel, magnet first. The coordination `Insert`ed (`copy = value` for the
swept copies, the last COE, `c = 0`), `Determine`d over the swept copies, that COE, the
multipliers `v` and the weights `w`, and both parts `Nest`ed in it. Its driver moves the
copies, and updates `v` (`anderson.py`): the alternating direction, the inner fixed point
combined into the coordination. With no objective of its own, the magnet minimises its
penalty alone: at `c = 0` the two problems' optimality conditions are the file's, so this
is the file's problem distributed (alpha = 0).

**alc_rmajor.** The sequential's objective ops on `alc`: the magnet minimises `0.2 R0` and
its penalty, each part its own objective (alpha = 1). Not the file's problem: at `c = 0`
it is `min COE + 0.2 R0`.

**sand, sand_rmajor.** The coordination's problems unnested, the multipliers and weights
undetermined (held at their starts, `v = 0`, `w = 0.5`), and the coordination and both
parts combined into one problem at `Opt`. Every link stays cut, its copy an unknown of
`Opt` held by `c = 0`; `phi` stays in the objective, zero with its gradient on `c = 0`.
So `sand` is the file's problem and `sand_rmajor` the weighted sum, each solved
monolithically: the distributed cases collapse into SAND by `Combine` alone.

The functions `split`, `sequential`, ... each take a plan and return it extended: `cases`
builds them all, sharing the common steps.

A problem holding several objectives (COE and `phi`; `0.2 R0` and `phi`) is answered by
the port's SLSQP minimising their sum (`contracts.PortMinimisation`), with no node of the
graph folding them. The statement's bare top at `Opt` is deleted first: the parts are the
problems until a collapse combines them there. Determining more of a problem already
determined is `Undetermine` then `Determine` (`_also_determine`), `Determine` naming the
unknowns of a node that determines nothing yet. The two `Mint`s are hand-written (FR-5),
the function bodies plain jax (FR-10), as in `alc.py`.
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
from cottax.core import Cut, Delete, FunctionalNode, Mint, Nest, Plan, Unnest
from cottax.core.conditional import DriverChoice, Steps
from cottax.core.realisation import implemented
from cottax.relational import Determine, Undetermine

from functional_process.cottax.architectures.drivers import SlsqpDriver
from functional_process.cottax.models.constraints import NUMERICS, area_of
from functional_process.cottax.problem import bound_values, distributed_model
from functional_process.models import objectives as O

import alc as A
import anderson
import partition as C

MAGNET, PLASMA = C.MAGNET, C.PLASMA
PARTS = C.PARTS

CASES = ("sand", "sequential", "alc", "alc_rmajor", "sand_rmajor")
"""In table order."""

# ---------------------------------------------------------------- the names the chain adds

PROBLEM = {MAGNET: C.node("OptMagnet"), PLASMA: C.node("OptPlasma")}
TOP = C.node("Opt")
"""Where the collapse lands: the one problem."""
MIN_MERIT = C.node("min_merit")
"""The statement's `min COE`, combined into the plasma's problem."""

MAGNET_MERIT = NUMERICS.place("merit_magnet")
"""The magnet's own objective, figure of merit 1, beside the file's merit."""
RMAJOR = area_of("rmajor").place("rmajor")
MAGNET_MERIT_NODE = C.node("merit_magnet")
MIN_MAGNET_MERIT = C.node("min_merit_magnet")

BT_MIN = 5.0
"""The sequential magnet's floor on `b_t`, above the file's 4 T: without it the magnet
drives `b_t` to 4 T and leaves the plasma no feasible point."""
FLOOR = C.node("floor_magnet")


class StageLower(Mint):
    """A part's own lower bound on a variable, beside the file's."""


class PlasmaCopy(Mint):
    """The plasma's own copy of a quantity the magnet computes. WORKAROUND(FR-5)."""


COPY = PlasmaCopy()
OBJECTIVE = {k: A.ALC.place(f"objective_{k}") for k in PARTS}
"""What each part's penalty function computes: its `phi`."""
PENALTY = {k: C.node(f"objective_{k}") for k in PARTS}
MIN_PENALTY = {k: C.node(f"min_objective_{k}") for k in PARTS}
CONSISTENCY, COORDINATION = A.CONSISTENCY, A.COORDINATION
MULTIPLIER, WEIGHT, INCONSISTENCY, SEEN_MERIT = A.MULTIPLIER, A.WEIGHT, A.INCONSISTENCY, A.SEEN_MERIT


def node(*names):
    """A node at a nested name of the statement, `node("require", "c2")`."""
    n = cx.N
    for name in names:
        n = n[name]
    return cx.absolute.node(n)


def require(constraint):
    return node("require", f"c{C.cid(constraint)}")


def bounds(x):
    return node("bounds", x.segments[-1].name)


# ---------------------------------------------------------------- what every step reads


@dataclasses.dataclass(frozen=True)
class Statement:
    """The statement and what the steps read of it: the two parts, SAND's work inside
    them, the consistency's scales, and one MDA at the file's design."""

    configuration: object
    model: object
    parts: C.Disciplines
    sand: C.Base
    """SAND's recipe on the file's problem: its closures and solves."""
    cons: A.Consistency
    state: object
    env: object

    @property
    def owner(self) -> dict:
        """The part each closure (by its `at`) and each solve belongs to."""
        b, nodes = self.sand, self.parts.nodes
        return ({c.at: b.owner(nodes, c.at) for c in b.closures}
                | {s: b.owner(nodes, s) for s in b.solves})


def statement(configuration) -> Statement:
    d = C.parts(configuration)
    state, env = C.mda_env(configuration)
    cons = consistency(d, env)
    return Statement(configuration, distributed_model(configuration), d, C.base(configuration),
                     cons, state, env)


def consistency(d: C.Disciplines, env, floor=1e-6) -> A.Consistency:
    """The 27 consistency constraints, as `alc.consistency` makes them, the copies the
    plasma's."""
    return A.Consistency(tuple(COPY(k.place) for k in d.links), tuple(k.place for k in d.links),
                         np.asarray([max(abs(float(np.asarray(env[k.place]))), floor)
                                     for k in d.links]))


def function(body, reads, owns):
    """A function node's definition (not a graph operation). WORKAROUND(FR-10)."""
    return implemented(FunctionalNode(tuple(reads), tuple(owns)), body)


def _also_determine(p: Plan, label, more) -> Plan:
    """`label` determining `more` besides what it does: `Determine` names the unknowns of
    a node that determines nothing yet, so it is undetermined first."""
    owned = tuple(p.graph[label].owns_inside)
    return p + Undetermine(label) + Determine(label, (*owned, *more))


def _combine_into(p: Plan, label, *others) -> Plan:
    """`others` folded into `label`, nested first where `label` is: a fold is nested
    where all its parts are (the magnet's own objective lands in a part already nested
    in the coordination)."""
    outer = p.graph.within.get(label)
    if outer is not None:
        for o in others:
            p = p + Nest(o, outer)
    return p + Combine(label, (label, *others), cx.RelationalCondition)


# ---------------------------------------------------------------- the steps


def split(p: Plan, s: Statement) -> Plan:
    """Magnet | plasma, each part's interior as SAND does it. The statement's bare top
    goes first: the parts own the design until a collapse lands at `TOP`."""
    b, d, owner = s.sand, s.parts, s.owner
    p = p + Delete((TOP,))
    for c in b.closures:
        for cut in c.cuts:
            p = p + cut
    for solve in b.solves:
        p = p + Undetermine(solve)
    for c in b.closures:
        p = p + C.insert(c.at, C.requirement_of(c))
    for k in PARTS:
        conditions = (*(bounds(x) for x in d.designs[k]), *(require(c) for c in d.constraints[k]),
                      *((MIN_MERIT,) if k == PLASMA else ()),
                      *(at for at, o in owner.items() if o == k))
        p = p + Combine(PROBLEM[k], conditions, cx.RelationalCondition)
    for k in PARTS:
        absorbed = (*(u for x in b.solves if owner[x] == k for u in b.graph[x].owns_inside),
                    *(m for c in b.closures if owner[c.at] == k for m in c.copies))
        p = p + Determine(PROBLEM[k], (*d.designs[k], *absorbed))
    return p


def own_objective(p: Plan, s: Statement) -> Plan:
    """The magnet minimises figure of merit 1, `0.2 rmajor`, as well as anything it
    minimises already."""
    p = p + C.insert(MAGNET_MERIT_NODE, function(O.objective_metric_1, (RMAJOR,), (MAGNET_MERIT,)))
    p = p + C.insert(MIN_MAGNET_MERIT, C.condition(MAGNET_MERIT))
    return _combine_into(p, PROBLEM[MAGNET], MIN_MAGNET_MERIT)


def floor(p: Plan, s: Statement) -> Plan:
    """The magnet holds `b_t >= BT_MIN` beside the file's bound."""
    b_t = s.parts.designs[MAGNET][0]
    lower = StageLower()(b_t)
    p = p + C.insert(FLOOR, C.condition(relations=(cx.Relation(lower, b_t, cx.Le),),
                                        parameters=(lower,)))
    return _combine_into(p, PROBLEM[MAGNET], FLOOR)


def sequential(p: Plan, s: Statement) -> Plan:
    p = floor(own_objective(p, s), s)
    C.refuse_shared_cycles(p.graph, tuple(PROBLEM.values()))
    return p


def penalty_body(index, reference):
    """`phi` over the consistency constraints at `index`: `body(v, w, copy_0, value_0,
    ...)`. Not divided by its curvature, as `alc.penalty_body` is: the objectives it is
    summed with are separate conditions here."""
    idx = np.asarray(index)
    scale = 1.0 / np.asarray(reference)[idx]

    def body(v, w, *flat):
        c = A._mismatch(flat, scale)
        return jnp.sum(v[idx] * c) + jnp.sum((w[idx] * c) ** 2)

    return body


def alc(p: Plan, s: Statement) -> Plan:
    """The links cut, relaxed into both parts, and coordinated."""
    d, cons = s.parts, s.cons
    for k in d.links:
        p = p + Cut(k.place, k.readers, COPY)
    p = _also_determine(p, PROBLEM[PLASMA], cons.copies)
    for k in PARTS:
        index = cons.touching(k, d.links)
        p = p + C.insert(PENALTY[k], function(penalty_body(index, cons.reference),
                                              (MULTIPLIER, WEIGHT, *cons.pairs(index)),
                                              (OBJECTIVE[k],)))
        p = p + C.insert(MIN_PENALTY[k], C.condition(OBJECTIVE[k]))
        p = _combine_into(p, PROBLEM[k], MIN_PENALTY[k])
    p = p + C.insert(CONSISTENCY, function(A.consistency_body(cons.reference),
                                           cons.pairs(range(len(cons))), (INCONSISTENCY,)))
    swept = []
    for j in cons.touching(MAGNET, d.links):
        p = p + Cut(cons.copies[j], (PENALTY[MAGNET],), cx.Copy())
        swept.append(cons.copies[j])
    moved = (*(cx.Relation(cx.Copy()(x), x, cx.Eq) for x in swept),
             cx.Relation(SEEN_MERIT, C.MERIT, cx.Eq))
    p = p + C.insert(COORDINATION, C.condition(relations=(*moved, cx.Relation(INCONSISTENCY, None, cx.Eq))))
    p = p + Determine(COORDINATION, (*(r.lhs for r in moved), MULTIPLIER, WEIGHT))
    for k in PARTS:
        p = p + Nest(PROBLEM[k], COORDINATION)
    return p


def collapse(p: Plan, s: Statement) -> Plan:
    """Every condition of a coordinated case combined into one problem."""
    for k in PARTS:
        p = p + Unnest(PROBLEM[k])
    owned = tuple(p.graph[COORDINATION].owns_inside)
    p = p + Undetermine(COORDINATION)
    p = p + Determine(COORDINATION, tuple(u for u in owned if u not in (MULTIPLIER, WEIGHT)))
    return p + Combine(TOP, (PROBLEM[MAGNET], PROBLEM[PLASMA], COORDINATION), cx.RelationalCondition)


def cases(s: Statement, which=CASES) -> dict:
    """`{case: plan}` for `which`, each from the statement by the chain above (undriven)."""
    out = {}
    base = split(Plan(s.model.graph), s)
    if "sequential" in which:
        out["sequential"] = sequential(base, s)
    if {"alc", "sand", "alc_rmajor", "sand_rmajor"} & set(which):
        coordinated = alc(base, s)
        rmajor = own_objective(coordinated, s)
        for case, plan in (("alc", coordinated), ("alc_rmajor", rmajor),
                           ("sand", collapse(coordinated, s)), ("sand_rmajor", collapse(rmajor, s))):
            if case in which:
                out[case] = plan
    return {case: out[case] for case in which}


# ---------------------------------------------------------------- driven and valued


INITIAL_WEIGHT = anderson.INITIAL_WEIGHT


def tops(case) -> tuple:
    return (TOP,) if case.startswith("sand") else tuple(PROBLEM.values())


def problems(case) -> dict:
    """`{name: problem}` an SQP answers, as the benchmark counts them."""
    return {"Opt": TOP} if case.startswith("sand") else {k: PROBLEM[k] for k in PARTS}


def driven(case, plan: Plan, s: Statement, traces: dict, log=None):
    """`plan`'s graph, every problem of `tops(case)` answered by SLSQP; a coordination by
    `anderson.py`'s Anderson mixing (the paper baseline)."""
    also = ()
    if case.startswith("alc"):
        also = ((COORDINATION, DriverChoice(A.AugmentedLagrangian, (Steps,)),
                 anderson.coordinator(log)),)
    return C.drive(plan, tops(case), s.env, traces, optimiser=SlsqpDriver, also=also).graph


def inputs(case, graph, s: Statement, initial_weight=INITIAL_WEIGHT):
    """A value at every boundary input: the bounds, the floor, the multipliers and weights
    where they are inputs (`v = 0`, `w = initial_weight`, as where they start), every start
    as `partition.values` takes it; COE carried by the coordination from infinity (no COE
    yet), or, an unknown of `Opt`, from the MDA's."""
    n = len(s.cons)
    v, w = np.zeros(n), np.full(n, float(initial_weight))
    b_t = s.parts.designs[MAGNET][0]
    given = {**dict(s.model.given), **bound_values(s.configuration), StageLower()(b_t): BT_MIN,
             MULTIPLIER: v, WEIGHT: w}
    seen = float(np.asarray(s.env[C.MERIT])) if case.startswith("sand") else np.inf
    start = {MULTIPLIER: v, WEIGHT: w, SEEN_MERIT: seen}
    return C.values(graph, s.state, given, s.env, set(s.parts.design), start=start)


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
    """`{case: [op, ...]}`: each case's ops on the statement, as printed."""
    return {case: [repr(op) for op in plan.ops] for case, plan in plans.items()}
