"""The paper's distributed architectures on Helias: one chain of graph operations that
leaves SAND, passes a sequential and two ALC architectures, and comes back to SAND.

    sand                   the file's problem under SAND: `tab:architectures`' graph
    └── sequential         Extract(Opt -> OptMagnet), then the magnet stage's own conditions,
        │                  min 0.2 R0 and B_t >= 5 T, combined into the magnet
        └── alc_stages     cottax's ALC preset over the sequential's stages, as they are, on
            │              an empty top: the links cut, relaxed into both stages, coordinated
            ├── sand_stages     (check) every condition combined into one problem
            └── alc        Extract(the stage conditions off the magnet), Delete them: the
                │          file's problem, distributed
                └── sand_combined   every condition combined into one problem: SAND,
                    │               with the links cut as well
                    └── sand_round  (check) the pieces of the coordination split off and
                                    deleted, the cuts undone: `sand`'s problem again
                                    (`same_problem`)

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

**sequential -> alc_stages.** The stages stay as they are; only the coordination changes,
built by cottax's ALC preset (`cx.absolute.alc`). `Undetermine(Opt)` and `Insert` of an
empty top over the plasma's unknowns (`ALC_TOP`: a problem stating nothing) make the
sequential split the preset's input: a top and its parts, the magnet (its models, the stage
functions with them, its unknowns, `OptMagnet`) and the plasma (its models, its unknowns,
`Opt`). The preset takes the top: it cuts every link between the parts onto the plasma's
local copy (`^local[Opt]`, the 27 of `partition.parts`; the configuration's constants,
read before either part, it leaves unlinked), relaxes their consistency
into each part as `phi(c) = v'c + |w o c|^2` (`phi_body`, `c` over its reference) minimised
beside the part's objectives, states `c = 0` at `C` (`^local[Opt]['Opt']`) over the weights
`w` and the multipliers `v`, and nests the parts in an inner loop `FP` (Gauss-Seidel,
magnet first, over the copies it sweeps) nested in `C`: Tosserams, Etman & Rooda (2008)'s
ALC, its inner loop solved before each multiplier update. At `c = 0` this is `min COE +
0.2 R0` with the floor, not the file's problem.

**Driving ALC** (`driven`) is that paper's coordination, with the departures listed below.
Before the drivers are assigned come two edits that serve them alone and are left out of
the case's recipe (`coordinated`): the relaxed objective `F` (the stages' own objectives
and the plasma's `phi`) as a function, with `FP` owning a lagged copy `^inner.F = F`
which the inner loop's stop reads; and the warm starts:
`FP` owns each stage unknown's start, `^start.y = y`, and `C` each `FP` unknown's,
`^start.u = u`, so each solve starts where the last one ended. `C` by the port's
`MethodOfMultipliers`: multipliers by Eq. 24, weights by Eq. 25 (`BETA`, `GAMMA`), stopping
on Eqs. 26-27 at `TOLERANCE` (`max |c|` and `max |c - c_prev|`, `c` over the pairs'
references). `FP` by the port's `InnerLoop`, stopping on Eq. 28 (`F`'s relative change
below `TOLERANCE / 100`) within `MAX_SWEEPS` sweeps. Departures from the paper's base case,
needed for convergence on this problem: every weight starts at `INITIAL_WEIGHT`, not at
Eq. 29's value; the inner loop is accelerated by Anderson mixing (`InnerLoop.anderson`);
the stages' SLSQP stops at `STAGE_FTOL`, below its default.

**alc_stages -> alc.** The magnet `Unnest`ed and undetermined; `Extract(OptMagnet ->
stage_magnet)` over `0.2 rmajor` and the floor's `g`, taking `min 0.2 R0` and `g <= 0`;
`Delete` of `stage_magnet` and of the two functions; the magnet determined and nested
again. The floor goes with the objective: it stood in for the plasma's constraints,
which ALC now carries to the magnet through the penalty. With no objective of its own the
magnet minimises its penalty alone, and at `c = 0` the two problems' optimality
conditions are the file's.

**alc -> sand_combined.** Both stages `Unnest`ed from `FP` and `FP` from `C`, `w` and `v`
undetermined, and `C`, `FP` and the magnet `Combine`d into `Opt`. Undetermined, `w` and `v` are inputs, held at zero
(`HELD`): each `phi` is then zero everywhere, so `Opt` minimises COE alone, subject to every
condition of `sand` and to the links' consistency. That is SAND by the paper's definition
(every consistency and residual condition in the one optimiser) with a different cut: the
links, and the copies the sweep read, cut as well. `sand_stages` is the same step on
`alc_stages`: the check of its answer.

**sand_combined -> sand_round.** `Undetermine(Opt)` and `Split(Opt)`, a node per relation
and objective; `Combine` of `sand`'s pieces back into `Opt`; `Delete` of both `phi`, their
objectives and the swept copies' cuts (`^copy^local[Opt].x = ^local[Opt].x`, read by the
magnet's `phi` alone); `Combine` of the links' cuts (`^local[Opt].x = x`) into `LINKS` and
`UncutStated(LINKS)`, so the plasma reads the magnet's work again; `Opt` determined over
`sand`'s unknowns. What remains is
`sand`'s problem: the same nodes, `Opt` the same relations, objective and unknowns, in
another order (`same_problem`).

The `Mint` is hand-written (FR-5), the function bodies plain jax (FR-10). A problem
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
from cottax.consumers.architectures import Atom, Combine, Split
from cottax.consumers.architectures.interface_types import At
from cottax.consumers.surface.interface_types import Start as StartMint
from cottax.core import (ConditionalNode, Delete, FunctionalNode, Insert, Mint, Nest, Plan, Unnest,
                         mint_of, unminted)
from cottax.core.conditional import DriverChoice, Steps
from cottax.core.realisation import implemented
from cottax.relational import Determine, Undetermine

from functional_process.cottax import study
from functional_process.cottax.architectures.drivers import SlsqpDriver
from functional_process.cottax.architectures.multipliers import (InnerLoop, MethodOfMultipliers,
                                                                  PlainSweeps)
from functional_process.cottax.models.constraints import NUMERICS, area_of
from functional_process.cottax.problem import bound_values
from functional_process.cottax.truth import ground_truth
from functional_process.models import objectives as O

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


ALC_TOP = C.node("Top")
"""The empty top the ALC preset coordinates under: a problem over the plasma's unknowns
stating nothing. The preset takes it."""
INNER_LOOP = C.node("FP")
"""The preset's inner loop, named as the paper names it. The preset's closing would bind it
at `^closure.<the cycle's first member>`, here `^closure.costs.convert_fpy_to_calendar`,
which says nothing of what the node is (`AtInnerLoop`)."""
CONSISTENCY = cx.Local(TOP)(TOP)
"""`C`, where the preset binds it: every link's consistency held at zero over `w` and `v`."""
WEIGHTS = cx.absolute.place(cx.V.alc.w)
MULTIPLIERS = cx.absolute.place(cx.V.alc.v)
HELD = (WEIGHTS, MULTIPLIERS)
"""What a combined coordination no longer determines: inputs, valued at zero (`inputs`),
so that every `phi` is zero everywhere."""
LINKS = C.node("link_cuts")
"""Where `uncombine` gathers the links' cuts, to undo them."""
SCALE_FLOOR = 1e-6
"""The smallest reference a consistency is scaled by."""


class Inner(Mint):
    """The inner loop's lagged copy of the relaxed objective (`coordinated`)."""


RELAXED = NUMERICS.place("alc_relaxed_objective")
"""`F`, which the inner loop stops on: the stages' own objectives and the plasma's `phi`."""
LAGGED = Inner()(RELAXED)
RELAXED_NODE = C.node("alc_relaxed_objective")
INNER_F = C.node("inner_relaxed_objective")
"""`^inner.F = F`, combined into `FP`."""
WARM_FP = C.node("warm_fp")
"""`^start.y = y` per stage unknown, combined into `FP`."""
WARM_C = C.node("warm_c")
"""`^start.u = u` per `FP` unknown, combined into `C`."""


# ---------------------------------------------------------------- what every step reads


@dataclasses.dataclass(frozen=True)
class Statement:
    """The file's problem (`problem_model`, as SAND starts from it) and what the steps
    read of it: the two stages, SAND's work inside them, and one MDA at the file's design
    (which scales the consistency)."""

    configuration: object
    model: object
    parts: C.Disciplines
    sand: C.Base
    """SAND's recipe on the file's problem: its relations by bound and constraint, its
    closures and solves."""
    state: object
    env: object

    @property
    def owner(self) -> dict:
        """The stage each closure (by its `at`) and each solve belongs to."""
        b, nodes = self.sand, self.parts.nodes
        return ({c.at: b.owner(nodes, c.at) for c in b.closures}
                | {s: b.owner(nodes, s) for s in b.solves})


def statement(configuration) -> Statement:
    d = C.parts(configuration)
    state, env = C.mda_env(configuration)
    b = C.base(configuration)
    return Statement(configuration, b.model, d, b, state, env)


def function(body, reads, owns):
    """A function node's definition (not a graph operation). WORKAROUND(FR-10)."""
    return implemented(FunctionalNode(tuple(reads), tuple(owns)), body)


def stated_cut(relation):
    """`(place, mint)` where `relation` states a cut, `copy = place` either way round with the
    copy minted from the place; `None` otherwise. WORKAROUND: cottax's `stated_cut`, which
    no door offers."""
    if relation.op is not cx.Eq or None in (relation.lhs, relation.rhs):
        return None
    for copy, place in ((relation.lhs, relation.rhs), (relation.rhs, relation.lhs)):
        if (m := mint_of(copy)) is not None and unminted(copy) == place:
            return place, m
    return None


def phis(graph) -> tuple:
    """Each part's `phi`, as the preset inserts it: the functions that read the weights."""
    return tuple(n for n in graph.nodes
                 if isinstance(graph[n], FunctionalNode) and WEIGHTS in graph[n].reads)


def pairs(graph, at=CONSISTENCY) -> tuple:
    """The links' consistency pairs, `(copy, value)`, in the order `at` holds them: each
    relation `^local[Opt].x = x` it states."""
    def link(r):
        cut = stated_cut(r)
        return cut is not None and isinstance(cut[1], cx.Local)
    return tuple((r.lhs, r.rhs) for r in graph[at].condition.relations if link(r))


def reference(graph, s: Statement, at=CONSISTENCY) -> np.ndarray:
    """Each pair's scale: what it copies, at the file's design (at least `SCALE_FLOOR`)."""
    return np.asarray([max(abs(float(np.asarray(s.env[value]))), SCALE_FLOOR)
                       for _, value in pairs(graph, at)])


def phi_body(reference):
    """`phi = v'c + |w o c|^2` (Tosserams et al. 2008, Eq. 18), `c = (copy - value) /
    reference` over every pair in `C`'s order: `body(w, v, copy_0, value_0, ...)`, as
    `Penalising` hands it its parameters and pairs. WORKAROUND(FR-10)."""
    scale = 1.0 / np.asarray(reference)

    def body(w, v, *flat):
        copy = jnp.stack([jnp.asarray(x, dtype=float) for x in flat[0::2]])
        value = jnp.stack([jnp.asarray(x, dtype=float) for x in flat[1::2]])
        c = (copy - value) * scale
        return v @ c + jnp.sum((w * c) ** 2)

    return body


def refuse_unordered(graph) -> None:
    """Each part's `phi` reads every pair, in `C`'s order and orientation (the magnet's the
    plasma's copies as swept), so the one body prices both: raise otherwise."""
    held = pairs(graph)
    values = {p for pair in held for p in pair}

    def of_c(place):
        while place not in values:
            place = unminted(place)
        return place

    for node in phis(graph):
        reads = tuple(map(of_c, graph[node].reads[2:]))
        if tuple(zip(reads[0::2], reads[1::2])) != held:
            raise ValueError(f"{node} does not read C's pairs in C's order: one body "
                             f"cannot price it")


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


def empty_top(owned) -> ConditionalNode:
    """A problem over `owned` stating nothing: the top the ALC preset takes."""
    return ConditionalNode(cx.RelationalCondition(relations=(), objectives=(), owns_inside=owned,
                                                  reads_outside=()))


def alc_parts(p: Plan, s: Statement, owned) -> tuple:
    """The preset's parts: the magnet (its models, the stage functions if present, its
    unknowns, `OptMagnet`) and the plasma (its models, `owned`, `Opt`)."""
    g = p.graph

    def models(k):
        mine = set(s.parts.nodes[k])
        return tuple(n for n in g.nodes if n in mine and isinstance(g[n], FunctionalNode))

    stage = tuple(n for n in (MAGNET_MERIT_NODE, FLOOR_NODE) if n in g.nodes)
    magnet = PROBLEM[MAGNET]
    return (cx.absolute.part(magnet, (*models(MAGNET), *stage), tuple(g[magnet].owns_inside),
                             (magnet,)),
            cx.absolute.part(TOP, models(PLASMA), owned, (TOP,)))


class AtInnerLoop(At):
    """Where the ALC preset's closing binds the one closure it makes, the inner loop over
    the parts: at `INNER_LOOP`."""

    def __call__(self, cycle, group):
        return INNER_LOOP

    def __repr__(self) -> str:
        return f"at({INNER_LOOP})"


def alc(parts, body):
    """cottax's ALC preset, its inner loop bound at `INNER_LOOP` (`AtInnerLoop`): the
    preset's own closing, but where it binds."""
    preset = cx.absolute.alc(parts, ALC_TOP, relaxing=cx.Penalising(body, HELD))
    return dataclasses.replace(preset, closing=dataclasses.replace(preset.closing, at=AtInnerLoop()))


def inner(graph):
    """The preset's inner loop `FP`: where the magnet is nested, itself nested in `C`."""
    fp = graph.within[PROBLEM[MAGNET]]
    assert graph.within[fp] == CONSISTENCY, graph.within[fp]
    return fp


def coordinate(p: Plan, s: Statement) -> Plan:
    """The empty top, then cottax's ALC preset over the stages. Each `phi`'s body scales `c`
    by the pairs' references, read off a first build of the preset (its pairs' order is the
    preset's), which is not kept."""
    owned = tuple(p.graph[TOP].owns_inside)
    p = p + Undetermine(TOP) + Insert({ALC_TOP: empty_top(owned)})
    parts = alc_parts(p, s, owned)
    scale = reference((p + alc(parts, phi_body(np.ones(1)))).graph, s)
    p = p + alc(parts, phi_body(scale))
    refuse_unordered(p.graph)
    inner(p.graph)
    return p


def unstage(p: Plan, s: Statement) -> Plan:
    """The magnet unnested and undetermined; `Extract(OptMagnet -> stage_magnet)` over `0.2
    rmajor` and the floor's `g`; the stage conditions deleted with their functions; the
    magnet determined and nested in `FP` again."""
    magnet = PROBLEM[MAGNET]
    owned, fp = tuple(p.graph[magnet].owns_inside), inner(p.graph)
    p = p + Unnest(magnet) + Undetermine(magnet)
    p = p + cx.Extract(magnet, STAGE, (MAGNET_MERIT, FLOOR_PLACE))
    p = p + Delete((STAGE, MAGNET_MERIT_NODE, FLOOR_NODE))
    return p + Determine(magnet, owned) + Nest(magnet, fp)


def combine(p: Plan, s: Statement) -> Plan:
    """Every condition of a coordinated case combined into one problem at `Opt`: the
    stages unnested from `FP` and `FP` from `C`, `w` and `v` undetermined (`HELD`), then
    `Combine`."""
    fp = inner(p.graph)
    for k in PARTS:
        p = p + Unnest(PROBLEM[k])
    p = p + Unnest(fp)
    owned = tuple(p.graph[CONSISTENCY].owns_inside)
    p = p + Undetermine(CONSISTENCY)
    if kept := tuple(u for u in owned if u not in HELD):
        p = p + Determine(CONSISTENCY, kept)
    return p + Combine(TOP, (TOP, PROBLEM[MAGNET], fp, CONSISTENCY), KIND)


def uncombine(p: Plan, s: Statement) -> Plan:
    """`Undetermine(Opt)` and `Split(Opt)`; `sand`'s pieces combined back into `Opt`; both
    `phi` deleted with their objectives and the swept copies' cuts; the links' cuts combined
    into `LINKS` and uncut; `Opt` determined over `sand`'s unknowns."""
    g = p.graph
    owned = tuple(g[TOP].owns_inside)
    links = pairs(g, TOP)
    copies = {copy for copy, _ in links}
    p = p + Undetermine(TOP) + Split(TOP)
    g = p.graph
    pieces = {"sand": [], "swept": [], "links": [], "phi": []}
    phi_nodes = phis(g)
    phi = {o for n in phi_nodes for o in g[n].owns}
    i = 0
    while (atom := Atom(i)(TOP)) in g.nodes:
        cond = g[atom].condition
        cut = stated_cut(cond.relations[0]) if cond.relations else None
        kind = ("phi" if any(o.place in phi for o in cond.objectives)
                else "links" if cut is not None and isinstance(cut[1], cx.Local)
                else "swept" if cut is not None and cut[0] in copies
                else "sand")
        pieces[kind].append(atom)
        i += 1
    swept = {m(place) for place, m in map(stated_cut, (g[a].condition.relations[0]
                                                        for a in pieces["swept"]))}
    p = p + Combine(TOP, tuple(pieces["sand"]), KIND)
    p = p + Delete((*pieces["phi"], *phi_nodes, *pieces["swept"]))
    p = p + Combine(LINKS, tuple(pieces["links"]), KIND) + cx.UncutStated(LINKS)
    return p + Determine(TOP, tuple(u for u in owned if u not in copies and u not in swept))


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


INITIAL_WEIGHT = 0.486796
"""Every ALC weight's start: Eq. 29 (`alpha = 0.1`) on `alc_stages`, from one solve at
`w = 0.25` (at 0.01 and 0.1 the first magnet solve fails). On `alc` Eq. 29 gives 0.200, where
the first magnet solve fails, so both cases start here. Sensitive: rounded to 0.487,
`alc_stages` stops near the sequential's answer (`F` +1.2e-4 against +3.3e-6)."""
BETA, GAMMA = 2.2, 0.4
"""Eq. 25: a weight grows by `BETA` where its consistency fell by less than `GAMMA`."""


def tops(case) -> tuple:
    return (TOP,) if case.startswith("sand") else tuple(PROBLEM.values())


def problems(case) -> dict:
    """`{name: problem}` an SQP answers, as the benchmark counts them."""
    return {"Opt": TOP} if case.startswith("sand") else {k: PROBLEM[k] for k in PARTS}


TOLERANCE = 1e-6
"""Eqs. 26-27's `epsilon`: `C` stops once `max |c|` and `max |c - c_prev|` are below it;
Eq. 28's is a hundredth of it."""
MAX_OUTER = 400
"""`C`'s budget of outer iterations (multiplier updates)."""
MAX_SWEEPS = 300
"""`FP`'s budget of sweeps per inner loop: at it, the last sweep is the answer."""
STAGE_FTOL = 1e-10
"""The ALC stages' SLSQP `ftol` (its default 1e-8 elsewhere): at 1e-8 a stage's answer is
known no better than Eq. 28's `epsilon` (`TOLERANCE / 100`, relative), so the inner loop's
stop would read SLSQP's noise."""


def terms(graph) -> tuple:
    """`F`'s places: every stage objective that is not a `phi`, then the plasma's `phi`. The
    plasma is solved last in a sweep, so its `phi` is at the sweep's point; the magnet's
    reads the plasma's copies from the sweep before, and is left out."""
    phi_places = {graph[n].owns[0] for n in phis(graph)}
    own, last_phi = [], None
    for k in PARTS:
        for o in graph[PROBLEM[k]].condition.objectives:
            if o.place in phi_places:
                if k == PLASMA:
                    last_phi = o.place
            elif o.place not in own:
                own.append(o.place)
    assert last_phi is not None, "no phi in the plasma's objectives"
    return (*own, last_phi)


def _sum(*values):
    return sum(jnp.asarray(v, dtype=float) for v in values)


def coordinated(p: Plan) -> Plan:
    """An ALC case as `driven` drives it, in one pass with the stages and `FP` unnested: `F`
    as a function, and its lagged copy `^inner.F = F`, which `FP` owns, so each sweep hands
    the inner loop's driver `F` and Eq. 28's stop reads it; and the warm starts: `FP` owns each
    stage unknown's start and holds `^start.y = y`, so each sweep hands each stage its last
    answer as its next start, and `C` owns each `FP` unknown's start and holds `^start.u = u`,
    so each outer iteration hands `FP` its last answer. The start places are those `Drive`
    names (`^start.<u>`)."""
    g = p.graph
    fp = inner(g)
    stages = tuple(n for n, o in g.within.items() if o == fp)
    ys = tuple(u for n in stages for u in g[n].owns_inside)
    S = StartMint()
    fp_new = (*g[fp].owns_inside, LAGGED, *(S(y) for y in ys))
    c_new = (*g[CONSISTENCY].owns_inside, *(S(u) for u in fp_new))
    reads = terms(g)
    for n in stages:
        p = p + Unnest(n)
    p = p + Unnest(fp) + Undetermine(fp) + Undetermine(CONSISTENCY)
    p = p + Insert({
        RELAXED_NODE: function(_sum, reads, (RELAXED,)),
        INNER_F: C.condition(relations=(cx.Relation(LAGGED, RELAXED, cx.Eq),)),
        WARM_FP: C.condition(relations=tuple(cx.Relation(S(y), y, cx.Eq) for y in ys)),
        WARM_C: C.condition(relations=tuple(cx.Relation(S(u), u, cx.Eq) for u in fp_new)),
    })
    p = p + Combine(fp, (fp, INNER_F, WARM_FP), KIND) + Determine(fp, fp_new)
    p = p + Combine(CONSISTENCY, (CONSISTENCY, WARM_C), KIND) + Determine(CONSISTENCY, c_new)
    p = p + Nest(fp, CONSISTENCY)
    for n in stages:
        p = p + Nest(n, fp)
    refuse_unordered(p.graph)
    return p


def driven(case, plan: Plan, s: Statement, traces: dict, log=None):
    """`plan`'s graph, every problem of `tops(case)` answered by SLSQP. An ALC case is
    `coordinated` first; `C` by the port's method of multipliers (Eqs. 24-27), `c` over the
    pairs' references, as `phi` scales it; `FP` by the port's inner loop (Eq. 28, Anderson
    mixing); the stages' SLSQP at `STAGE_FTOL`. `log(outer iteration, max |c|, starts'
    step, True)` after each outer iteration (each updates `v`)."""
    also, options = (), None
    if case.startswith("alc"):
        plan = coordinated(plan)
        method = MethodOfMultipliers(
            scheme=PlainSweeps(beta=BETA, gamma=GAMMA),
            scale=tuple(map(float, reference(plan.graph, s))), tol=TOLERANCE,
            max_steps=MAX_OUTER, stop="consistency",
            callback=None if log is None else (lambda k, c, step: log(k, c, step, True)))
        loop = InnerLoop(objective=LAGGED, eps=TOLERANCE / 100, max_steps=MAX_SWEEPS)
        also = ((CONSISTENCY, DriverChoice(cx.RootFinding, (Steps,)), method),
                (inner(plan.graph), DriverChoice(cx.FixedPointIteration, (Steps,)), loop))
        options = {"tolerance": STAGE_FTOL}
    return C.drive(plan, tops(case), s.env, traces, optimiser=SlsqpDriver, also=also,
                   options=options).graph


def inputs(case, graph, s: Statement, initial_weight=INITIAL_WEIGHT):
    """A value at every boundary input: the bounds, the floor, the multipliers and weights
    (`v = 0`; `w = initial_weight` where `C` starts them, zero where a combined case holds
    them), every start as `partition.values` takes it, and each start that begins a chain
    of warm starts (`coordinated`) as the start of the unknown it chains to."""
    at = CONSISTENCY if CONSISTENCY in graph.nodes else TOP
    n = len(pairs(graph, at))
    v = np.zeros(n)
    w = np.zeros(n) if case in COMBINED else np.full(n, float(initial_weight))
    b_t = s.parts.designs[MAGNET][0]
    given = {**dict(s.model.given), **bound_values(s.configuration), StageLower()(b_t): BT_MIN,
             MULTIPLIERS: v, WEIGHTS: w}
    out = C.values(graph, s.state, given, s.env, set(s.parts.design),
                   start={MULTIPLIERS: v, WEIGHTS: w})
    return out if not case.startswith("alc") else warm_values(graph, s, out)


def _unstarted(place):
    """`place` with every `^start` mint stripped."""
    while isinstance(mint_of(place), StartMint):
        place = unminted(place)
    return place


def warm_values(graph, s: Statement, values):
    """`values`, each boundary start of a warm-start chain valued as the start of the stage
    or `FP` unknown it chains to, so the first sweep starts where the cold graph's would."""
    out, started, design = dict(values), study.starts(graph), set(s.parts.design)
    for b in graph.boundary_inputs:
        u = started.get(b)
        if u is None or not isinstance(mint_of(u), StartMint):
            continue
        y = _unstarted(u)
        if y in HELD:
            continue
        place = study._place(y)
        value = (ground_truth(s.state, y) if y in design
                 else s.env[place] if place in s.env else s.env.get(y, 0.0))
        out[b] = study._typed(value)
    return type(values)(out)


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
