"""ALC on Helias from cottax's preset (`cx.absolute.alc`), on cottax `da-tower`.

The same coordination as the graph paper's Sellar example: Tosserams, Etman & Rooda's
distributed ALC (2008), no master, each part a problem of its own, solved in turn (block
coordinate descent, Gauss-Seidel) inside an inner fixed point. The consistency problem
`C` holds every consistency exactly over the weights `w` and the multipliers `v`, with
the inner loop nested in it. Its driver, `MethodOfMultipliers`, is the method of
multipliers: `v + 2 w^2 c` (Eq. 24) and the weight update (Eq. 25).

**The problem** is `problem.distributed_model`: the file's machine, each constraint a
requirement of its own (`require.c<id>`), each design variable's bounds one
(`bounds.<x>`), COE minimised at `min_merit`, and a bare top. `problem_model`, which the
monolithic architectures start from, is not touched.

**The partition** is `partition.disciplines`'s, by design context: build, operation and
economics, read again off this graph (`disciplines` here). Each part lists its models,
its design variables and its conditions: build the coil limits, its bounds and the coil
intersection; operation the physics limits and its bounds; economics c16 and COE. The
models no part needs (before the design, or reporting after it) run outside the parts.
A part whose own models couple is placed inside its problem by SAND (`Part.inside`).

**Where it departs** from `alc.py`, and so from the 2026-12-08 benchmark:

- the preset copies every place a part reads that another part computes, the
  `CONSTANT_LINKS` among them (`m_fuel_amu`; the configuration's constants have a node
  of their own, which no part holds, so they no longer cross). Each part's `phi` prices
  the pairs touching it (Eq. 20);
- `--scheme nested` runs the preset as built: the inner loop a fixed point of its own,
  then one update. A nested solve starts from its declared start in every evaluation
  (cottax FR-1), so each update restarts the inner loop from the file's design: at
  `v = 0` it had not settled after 200 sweeps. `--scheme alternating` (the default)
  combines the inner loop into `C`, Tosserams' alternating direction (Section 5.5), as
  `alc.py` does: each step of `C`'s driver is one sweep, the copies moved to what they
  copy, then the multipliers updated. There Eq. 25 would raise the weights after every
  sweep, so beta is 1 (the paper baseline's choice, with w0 = 0.5);
- the drivers are cottax's shipped ones -- SLSQP (`ScipyMinimize`) for each part, Picard
  for the inner fixed point, Newton for a root find -- and `MethodOfMultipliers` for `C`.

    python paper_tests/distributed_architectures/alc_preset.py [--check]
        [--scheme alternating|nested] [--beta B] [--initial-weight W] [--every N]

Run from `PROCESS/` with `JAX_PLATFORMS=cpu PYTHONPATH=.` and the graph paper's env.
`--check` builds the graph and stops before running it.
"""

from __future__ import annotations

import argparse
import dataclasses
import time

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import cottax.assemblies.jax as cx  # noqa: E402
from cottax.core.conditional import Steps  # noqa: E402
from cottax.core import (  # noqa: E402
    AbstractConditionalNode, Dependencies, FunctionalNode, owns_inside, unminted,
)
from cottax.core.frozen import choice  # noqa: E402
from cottax.core.realisation import Unimplement  # noqa: E402
from cottax.consumers.execution.interface import DriverImplementation  # noqa: E402
from cottax.relational import programme  # noqa: E402
from cottax.relational.mints import Discrepancy  # noqa: E402

from functional_process.configurations import load  # noqa: E402
from functional_process.cottax.input.native import state_of  # noqa: E402
from functional_process.cottax.truth import ground_truth  # noqa: E402
from functional_process.cottax.models.constraints import MERIT, held  # noqa: E402
from functional_process.cottax.problem import TOP, bound_values, distributed_model  # noqa: E402

CONFIGURATION = "stellarator_helias"

# ---------------------------------------------------------------- the partition, as partition.py has it
#
# WORKAROUND, until the port's driver layer follows cottax's reworked driver API (as
# `partition.py`'s): `partition.py`'s solving functions need `study`, which does not import
# on `da-tower`, so this file was written without it. Its constants are repeated here, and
# `disciplines` is read again off this graph (`distributed_model`'s). Then: take the
# constants from `partition` and delete these copies.

MAGNET_CONSTRAINTS = (32, 34, 35, 65, 82, 83)
BUILD, OPERATION, ECONOMICS = "build", "operation", "economics"
DISCIPLINES = (BUILD, OPERATION, ECONOMICS)
DISCIPLINE_CONSTRAINTS = {
    BUILD: MAGNET_CONSTRAINTS,
    OPERATION: (2, 8, 17, 18, 24, 62, 67),
    ECONOMICS: (16,),
}
ECONOMICS_AREAS = (".costs.", ".power.", ".buildings.", ".availability.", ".vacuum.",
                   ".stellarator.fwbs.")
NOT_ECONOMICS = (".stellarator.fwbs.cryostat_and_vv_geometry",)
ALSO_BUILD = (".stellarator.coils.tf_cryo_area",)


def cid(constraint) -> int:
    return int(held(constraint).spelling.rsplit(".c", 1)[1])


def short(place) -> str:
    return place.spelling.rsplit(".", 1)[1]


@dataclasses.dataclass(frozen=True)
class Disciplines:
    """Build, operation and economics on `distributed_model`'s graph."""

    designs: dict
    """Each discipline's design variables, in the file's order; economics has none."""
    models: dict
    """Each discipline's function nodes: its models, its constraint bodies, the merit."""
    conditions: dict
    """Each discipline's condition nodes: its requirements, its bounds, and an implicit
    model on one of its cycles."""
    side: dict
    """Each function node in a discipline, with it."""
    outside: tuple
    """The function nodes no discipline holds: no design variable reaches them, or nothing
    of the problem reads them."""


def disciplines(configuration, graph) -> Disciplines:
    """`partition.disciplines` on `graph`: the magnet side is what the magnet constraints
    read at any depth, and what depends on magnet-local variables alone; the plant areas
    are economics; the rest is operation. Refused if a cycle spans two disciplines."""
    problem = configuration.problem
    deps = Dependencies.of(graph)
    owner = deps.owner
    design = tuple(problem.design)
    functions = [n for n in graph.nodes if isinstance(graph[n], FunctionalNode)]
    reach = {d: set(deps.reach([d])) for d in design}
    depends = {n: {d for d in design if n in reach[d]} for n in functions}

    constraints = (*problem.equalities, *problem.inequalities)
    magnet_c = [c for c in constraints if cid(c) in MAGNET_CONSTRAINTS]
    reached = set().union(*(depends[owner[held(c)]] for c in magnet_c))
    magnet_design = tuple(d for d in design if d in reached)
    plasma_design = tuple(d for d in design if d not in reached)
    m = set(magnet_design)
    shared = {r for n in functions if depends[n] - m for r in graph[n].reads if r in m}
    local = m - shared
    seeds = {owner[held(c)] for c in magnet_c}
    seeds |= {n for n in functions if depends[n] & local and depends[n] <= m}
    closed = seeds | set(deps.ancestors(seeds))
    magnet_nodes = {n for n in closed if n in depends and depends[n]}

    ends = {owner[MERIT], *(owner[held(c)] for c in constraints)}
    needed = ends | set(deps.ancestors(ends))

    def of(node) -> str:
        s = str(node)
        if s.startswith("['c"):
            c = int(s.strip("[]'c"))
            return next(k for k, ids in DISCIPLINE_CONSTRAINTS.items() if c in ids)
        if s == "['merit']":
            return ECONOMICS
        if s.startswith(ECONOMICS_AREAS) and not s.startswith(NOT_ECONOMICS):
            return ECONOMICS
        if node in magnet_nodes or s.startswith(ALSO_BUILD):
            return BUILD
        return OPERATION

    side = {n: of(n) for n in functions if depends[n] and n in needed}
    outside = tuple(n for n in functions if n not in side)

    cycles = deps.cycles
    implicit = {}
    for n in graph.nodes:
        if n == TOP or not isinstance(graph[n], AbstractConditionalNode) or not owns_inside(graph[n]):
            continue
        on = {side.get(k) for c in cycles if n in c for k in c} - {None}
        if len(on) != 1:
            raise ValueError(f"implicit model {n} on the cycles of {sorted(on)}")
        implicit[n] = on.pop()
    for c in cycles:
        if len(on := {side.get(n, implicit.get(n)) for n in c} - {None}) > 1:
            raise ValueError(f"a cycle spans {sorted(on)}")

    requirement = {cid(c): cx.absolute.node(cx.N["require"][f"c{cid(c)}"]) for c in constraints}
    bound = {x: cx.absolute.node(cx.N["bounds"][short(x)]) for x in design}
    designs = {BUILD: magnet_design, OPERATION: plasma_design, ECONOMICS: ()}
    conditions = {k: (*(requirement[i] for i in sorted(DISCIPLINE_CONSTRAINTS[k])),
                      *(bound[x] for x in designs[k]),
                      *(n for n, s in implicit.items() if s == k))
                  for k in DISCIPLINES}
    conditions[ECONOMICS] += (cx.absolute.node(cx.N["min_merit"]),)
    return Disciplines(
        designs=designs,
        models={k: tuple(n for n in functions if side.get(n) == k) for k in DISCIPLINES},
        conditions=conditions,
        side=side,
        outside=outside,
    )


# ---------------------------------------------------------------- the architecture

PROBLEM = {BUILD: cx.absolute.node(cx.N["OptBuild"]),
           OPERATION: cx.absolute.node(cx.N["OptOperation"]),
           ECONOMICS: cx.absolute.node(cx.N["OptEconomics"])}
WEIGHTS = cx.absolute.place(cx.V.alc.w)
"""The penalty weights `w`, one per consistency pair."""
MULTIPLIERS = cx.absolute.place(cx.V.alc.v)
"""The multiplier estimates `v`, one per consistency pair."""
CONSISTENCY = cx.Local(TOP)(TOP)
"""`C`, where the preset binds it: every consistency held exactly, over `w` and `v`, the
inner loop nested in it."""


def parts(d: Disciplines) -> tuple:
    return tuple(cx.absolute.part(PROBLEM[k], d.models[k], d.designs[k], d.conditions[k],
                                  inside=cx.SAND)
                 for k in DISCIPLINES)


def architecture(parts_, phi):
    """The preset, with `phi(w, v, *pairs)`."""
    return cx.absolute.alc(
        parts_, TOP,
        relaxing=cx.Penalising(phi, (WEIGHTS, MULTIPLIERS)),
        scalarising=cx.WeightedScalarising(weighted_sum),
    )


def weighted_sum(weights, *objectives):
    return weights @ jnp.stack([jnp.asarray(o, dtype=float) for o in objectives])


# ---------------------------------------------------------------- consistency, scaled

BETA, GAMMA = 2.2, 0.4
"""Eq. 25: a weight is raised by `BETA` where its consistency fell by less than to `GAMMA`
of its last value (Tosserams' values with a BCD inner loop)."""
INITIAL_WEIGHT = 1.0
"""Every weight at the start, on the scaled consistencies: a 1 % gap costs 1e-4 against
COE ~ 1.2 (Eq. 29 would choose it from a first solve at small weights)."""
FLOOR = 1e-6
"""The smallest reference a consistency is scaled by."""


def scaled(reference):
    """`c = (a - b) / reference` over the pairs `a1, b1, a2, b2, ...`."""
    def c(pairs):
        a = jnp.stack([jnp.asarray(x, dtype=float) for x in pairs[0::2]])
        b = jnp.stack([jnp.asarray(x, dtype=float) for x in pairs[1::2]])
        return (a - b) / reference
    return c


def augmented_lagrangian(reference, index):
    """`phi = v'c + |w o c|^2` (Tosserams et al. 2008, Eq. 18) over the pairs at `index`
    of `C`'s, so the entries of `w`, `v` and `reference` it reads are its pairs'."""
    index = jnp.asarray(index)
    c = scaled(reference[index])
    def phi(w, v, *pairs):
        k = c(pairs)
        return v[index] @ k + jnp.sum((w[index] * k) ** 2)
    return phi


def pairs_of(graph) -> tuple:
    """The consistency pairs, `(copy, value)`, in the order `C` holds them."""
    return tuple((r.lhs, r.rhs) for r in graph[CONSISTENCY].condition.relations)


def penalties(graph, pairs) -> dict:
    """Each part's `phi` node, with the positions in `pairs` of the pairs it reads.

    WORKAROUND, until cottax's relaxing tells `phi` which of `C`'s pairs it prices (e.g. a
    weight and multiplier per pair, or the pairs' positions handed to the body): the preset
    hands every part's `phi` the one body, and each part's `phi` reads only the pairs
    touching it (Eq. 20). With three parts these are different subsets of `C`'s pairs, and
    the body sees their values only, so it cannot know which entries of `w` and `v` are its
    own. Each `phi` is given its own body here instead (`build`). Then: hand
    `Penalising` one body and delete this, `augmented_lagrangian`'s `index` and `build`'s
    `Unimplement`/`implement`."""
    at = {pair: i for i, pair in enumerate(pairs)}
    held = {p for pair in pairs for p in pair}

    def of_c(place):
        """`place`, or what it is the inner loop's copy of: a place `C` holds."""
        while place not in held:
            place = unminted(place)
        return place

    out = {}
    for k in DISCIPLINES:
        node = Discrepancy()(PROBLEM[k])
        reads = tuple(map(of_c, graph[node].reads[2:]))
        out[node] = tuple(at[pair] for pair in zip(reads[0::2], reads[1::2], strict=True))
    return out


@choice(DriverImplementation)
class MethodOfMultipliers(DriverImplementation):
    """Tosserams et al.'s outer loop (2008, Section 5.3) as `C`'s driver. Each step reads
    the scaled consistencies `c` off the inner loop's answer, sets `v <- v + 2 w o w o c`
    (Eq. 24), and multiplies a weight by `beta` where its consistency fell by less than a
    factor `gamma` since the step before (Eq. 25); that last `c` is the driver's own
    memory. Any other unknown of `C` (alternating: the inner loop's copies, combined into
    `C`) is moved to what it copies in the same step, a Picard step. It stops once `c`
    and the copies' relative step are both below `tol` (Eqs. 26-27 in kind)."""

    family = cx.RootFinding
    supports = (Steps,)

    reference : object
    beta      : float = BETA
    gamma     : float = GAMMA
    tol       : float = 1e-6
    max_steps : int   = 5000

    def __call__(self, posed, context, data):
        unknowns = list(data[cx.Start])
        owned = tuple(posed.condition.owns_inside)       # posed.condition: C's condition
        iw, iv = owned.index(WEIGHTS), owned.index(MULTIPLIERS)
        relations = programme(posed.condition).equalities
        links = [i for i, r in enumerate(relations) if r.lhs not in owned and r.rhs not in owned]
        moved = {owned.index(r.lhs if r.lhs in owned else r.rhs): (i, r.lhs in owned)
                 for i, r in enumerate(relations) if i not in links}
        last = None
        for step in range(1, self.max_steps + 1):
            u = tuple(unknowns)
            residuals = cx.canonical(posed.condition, u, posed.conditions(u, context)).equalities
            c = jnp.stack([residuals[i] for i in links]) / self.reference
            change = 0.0
            for j, (i, lhs) in moved.items():
                step_ = residuals[i] if lhs else -residuals[i]
                unknowns[j] = unknowns[j] - step_
                change = max(change, float(jnp.max(jnp.abs(step_) / jnp.maximum(
                    jnp.abs(unknowns[j]), FLOOR))))
            worst = float(jnp.max(jnp.abs(c)))
            if worst < self.tol and change < self.tol:
                break
            w, v = unknowns[iw], unknowns[iv]
            unknowns[iv] = v + 2 * w * w * c
            if last is not None:
                unknowns[iw] = jnp.where(jnp.abs(c) > self.gamma * jnp.abs(last), self.beta * w, w)
            last = c
        else:
            raise RuntimeError(f"method of multipliers did not converge: max |c| {worst:.1e}, "
                               f"copies' step {change:.1e} after {self.max_steps} steps")
        return tuple(unknowns), ({Steps: (step,)} if Steps in posed.reports else {})


# ---------------------------------------------------------------- the values, as study.py gives them
#
# `study.values` and `study.cold_state` on `da-tower`: every input from the
# configuration's state (`truth.ground_truth`), each start from the value of the place
# it starts, read off an MDA at the file's design.
#
# WORKAROUND, until the port's driver layer follows cottax's reworked driver API (as
# `partition.py`'s): `study` does not import on `da-tower`, so `values`, `mda_env` and
# their helpers repeat it here. Then: call `study`'s and delete these copies.

GIVEN_STARTS = {".pf_coil.ind_pf_cs_plasma_mutual": 1.0, ".pf_coil.n_pf_coil_turns": 100.0}
"""`study.GIVEN_STARTS`: a start the state's zero is no guess for."""
SUPPLIED_STARTS = {".stellarator.wp_width_r_min": ".stellarator.wp_width_r_min_guess"}
"""`study.SUPPLIED_STARTS`: the coil intersection's start, read off the node computing it."""
SCALE_FLOOR = 1e-8


def stripped(place):
    """What `place` is a copy of, every mint stripped."""
    while (u := unminted(place)) != place:
        place = u
    return place


def typed(value):
    """`study._typed`: an integer static, a number an array, a table as it is."""
    if isinstance(value, int | np.integer) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, jax.Array):
        return value
    try:
        array = np.asarray(value)
    except ValueError:
        return value
    if array.dtype.kind in "iu":
        return _nested(array.tolist())
    return array if array.dtype.kind in "bfc" else value


def _nested(x):
    return tuple(map(_nested, x)) if isinstance(x, list) else x


def truth(state, place, env, default=None):
    """The state's value at `place`, else `env`'s, else `default` where one is given."""
    try:
        return ground_truth(state, place)
    except (AttributeError, KeyError, TypeError):
        if place in env:
            return env[place]
        if default is not None:
            return default
        raise KeyError(f"no value for {place!r}: neither the state nor the MDA holds it") from None


def values(graph, state, given=None, env=None, design=()):
    """A value at every input of `graph`: `given`; a start of a design variable from the
    state, any other start from `env` at what it starts (else the state); a scale
    `|start|`; any other input from the state, else `env`."""
    from cottax.consumers.execution.structures import slots
    given, env = dict(given or {}), dict(env or {})
    table = slots(graph, stripped)
    out = {}
    starts = {}
    roles = {s.place for s in table if s.key is not cx.Inputs}
    for s in table:
        if s.place in out or s.place not in graph.boundary_inputs:
            continue
        if s.key is cx.Inputs and s.place in roles and s.place not in given:
            continue                       # a driver's datum: under its role
        if s.place in given:
            value = given[s.place]
        elif s.key is cx.Start:
            at = s.at
            if at in design or at not in env:
                value = truth(state, at, env, default=0.0)
            else:
                value = env[at]
            if (fixed := GIVEN_STARTS.get(at.spelling)) is not None:
                value = jnp.full_like(jnp.asarray(value, dtype=float), fixed)
            starts[s.unknown] = value
        elif s.key is cx.Scales:
            continue                       # after the starts
        else:
            value = truth(state, s.at, env)
        out[s.place] = typed(value)
    for s in table:
        if s.key is cx.Scales and s.place not in out:
            out[s.place] = scaling(graph[s.problem], starts)
    return out


def scale(value):
    return jnp.asarray(np.maximum(np.abs(np.asarray(value, dtype=float)), SCALE_FLOOR))


def scaling(problem, starts):
    """A problem's `Scaling`: each unknown by `|start|`, and each relation holding one of
    its unknowns (a copy SAND holds equal to its original) by the same; the rest at 1."""
    own = owns_inside(problem)
    held_ = tuple(dict.fromkeys(r.lhs for r in problem.condition.relations
                                if r.lhs in own and r.op is cx.Eq))
    return cx.Scaling(cx.OrderedMap((u, scale(starts[u])) for u in own), None,
                      cx.OrderedMap((u, scale(starts[u])) for u in held_))


def machine_model(configuration):
    """`study.machine_model`: the machine, every constraint body and the merit."""
    problem = configuration.problem
    bodies = {held(c).segments[-1].name: c for c in (*problem.equalities, *problem.inequalities)}
    return cx.absolute.declare(configuration.machine, bodies | {"merit": problem.minimise})


def supplied(model):
    """`study._supplied`: each start `SUPPLIED_STARTS` names read off the node computing it,
    where that node is not downstream of the problem."""
    from cottax.core import Rename
    g = model.graph
    deps = Dependencies.of(g)
    by_spelling = {v.spelling: v for v in deps.owner}
    from cottax.consumers.execution.structures import slots
    ops = []
    for s in slots(g, stripped):
        if s.key is not cx.Start or s.unknown is None:
            continue
        target = by_spelling.get(SUPPLIED_STARTS.get(s.unknown.spelling, ""))
        if target is not None and deps.owner[target] not in deps.descendants([s.problem]):
            ops.append(Rename(s.problem, ((s.place, target),)))
    for op in ops:
        model = model + op
    return model


def mda_env(configuration, state) -> dict:
    """Every place's value after an MDA of the machine at the file's design: each cycle
    cut Gauss-Seidel in the order cutting fewest (`study.RULE`), closed by Picard at the
    port's tolerances, a root find by Newton."""
    from cottax.consumers.execution import GraphWithValues
    from cottax.consumers.execution.run import run
    model = machine_model(configuration) + cx.absolute.mda(cx.GaussSeidelMinimal(18))
    model = supplied(model + cx.absolute.drive(cx.Picard(rtol=1e-6, atol=1e-8), cx.Newton()))
    g = model.graph
    out = run(GraphWithValues(g, values(g, state)))
    env = {k: v for k, v in out.items() if stripped(k) == k}
    for k, v in out.items():                 # a copy or a start where nothing else is
        env.setdefault(stripped(k), v)
    return env


# ---------------------------------------------------------------- the run

INNER = dict(rtol=1e-6, atol=1e-10, max_steps=1000)
"""The nested scheme's inner loop, Picard on the copies the parts read of each other."""
SLSQP = dict(tol=1e-8, max_steps=500)
SAND_COE = 1.2184414
"""SAND's COE on this file (`out/benchmark.md`, 2026-12-08)."""
SAND_DESIGN = {"b_plasma_toroidal_on_axis": 4.71645, "rmajor": 26.6445,
               "temp_plasma_electron_vol_avg_kev": 5.70273,
               "nd_plasma_electrons_vol_avg": 1.73918e20, "hfact": 1.04795,
               "t_tf_superconductor_quench": 31.8107, "f_a_tf_turn_cable_copper": 0.717695,
               "f_nd_alpha_thermal_electron": 0.029925}


def build(configuration, env):
    """The preset on `distributed_model`, each part's `phi` scaled by the consistency pairs'
    values in `env`; with the pairs and their references."""
    model = distributed_model(configuration)
    d = disciplines(configuration, model.graph)
    # WORKAROUND (`penalties`): a placeholder body, each part's own given once the pairs
    # are known.
    built = model + architecture(parts(d), augmented_lagrangian(jnp.ones(1), (0,)))
    pairs = pairs_of(built.graph)
    reference = jnp.asarray([max(abs(float(np.asarray(env[stripped(b)]))), FLOOR)
                             for _, b in pairs])
    index = penalties(built.graph, pairs)
    built = (built + Unimplement(tuple(index))
             + cx.absolute.implement({node: augmented_lagrangian(reference, at)
                                      for node, at in index.items()}))
    return built, d, pairs, reference


def alternating(model):
    """The inner loop folded into `C` (Tosserams' alternating direction, Section 5.5): one
    solve over the weights, the multipliers and the copies, so a sweep starts where the
    last ended. The parts are unnested from the inner loop and the inner loop from `C`;
    the two are combined at `C`, and the parts nested in it."""
    from cottax.core import Nest, Unnest
    g = model.graph
    inner = g.within[PROBLEM[BUILD]]
    inside = tuple(n for n, o in g.within.items() if o == inner)
    model = model + Unnest(inner)
    for n in inside:
        model = model + Unnest(n)
    model = model + cx.Combine(CONSISTENCY, (CONSISTENCY, inner), cx.RelationalCondition)
    for n in inside:
        model = model + Nest(n, CONSISTENCY)
    return model


def driven(model, reference, beta=BETA, strict=True):
    """`C` by the method of multipliers; every other problem by the shipped drivers, each
    part's SLSQP scaled."""
    model = (model + cx.absolute.assign(CONSISTENCY, cx.RootFinding, optional=(Steps,))
             + cx.absolute.implement({CONSISTENCY: MethodOfMultipliers(reference, beta)}))
    return model + cx.absolute.drive(cx.ScipyMinimize(**SLSQP, strict=strict),
                                     cx.Picard(**INNER), cx.Newton(),
                                     optional=(cx.Scales, Steps))


def graph(configuration, scheme="alternating"):
    """The case as drawn: built, folded as `scheme` says and driven, not solved. One MDA
    is solved, for the magnitudes the consistencies are scaled by."""
    env = mda_env(configuration, state_of(configuration))
    built, _d, _pairs, reference = build(configuration, env)
    if scheme == "alternating":
        built = alternating(built)
    return driven(built, reference).graph


def logged_slsqp(every=1):
    """Print each SLSQP solve as it ends: its size (which says the part), scipy's verdict,
    its iterations and objective. Patches the name `scipy_minimize` calls."""
    from cottax.relational.consumers.execution.jax_solvers import scipy_minimize as sm
    inner, count = sm.minimize, [0]
    def minimize(fun, x0, *args, **kwargs):
        result = inner(fun, x0, *args, **kwargs)
        count[0] += 1
        if not result.success or count[0] % every == 0:
            print(f"    slsqp #{count[0]:5} n={np.size(x0):2} {'ok ' if result.success else 'FAIL'} "
                  f"nit={result.get('nit', -1):3} f={float(result.fun):.9g} {result.message}",
                  flush=True)
        return result
    sm.minimize = minimize
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="build and value, do not run")
    parser.add_argument("--every", type=int, default=30,
                        help="print every n-th SLSQP solve (and every failed one)")
    parser.add_argument("--scheme", choices=("alternating", "nested"), default="alternating",
                        help="one fixed point over the state and the copies, or the "
                             "preset's inner loop inside the outer")
    parser.add_argument("--beta", type=float, default=None,
                        help="Eq. 25's beta: default 1 alternating, 2.2 nested")
    parser.add_argument("--initial-weight", type=float, default=None,
                        help="w at the start: default 0.5 alternating, 1 nested")
    parser.add_argument("--lenient", action="store_true",
                        help="a part whose SLSQP fails is taken as it stands")
    args = parser.parse_args()

    from cottax.consumers.execution import GraphWithValues
    from cottax.consumers.execution.run import run

    conf = load(CONFIGURATION)
    state = state_of(conf)
    t = time.time()
    env = mda_env(conf, state)
    print(f"MDA at the file's design: COE {float(np.asarray(env[MERIT])):.7f} "
          f"({time.time() - t:.1f} s)")
    nested = args.scheme == "nested"
    beta = args.beta if args.beta is not None else (BETA if nested else 1.0)
    weight = args.initial_weight if args.initial_weight is not None else (1.0 if nested else 0.5)
    built, d, pairs, reference = build(conf, env)
    if not nested:
        built = alternating(built)
    print(f"  scheme {args.scheme}, beta {beta}, gamma {GAMMA}, initial weight {weight}")
    for k in DISCIPLINES:
        print(f"  {k:10} {len(d.models[k]):3} models, {len(d.conditions[k]):2} conditions, "
              f"design {[short(x) for x in d.designs[k]]}")
    print(f"  {len(d.outside)} models outside the parts; {len(pairs)} consistency pairs")
    model = driven(built, reference, beta, strict=not args.lenient)
    g = model.graph
    folds = {p: jnp.ones(len(g[g.readers[p][0]].reads) - 1)
             for p in g.boundary_inputs if str(p).startswith("^weights")}
    given = {**bound_values(conf), **folds}
    m = len(pairs)
    starts_v = {WEIGHTS: jnp.full(m, weight), MULTIPLIERS: jnp.zeros(m)}
    vals = values(g, state, given, {**env, **starts_v}, design=tuple(conf.problem.design))
    print(f"  {len(vals)} inputs valued")
    if args.check:
        return

    count = logged_slsqp(every=args.every)
    t = time.time()
    out = run(GraphWithValues(g, vals))
    took = time.time() - t
    coe = float(np.asarray(out[MERIT]))
    c = np.asarray(scaled(reference)(tuple(out[p] for pair in pairs for p in pair)))
    print(f"\nALC from the preset: COE {coe:.7f} (SAND {SAND_COE}, {coe - SAND_COE:+.2e}); "
          f"max |c| {np.max(np.abs(c)):.1e}; {count[0]} SLSQP solves; {took:.0f} s")
    for k, v in sorted(((str(p), out[p]) for p in out if str(p).startswith("^steps"))):
        print(f"  {k}: {np.asarray(v)}")
    w, v = np.asarray(out[WEIGHTS]), np.asarray(out[MULTIPLIERS])
    print(f"  weights {w.min():.3g} to {w.max():.3g}; max |v| {np.abs(v).max():.3g}")
    for x in conf.problem.design:
        got = float(np.asarray(out[x]))
        ref = SAND_DESIGN[short(x)]
        print(f"  {short(x):34} {got:.6g}  SAND {ref:.6g}  ({(got - ref) / ref:+.1e})")
    problem = conf.problem
    eq = [float(np.asarray(out[held(c_)])) for c_ in problem.equalities]
    ie = [float(np.asarray(out[held(c_)])) for c_ in problem.inequalities]
    print(f"  max |equality| {max(map(abs, eq)):.1e}; max inequality {max(ie):.1e}")


if __name__ == "__main__":
    main()
