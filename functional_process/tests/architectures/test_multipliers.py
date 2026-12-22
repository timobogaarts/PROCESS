"""The port's `MethodOfMultipliers` (`architectures/multipliers.py`) answering an ALC
consistency `C` on a toy with a closed-form answer, by plain sweeps and by Anderson mixing,
eagerly and under jit, stopping on its step or on Tosserams' Eqs. 26-27; and its refusal of a
problem that is not a consistency. Then the port's `InnerLoop` answering a fixed point that
carries a lagged objective, stopping on Eq. 28, by Picard sweeps and by Anderson mixing.

The toy: minimise `(x - 1)^2 + (z - 2)^2` subject to `x = z`, split in two parts, each
minimising its term and `phi = v c + w^2 c^2`, `c = x - z`. Each part's minimiser is closed
form, so the interior is two functions and no solve. Part 1 reads `z` through a copy `C`
moves (`z_copy = z`): one sweep is part 1, then part 2, then the copy and `v` updated. The
answer is `x = z = 1.5`, `v = -1` (part 1's stationarity at `x = z`: `2 (x - 1) + v = 0`).
"""

import cottax.assemblies.jax as cx
import equinox as eqx
import jax.numpy as jnp
import pytest
from cottax.assemblies.jax import Scope, V
from cottax.consumers.execution import GraphWithValues, run
from cottax.core import ConditionalNode, Insert, Plan
from cottax.core.conditional import Steps
from cottax.core.frozen import OrderedMap
from cottax.relational import Eq, Relation
from jax.tree_util import GetAttrKey

from functional_process.cottax.architectures.contracts import SURFACE, Start
from functional_process.cottax.architectures.multipliers import (
    AndersonMixing,
    InnerLoop,
    MethodOfMultipliers,
    NotAConsistency,
    PlainSweeps,
)

toy = Scope(V.toy, GetAttrKey)
"""A synthetic area for the toy, as `test_drivers.py`'s."""


def part_1(z_copy, v, w):
    """`argmin_x (x - 1)^2 + v (x - z_copy) + w^2 (x - z_copy)^2`."""
    return (2.0 + 2.0 * w**2 * z_copy - v) / (2.0 + 2.0 * w**2)


def part_2(x, v, w):
    """`argmin_z (z - 2)^2 + v (x - z) + w^2 (x - z)^2`."""
    return (4.0 + v + 2.0 * w**2 * x) / (2.0 + 2.0 * w**2)


X, Z, Z_COPY = toy.place("x"), toy.place("z"), toy.place("z_copy")
W, MULTIPLIER = toy.place("w"), toy.place("v")
C = cx.absolute.node("consistency")


def toy_alc(owned=(Z_COPY, W, MULTIPLIER)):
    """The two parts' functions, and `C` over `owned` holding the copy moved and `x = z`."""
    graph = cx.absolute.declare(
        {"part_1": toy.function(part_1, "x"), "part_2": toy.function(part_2, "z")}
    ).graph
    condition = cx.RelationalCondition(
        relations=(Relation(Z_COPY, Z, Eq), Relation(X, Z, Eq)),
        objectives=(),
        owns_inside=tuple(owned),
        reads_outside=(),
    )
    return Plan(graph) + Insert({C: ConditionalNode(condition)})


def driven(driver, plan=None):
    plan = toy_alc() if plan is None else plan
    return (
        plan
        + SURFACE.assign(C, cx.RootFinding, optional=(Steps,))
        + cx.absolute.implement({C: driver})
    ).graph


def values(graph, given=()):
    """`C`'s starts: the copy at 0, `w` at 1, `v` at 0; and `given` beside them."""
    starts = graph[C].driver.data[Start]
    return OrderedMap(
        (*zip(starts, map(jnp.asarray, (0.0, 1.0, 0.0)[: len(starts)])), *given)
    )


SCHEMES = {"plain": PlainSweeps(beta=1.0), "anderson": AndersonMixing()}
"""Plain sweeps at `beta = 1`: the copy is moved inside `C` (alternating direction), so Eq. 25
would raise the weights every sweep until the copy hardly moves (as cottax's Sellar test found)."""


@pytest.mark.parametrize("stop", ("step", "consistency"))
@pytest.mark.parametrize("scheme", SCHEMES)
def test_the_method_of_multipliers_reaches_the_toy_s_answer(scheme, stop):
    sweeps = []
    driver = MethodOfMultipliers(
        scheme=SCHEMES[scheme], tol=1e-9, max_steps=500, stop=stop,
        callback=lambda k, c, step: sweeps.append(k),
    )
    graph = driven(driver)
    out = run(GraphWithValues(graph, values(graph)))
    assert float(out[X]) == pytest.approx(1.5, abs=1e-6)
    assert float(out[Z]) == pytest.approx(1.5, abs=1e-6)
    assert float(out[MULTIPLIER]) == pytest.approx(-1.0, abs=1e-6)
    assert sweeps and sweeps[-1] < 500


def test_anderson_under_jit_answers_as_eagerly():
    graph = driven(MethodOfMultipliers(scheme=AndersonMixing(), tol=1e-9))
    given = values(graph)
    eager = run(GraphWithValues(graph, given))
    traced = eqx.filter_jit(lambda g, v: run(GraphWithValues(g, v)))(graph, given)
    for place in (X, Z, MULTIPLIER):
        assert float(traced[place]) == pytest.approx(float(eager[place]), abs=1e-10)


def test_a_problem_with_no_weights_and_multipliers_is_refused():
    """`C` owning only the copy: no unknown left for `w` and `v`."""
    graph = driven(MethodOfMultipliers(), toy_alc(owned=(Z_COPY,)))
    given = values(graph, ((W, jnp.asarray(1.0)), (MULTIPLIER, jnp.asarray(0.0))))
    with pytest.raises(ValueError, match="0 of its unknowns are on no relation"):
        run(GraphWithValues(graph, given))
    assert issubclass(NotAConsistency.error, ValueError)


def test_an_unknown_stop_is_refused():
    graph = driven(MethodOfMultipliers(stop="objective"))
    with pytest.raises(ValueError, match="stop is 'step' or 'consistency'"):
        run(GraphWithValues(graph, values(graph)))


# ----------------------------------------------------------------- the inner loop

Y, Y_COPY = toy.place("y"), toy.place("y_copy")
F, F_HAT = toy.place("F"), toy.place("F_hat")
FP = cx.absolute.node("inner")


def toy_inner(owned=(Y_COPY, F_HAT)):
    """`x = cos(y_copy) / 2`, `y = sin(x) / 2 + 1/5`, and `F = x^2 + y` lagged into `F_hat`:
    the fixed point `FP` over `owned` moving the copy and `F_hat`."""
    graph = cx.absolute.declare({
        "a": toy.function(lambda y_copy: 0.5 * jnp.cos(y_copy), "x"),
        "b": toy.function(lambda x: 0.5 * jnp.sin(x) + 0.2, "y"),
        "f": toy.function(lambda x, y: x**2 + y, "F"),
    }).graph
    condition = cx.RelationalCondition(
        relations=(Relation(Y_COPY, Y, Eq), Relation(F_HAT, F, Eq)),
        objectives=(),
        owns_inside=tuple(owned),
        reads_outside=(),
    )
    return (
        Plan(graph)
        + Insert({FP: ConditionalNode(condition)})
        + SURFACE.assign(FP, cx.FixedPointIteration, optional=(Steps,))
    )


def inner_run(driver):
    """The toy run from the copy and `F_hat` at 0, and the sweeps it reports."""
    graph = (toy_inner() + cx.absolute.implement({FP: driver})).graph
    starts = graph[FP].driver.data[Start]
    out = run(GraphWithValues(graph, OrderedMap(zip(starts, map(jnp.asarray, (0.0, 0.0))))))
    return out, int(out[graph[FP].driver.reports[Steps][0]])


def toy_fixed_point():
    """The toy's fixed point by many plain iterations."""
    y = 0.0
    for _ in range(200):
        x = 0.5 * jnp.cos(y)
        y = 0.5 * jnp.sin(x) + 0.2
    return float(x), float(y)


@pytest.mark.parametrize("anderson", (0, 5))
def test_the_inner_loop_stops_on_eq_28_at_the_fixed_point(anderson):
    out, sweeps = inner_run(InnerLoop(objective=F_HAT, eps=1e-12, anderson=anderson))
    x, y = toy_fixed_point()
    assert float(out[X]) == pytest.approx(x, abs=1e-9)
    assert float(out[Y]) == pytest.approx(y, abs=1e-9)
    assert float(out[F_HAT]) == pytest.approx(x**2 + y, abs=1e-9)
    assert 2 <= sweeps < 300


def test_anderson_takes_no_more_sweeps_than_picard():
    _, picard = inner_run(InnerLoop(objective=F_HAT, eps=1e-12, anderson=0))
    _, anderson = inner_run(InnerLoop(objective=F_HAT, eps=1e-12, anderson=5))
    assert anderson <= picard


def test_the_inner_loop_stops_at_its_cap_on_a_sweep():
    """At the cap the answer is the third plain sweep's output from the copy at 0."""
    out, sweeps = inner_run(InnerLoop(objective=F_HAT, eps=0.0, anderson=0, max_steps=3))
    y, f = 0.0, None
    for _ in range(3):
        x = 0.5 * jnp.cos(y)
        y, f = 0.5 * jnp.sin(x) + 0.2, x**2 + (0.5 * jnp.sin(x) + 0.2)
    assert sweeps == 3
    assert float(out[Y_COPY]) == pytest.approx(float(y), abs=1e-14)
    assert float(out[F_HAT]) == pytest.approx(float(f), abs=1e-14)


def test_the_inner_loop_under_jit_answers_as_eagerly():
    graph = (toy_inner() + cx.absolute.implement({FP: InnerLoop(objective=F_HAT, eps=1e-12)})).graph
    given = OrderedMap(zip(graph[FP].driver.data[Start], map(jnp.asarray, (0.0, 0.0))))
    eager = run(GraphWithValues(graph, given))
    traced = eqx.filter_jit(lambda g, v: run(GraphWithValues(g, v)))(graph, given)
    for place in (X, Y, F_HAT):
        assert float(traced[place]) == pytest.approx(float(eager[place]), abs=1e-12)


def test_an_objective_that_is_not_an_unknown_is_refused():
    with pytest.raises(ValueError, match="not one of its unknowns"):
        inner_run(InnerLoop(objective=F, eps=1e-12))
