'''
`MethodOfMultipliers`: ALC's outer loop (Tosserams, Etman & Rooda 2008, Section 5) as the driver
of the consistency `C`, by plain sweeps (`PlainSweeps`) or by Anderson mixing (`AndersonMixing`);
and `InnerLoop`, ALC's inner loop (Section 5.2) as the driver of the fixed point the parts are
nested in, stopping on the relaxed objective's change (Eq. 28). The port's, not cottax's: cottax's ALC preset builds `C` and its inner loop and assigns no driver, and these
are plugged in with `assign` + `implement` as `SlsqpDriver` is. It reaches cottax through its doors
only (`tests/test_cottax_doors.py`); `_compiled` is a copy of cottax's private helper.

`C` is read by structure, never by name. Of its relations, all equalities, one with an unknown
on one side moves that unknown to its other side (the inner loop's copies, when it is folded into
`C`: alternating direction; or the starts `C` hands a loop nested in it); one with no unknown is a consistency, a part of `c`. The two
unknowns no relation moves are the relaxing's parameters, in `C`'s order: the weights `w`, then
the multipliers `v`, as `Penalising(phi, (w, v))` declares them.

A sweep is one walk of `C`'s interior at a point, so one solve of every part; with the update of
`v`, it is a map `G(copies, v) = (where the sweep moved the copies, v + 2 w o w o c)` whose fixed
point is ALC's answer. The sweep is compiled once, and the loop runs on the host, through
`pure_callback` under a trace, as `HostMinimiser`'s solves do.
'''

import functools
import math
from collections.abc import Callable, Iterator
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from cottax.assemblies.jax import FixedPointIteration, RootFinding, canonical
from cottax.consumers.execution.interface import DriverImplementation
from cottax.consumers.execution.interface_types import ByRole, Context, Posed, Unknowns
from cottax.consumers.surface.interface_types import Start as StartMint
from cottax.core import Place, Violation, first, mint_of
from cottax.core.conditional import Start, Steps
from cottax.core.frozen import Frozen, choice
from cottax.relational import programme

from functional_process.cottax.architectures.reading import IterationDriver, NextValues


def _compiled(program: Callable, static: tuple, fixed: Any, leaves: tuple) -> Callable:
    '''`program` compiled now, from the shapes of `leaves`, which are being traced: nothing is
    running yet. A copy of cottax's `jax_solvers.host._compiled`, which no door offers. A first
    compile in the callback can hang on a GPU, as XLA's autotuner times its candidates with the
    GPU to itself, and the graph holds it, waiting on this callback. The callback gets each leaf
    as numpy, so the example is of its dtype and not weakly typed.'''
    arrays, *rest = jax.tree.map(lambda leaf: np.zeros(jnp.shape(leaf), jnp.asarray(leaf).dtype),
                                 leaves)
    return functools.partial(program.lower(*static, eqx.combine(arrays, fixed), *rest).compile(),
                             *static)


UNIT_FLOOR = 1e-6
'''Below this magnitude a copy's start does not set its unit; the floor does.'''


class PlainSweeps(Frozen):
    '''One sweep at a time: `v <- v + 2 w o w o c` (Eq. 24), and a weight times `beta` where
    its consistency fell by less than a factor `gamma` since the sweep before (Eq. 25). With the
    inner loop folded into `C`, that is every sweep, not every inner solve: on Sellar the
    weights then grow until SLSQP finds its constraints incompatible, and `beta = 1` holds.'''

    beta  : float = 2.2
    gamma : float = 0.4


class AndersonMixing(Frozen):
    '''`scipy.optimize.anderson` on `F(z) = G(z) - z`, `z` the copies over their units and
    `v / (2 w o w)`: in those units `F` is the copies' step and `c` itself. The weights stay at
    their start. Fields as scipy names them: `M` the history, `w0` its regularisation (not an
    ALC weight), `alpha` the initial Jacobian `-1/alpha` (at 1 the first step is a plain sweep).
    A sweep that fails or is not finite is not taken: the mixing restarts from the last good
    point, with an empty history, up to `restarts` times. `warmup` plain sweeps go first.'''

    M        : int   = 5
    w0       : float = 0.01
    alpha    : float = 1.0
    restarts : int   = 3
    warmup   : int   = 0


class Reading(NamedTuple):
    '''`C` as the method reads it, by index: per moved unknown its relation and whether the
    unknown is that relation's left side, the consistencies' relations, and `w` and `v`.'''

    moved     : tuple[tuple[int, int, bool], ...]
    held      : tuple[int, ...]
    parameters: tuple[int, int]


def reading(posed: Posed) -> Reading:
    '''`C`'s relations sorted by structure (module docstring); refused if it is not `C`.'''
    first(check_consistency(posed))
    unknowns, relations = posed.condition.unknowns, programme(posed.condition).equalities
    moved, held = [], []
    for i, r in enumerate(relations):
        if r.lhs in unknowns or r.rhs in unknowns:
            lhs = r.lhs in unknowns
            moved.append((unknowns.index(r.lhs if lhs else r.rhs), i, lhs))
        else:
            held.append(i)
    w, v = (j for j in range(len(unknowns)) if j not in {m for m, _, _ in moved})
    return Reading(tuple(moved), tuple(held), (w, v))


def check_consistency(posed: Posed) -> Iterator[Violation]:
    '''Equalities only, each moving at most one unknown, no unknown moved twice, and exactly
    two unknowns moved by none.'''
    unknowns, form = posed.condition.unknowns, programme(posed.condition)
    for group, stated in (('objectives', form.objectives), ('inequalities', form.inequalities),
                          ('bounds', [b for side in (form.lower, form.upper)
                                      for bs in side.values() for b in bs])):
        if stated:
            yield NotAConsistency(f'it states {len(stated)} {group}')
    moved = []
    for r in form.equalities:
        sides = [s for s in (r.lhs, r.rhs) if s in unknowns]
        if len(sides) == 2:
            yield NotAConsistency(f'a relation equates two of its unknowns, {sides}')
        moved += sides
    if len(moved) != len(set(moved)):
        yield NotAConsistency('a relation moves an unknown another relation moves too')
    free = [u for u in unknowns if u not in moved]
    if len(free) != 2:
        yield NotAConsistency(f'{len(free)} of its unknowns are on no relation, not the two of '
                              f'the weights and the multipliers: {free}')


@eqx.filter_jit
def _sweep(posed: Posed, unravel: Callable, read: Reading, context: Context,
           y: jax.Array) -> tuple[jax.Array, jax.Array]:
    '''One walk of the interior at `y`: every unknown where the sweep moves it (`w` and `v`
    where they are), and the consistencies, flat.'''
    u = unravel(y)
    residuals = canonical(posed.condition, u, posed.conditions(u, context)).equalities
    went = list(u)
    for j, i, lhs in read.moved:
        went[j] = jax.tree.map(lambda a, r: a - r if lhs else a + r, u[j], residuals[i])
    return (ravel_pytree(tuple(went))[0],
            ravel_pytree(tuple(residuals[i] for i in read.held))[0])


@choice(DriverImplementation)
class MethodOfMultipliers(DriverImplementation):
    '''
    ALC's outer loop answering `C` (module docstring), by `scheme`: `PlainSweeps` or
    `AndersonMixing`. By `stop`: `'step'` stops once `max |c| <= tol` and no copy moved by
    more than `tol` of its unit, its start's magnitude (at least `UNIT_FLOOR`), over the
    sweep (Eqs. 26-27 in kind); `'consistency'` is Eqs. 26-27 as Tosserams et al. state
    them, `max |c| <= tol` and `max |c - c_prev| <= tol` over the sweep. It answers where
    the last sweep went, `v` updated. `Steps` is the sweeps.
    '''

    family   = RootFinding
    supports = (Steps,)

    scheme    : PlainSweeps | AndersonMixing = PlainSweeps()
    scale     : tuple[float, ...] | None = None
    '''`c` is the consistencies over it, entry by entry in `C`'s order, flattened: the scale
    `phi` divides them by, which `v` and `w` are then in. `None`: as they are.'''
    tol       : float = 1e-6
    max_steps : int   = 1000
    strict    : bool  = True
    '''Raise when `max_steps` sweeps do not converge; off, the last sweep is the answer.'''
    callback  : Callable | None = None
    '''`callback(sweep, max |c|, max copy step)`, on the host after each sweep.'''
    stop      : str = 'step'
    '''`'step'` or `'consistency'` (the class docstring).'''

    def __call__[V: Place](self, posed: Posed[V], context: Context,
                           data: ByRole) -> tuple[Unknowns, ByRole]:
        if self.stop not in ('step', 'consistency'):
            raise ValueError(f"stop is 'step' or 'consistency', not {self.stop!r}")
        read = reading(posed)
        start, unravel = ravel_pytree(tuple(data[Start]))
        sizes = [math.prod(jnp.shape(u)) for u in data[Start]]
        span = lambda j: np.arange(*np.cumsum([0, *sizes])[j:j + 2])
        arrays, fixed = eqx.partition(context, eqx.is_array)
        traced = any(isinstance(leaf, jax.core.Tracer) for leaf in jax.tree.leaves((arrays, start)))
        static = (posed, unravel, read)
        walk = (_compiled(_sweep, static, fixed, (arrays, start)) if traced
                else functools.partial(_sweep, *static))
        device = jax.devices()[0]    # asked here: in the callback it is the CPU
        index = (np.concatenate([span(j) for j, _, _ in read.moved] or [np.zeros(0, int)]),
                 *map(span, read.parameters))
        scale = 1.0 if self.scale is None else np.abs(np.asarray(self.scale, float))

        def host(arrays: Any, start: Any) -> tuple[np.ndarray, np.ndarray]:
            begin = np.asarray(start, float)
            context = eqx.combine(jax.device_put(arrays, device), fixed)
            def sweep(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                went, c = walk(context, jax.device_put(np.asarray(y, start.dtype), device))
                return np.array(went, float), np.asarray(c, float) / scale
            units = np.maximum(np.abs(begin[index[0]]), UNIT_FLOOR)
            y, steps = _Loop(self, sweep, begin, units, *index).run()
            return np.asarray(y, start.dtype), np.asarray(steps, np.int32)

        if traced:
            answer, steps = jax.pure_callback(
                host, (jax.ShapeDtypeStruct(start.shape, start.dtype),
                       jax.ShapeDtypeStruct((), np.int32)),
                arrays, start, vmap_method='sequential')
        else:
            answer, steps = host(arrays, start)
        return tuple(unravel(answer)), ({Steps: (steps,)} if Steps in posed.reports else {})


class _Cap(Exception):
    '''The sweep budget is spent.'''


class _Failed(Exception):
    '''A sweep failed, or was not finite, at the point asked.'''


class _Loop:
    '''The outer loop on the host, in numpy: `sweep(y) -> (went, c)` is one walk of the
    interior, `copies`, `w`, `v` index `y`, and `units` is each copy's unit.'''

    def __init__(self, method: MethodOfMultipliers, sweep: Callable, start: np.ndarray,
                 units: np.ndarray, copies: np.ndarray, w: np.ndarray, v: np.ndarray) -> None:
        self.method, self.sweep, self.copies, self.w, self.v = method, sweep, copies, w, v
        self.start, self.units, self.count, self.last = start, units, 0, None
        self.worst = (np.inf, np.inf)
        self.c, self.c_prev = None, None

    def at(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        '''One sweep at `y`: where it went (`v` updated), `c`, and the copies' step in units.'''
        if self.count >= self.method.max_steps:
            raise _Cap
        self.count += 1
        try:
            went, c = self.sweep(y)
        except Exception as failure:
            raise _Failed(f'sweep {self.count}: {type(failure).__name__}: {failure}') from failure
        if not (np.all(np.isfinite(went)) and np.all(np.isfinite(c))):
            raise _Failed(f'sweep {self.count}: not finite')
        if c.size != self.v.size or c.size != self.w.size:
            raise ValueError(f'{c.size} consistencies, but {self.w.size} weights and '
                             f'{self.v.size} multipliers')
        went[self.v] = y[self.v] + 2 * y[self.w] ** 2 * c       # Eq. 24
        step = (went[self.copies] - y[self.copies]) / self.units
        self.worst = (np.max(np.abs(c), initial=0.0), np.max(np.abs(step), initial=0.0))
        self.c_prev, self.c = self.c, np.array(c)
        if self.method.callback is not None:
            self.method.callback(self.count, *self.worst)
        self.last = went
        return went, c, step

    def converged(self) -> bool:
        if self.method.stop == 'consistency':                     # Eqs. 26-27
            return (self.c_prev is not None and self.worst[0] <= self.method.tol
                    and np.max(np.abs(self.c - self.c_prev), initial=0.0) <= self.method.tol)
        return max(self.worst) <= self.method.tol

    def run(self) -> tuple[np.ndarray, int]:
        scheme = self.method.scheme
        try:
            done = (self.plain(scheme) if isinstance(scheme, PlainSweeps)
                    else self.anderson(scheme))
        except _Cap:
            done = False
        except _Failed as failure:
            if self.method.strict or self.last is None:
                raise RuntimeError(f'the method of multipliers failed: {failure}') from failure
            done = False
        if not done and self.method.strict:
            raise RuntimeError(f'the method of multipliers did not converge in {self.count} '
                               f'sweeps: max |c| {self.worst[0]:.1e}, copies\' step '
                               f'{self.worst[1]:.1e}')
        return (self.start if self.last is None else self.last), self.count

    def plain(self, scheme: PlainSweeps) -> bool:
        y, last = self.start, None
        while True:
            went, c, _ = self.at(y)
            if self.converged():
                return True
            if last is not None:                                  # Eq. 25
                w = y[self.w]
                went[self.w] = np.where(np.abs(c) > scheme.gamma * np.abs(last), scheme.beta * w, w)
            y, last = went, c

    def anderson(self, scheme: AndersonMixing) -> bool:
        from scipy.optimize import NoConvergence, anderson
        two_w2 = 2 * self.start[self.w] ** 2
        n = self.copies.size

        def point(z: np.ndarray) -> np.ndarray:
            y = self.start.copy()
            y[self.copies], y[self.v] = z[:n] * self.units, z[n:] * two_w2
            return y

        good: dict = {}   # the last good sweep: its point and its residual

        def F(z: np.ndarray) -> np.ndarray:
            _, c, step = self.at(point(z))
            good.update(z=np.array(z), residual=np.concatenate([step, c]))
            if self.converged():
                raise _Done
            return good['residual']

        z = np.concatenate([self.start[self.copies] / self.units, self.start[self.v] / two_w2])
        for _ in range(scheme.warmup):
            try:
                z = z + F(z)
            except _Done:
                return True
        restarts = 0
        while True:
            try:
                anderson(F, z, M=scheme.M, w0=scheme.w0, alpha=scheme.alpha,
                         f_tol=self.method.tol, maxiter=self.method.max_steps)
                return True
            except _Done:
                return True
            except NoConvergence:
                return False
            except _Failed:
                if restarts >= scheme.restarts or not good:
                    raise
                restarts += 1
                z = good['z'] + good['residual']     # a plain sweep from the last good point


class _Done(Exception):
    '''The last sweep met the stopping test: its point is the answer.'''


# ----------------------------------------------------------------- the inner loop

class InnerLoop(IterationDriver):
    '''
    ALC's inner loop (Tosserams, Etman & Rooda 2008, Section 5.2) answering the fixed point
    the preset nests the parts in: one step is one sweep, every part solved in turn, and the
    loop stops on Eq. 28, `|F^k - F^(k-1)| / (1 + |F^k|) < eps` (`eps` = the outer `tol` /
    100 in the paper), over `objective`, one of the unknowns: a lagged copy of the relaxed
    objective `F` (the parts' own objectives plus `phi`) that the problem holds as `F_hat = F`,
    so each sweep hands it the sweep's `F`. At least `min_sweeps` sweeps, so both `F`s are
    under the current weights and multipliers; at `max_steps` the last sweep is the answer.

    `anderson` > 0 accelerates the sweeps by Anderson mixing (type II, history `anderson`,
    mixing 1, regularised by `reg`) over the unknowns that are neither starts (`^start.y`,
    a stage's warm start the problem holds) nor `objective`, in units of their start's
    magnitude (at least `floor`); those others take the sweep's value. A sweep whose
    residual grew by more than `restart` times clears the history and is taken plainly, as
    is one that is not finite (dropped, from the last finite sweep); `warmup` plain sweeps go
    first. The answer is always a sweep's output, never an extrapolated point. `anderson` 0
    is plain Picard sweeps. `Steps` is the sweeps.
    '''

    family   = FixedPointIteration
    supports = (Steps,)
    computes = (Steps,)

    objective  : Any = None
    eps        : float = 1e-8
    min_sweeps : int   = 2
    max_steps  : int   = 300
    anderson   : int   = 5
    reg        : float = 1e-10
    restart    : float = 10.0
    warmup     : int   = 1
    floor      : float = 1e-6

    def solve(self, next_values: NextValues, data) -> tuple:
        unknowns = tuple(next_values.unknowns)
        if self.objective not in unknowns:
            raise ValueError(f'the inner loop stops on {self.objective}, which is not one of '
                             f'its unknowns')
        u0 = tuple(jnp.asarray(x) for x in data[Start])
        x0, unravel = ravel_pytree(u0)
        sizes = [int(jnp.size(x)) for x in u0]
        mixed = [p != self.objective and not isinstance(mint_of(p), StartMint) for p in unknowns]
        idx = np.flatnonzero(np.concatenate([np.full((n,), b) for n, b in zip(sizes, mixed)]))
        i_f = int(sum(sizes[:unknowns.index(self.objective)]))
        n, m = int(idx.size), max(self.anderson, 1)
        unit = jnp.maximum(jnp.abs(x0[idx]), self.floor)

        def sweep(x):
            g = next_values(*unravel(x))
            return ravel_pytree(tuple(jnp.asarray(b, dtype=a.dtype).reshape(a.shape)
                                      for a, b in zip(u0, g, strict=True)))[0]

        def body(state):
            x, k, _, dF, dG, f_prev, g_prev, count, good = state
            g = sweep(x)
            finite = jnp.all(jnp.isfinite(g))
            g = jnp.where(finite, g, good)
            rel = jnp.where(finite, jnp.abs(g[i_f] - x[i_f]) / (1.0 + jnp.abs(g[i_f])), jnp.inf)
            gz = g[idx] / unit
            f = jnp.where(finite, gz - x[idx] / unit, 0.0)
            grew = ((k > 0) & (jnp.linalg.norm(f) > self.restart * jnp.linalg.norm(f_prev))) | ~finite
            keep = (k > 0) & ~grew
            slot = k % m
            dF = jnp.where(keep, dF.at[slot].set(f - f_prev), jnp.where(grew, jnp.zeros_like(dF), dF))
            dG = jnp.where(keep, dG.at[slot].set(gz - g_prev), jnp.where(grew, jnp.zeros_like(dG), dG))
            count = jnp.where(keep, jnp.minimum(count + 1, m), jnp.where(grew, 0, count))
            M = dF @ dF.T
            lam = self.reg * jnp.maximum(jnp.max(jnp.diag(M)), 1e-300)
            gamma = jnp.linalg.solve(M + lam * jnp.eye(m), dF @ f)
            plain = (self.anderson == 0) | (k < self.warmup) | (count == 0)
            x_new = g.at[idx].set(jnp.where(plain, g[idx], (gz - dG.T @ gamma) * unit))
            return x_new, k + 1, rel.astype(float), dF, dG, f, gz, count, g

        def cond(state):
            _, k, rel, *_ = state
            return (k < self.max_steps) & ((k < self.min_sweeps) | (rel >= self.eps))

        init = (x0, jnp.asarray(0), jnp.asarray(jnp.inf), jnp.zeros((m, n)), jnp.zeros((m, n)),
                jnp.zeros(n), jnp.zeros(n), jnp.asarray(0), x0)
        _x, k, _rel, _dF, _dG, _f, _gz, _count, last = jax.lax.while_loop(cond, body, init)
        return (*unravel(last), k)


# ----------------------------------------------------------------- violation finals

class NotAConsistency(Violation):
    reason   : str
    error    = ValueError
    template = ('the method of multipliers answers ALC\'s consistency: equalities, each a '
                'consistency or moving one copy, beside the weights and the multipliers -- but '
                '{reason}')
