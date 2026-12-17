"""What the port's drivers answer, as cottax driver families: the kind of problem each
accepts, the data each requires and what it may optionally take or report. The algorithms
are in `drivers.py`, each a `DriverImplementation` serving one of these.

A family is a class, never built; a driver is the family with a place per role it holds,
chosen where a problem is driven (`SURFACE.assign(problem, family, optional=...)`). A role
it holds is one it reads or reports at; a backend serves the family, and `supports` what of
its optional roles it can.

The port's root finds, fixed points and the optimisation reuse cottax's own families where
a cottax backend runs them (`cx.RootFinding` and `cx.FixedPointIteration`: cottax's
`Newton` and `Picard`, and the port's `SweepDriver`), and are the port's own where only a
port backend reports what the port asks (`Converged`, `Status`).
"""

import dataclasses

from cottax.core.conditional import (
    DriverFamily,
    PerCondition,
    PerUnknown,
    Side,
    Start,
    Steps,
)
from cottax.core.frozen import OrderedMap
import cottax.assemblies.jax as cx
from cottax.relational import is_equalities, is_multi_objective, is_optimise, is_root_find

from functional_process.cottax.architectures import mints

__all__ = [
    "Bracket",
    "BracketedRootFinding",
    "Converged",
    "CurveLhs",
    "CurveRhs",
    "CurveX",
    "IntersectRootFinding",
    "PortMinimisation",
    "PortRootFinding",
    "ROLE_PLACES",
    "SURFACE",
    "Start",
    "Status",
    "Steps",
    "is_one_or_summed",
    "is_single_unknown_root_find",
]


class Converged(PerCondition):
    """Reported: whether the driver's own convergence test passed."""

    side = Side.OUT


class Status(PerCondition):
    """Reported: the driver's own exit code (each driver's codes are its own)."""

    side = Side.OUT


class Bracket(PerUnknown):
    """A first guess of an interval holding the unknown's root, `(lower, upper)`: where
    a bracketing driver looks first, not a wall. Changes the path, not the answer."""

    side = Side.IN


class CurveX(PerUnknown):
    """The x samples of the two curves whose crossing the unknown is."""

    side = Side.IN


class CurveLhs(PerUnknown):
    """The left curve's values at `CurveX`."""

    side = Side.IN


class CurveRhs(PerUnknown):
    """The right curve's values at `CurveX`."""

    side = Side.IN


ROLE_PLACES = cx.absolute.role_places | cx.RolePlaces(
    OrderedMap((
        (Converged, mints.Converged()),
        (Status, mints.Status()),
        (Bracket, mints.Bracket()),
        (CurveX, mints.CurveX()),
        (CurveLhs, mints.CurveLhs()),
        (CurveRhs, mints.CurveRhs()),
    ))
)
"""Where every role a port family takes or reports goes: the shipped surface's rules
(`Start`, `Steps`, ...) and one per port role, at `^<role>` as before cottax asked a rule."""

SURFACE = dataclasses.replace(cx.absolute, role_places=ROLE_PLACES)
"""`cx.absolute` placing the port's roles too: `SURFACE.assign(problem, family, optional=...)`."""


def is_single_unknown_root_find(condition) -> bool:
    """`is_root_find`, and exactly one unknown -- what a bracketed root find answers.
    Whether that unknown is a scalar is a fact about its value, not the condition, and is
    checked at the call.
    """
    return is_root_find(condition) and len(condition.unknowns) == 1


class PortRootFinding(DriverFamily):
    """Equalities from a `Start`, reporting any of `Steps`, `Converged`, `Status`."""

    accepts = staticmethod(is_equalities)
    requires, optional = (Start,), (Steps, Converged, Status)


def is_one_or_summed(condition) -> bool:
    """One objective, or several: what `PortMinimisation` answers, several read as their
    sum."""
    return is_optimise(condition) or is_multi_objective(condition)


class PortMinimisation(DriverFamily):
    """One objective, with or without relations, from a `Start`, reporting any of
    `Steps`, `Converged`, `Status`. Several objectives -- what `Combine` leaves of a
    problem and its parts' objectives, e.g. COE and ALC's penalty -- are minimised as
    their sum, in the condition's order (`reading.Gaps`), with no node of the graph
    folding them: so the distributed cases keep the graphs they had on cottax af5a701.
    cottax's own route is `Scalarise`, a fold node in the graph."""

    accepts = staticmethod(is_one_or_summed)
    requires, optional = (Start,), (Steps, Converged, Status)


class BracketedRootFinding(DriverFamily):
    """A single-unknown root find answered by bracketing, from a `Start` and, if placed, a
    `Bracket`; reporting any of `Steps`, `Converged`, `Status`."""

    accepts = staticmethod(is_single_unknown_root_find)
    requires, optional = (Start,), (Bracket, Steps, Converged, Status)


class IntersectRootFinding(DriverFamily):
    """A root find that is the crossing of two sampled curves, taking the samples."""

    accepts = staticmethod(is_root_find)
    requires = (Start, CurveX, CurveLhs, CurveRhs)
