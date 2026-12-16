"""A configuration's problem as a model: its machine, the constraints and merit its
problem names, and at `TOP` the optimisation (or the root find) over them. Nothing is
chosen here: the configuration names every declaration.
"""

import cottax.assemblies.jax as cx
from cottax.core import ConditionalNode
from cottax.relational.mints import Lower, Upper

from functional_process.configurations import Configuration, Optimisation
from functional_process.cottax.models.constraints import held

TOP = cx.absolute.node(cx.N["Opt"])
"""Where the problem is bound: the optimisation, or the root find."""


def problem_model(configuration: Configuration):
    """`configuration` as one model: the machine, each constraint and the merit at its
    own slot, and the problem at `TOP`."""
    problem = configuration.problem
    if isinstance(problem, Optimisation):
        constraints = (*problem.equalities, *problem.inequalities)
        requirements = tuple(
            cx.absolute.requirement(held(c), cx.Eq if c in problem.equalities else cx.Le)
            for c in constraints
        )
        merit = problem.minimise or problem.maximise
        sense = "minimise" if problem.minimise is not None else "maximise"
        slots = {"merit": merit}
        top = cx.absolute.optimise(
            design=problem.design,
            subject_to=requirements,
            **{sense: merit.function_outputs[0]},
        )
    else:
        constraints = (*problem.equalities, *problem.evaluated)
        slots = {}
        top = cx.absolute.satisfy(
            design=problem.design,
            subject_to=[
                cx.absolute.requirement(held(c), cx.Eq) for c in problem.equalities
            ],
        )
    bodies = {held(c).segments[-1].name: c for c in constraints}
    return cx.absolute.declare(configuration.machine, bodies | slots | {"Opt": top})


# WORKAROUND (old pair): `distributed_model`, `_bound` and `bound_values` backported
# from PROCESS 80c9251a (cottax da-tower), verbatim but for the top (below), so the paper's distributed
# architectures can be stated from it on PROCESS 5ec58dbf + cottax af5a701. Delete this
# copy on fast-forwarding: 80c9251a has it.
def distributed_model(configuration: Configuration):
    """`configuration` stated for a distributed architecture: the machine, each
    constraint body and the merit as in `problem_model`, and nothing combined -- each
    constraint a requirement of its own at `require.<c>`, each design variable's bounds one
    at `bounds.<its name>`, the merit minimised at `min_merit`, and at `TOP` a bare top over
    the design, relating nothing until an architecture places the requirements. The
    monolithic architectures start from `problem_model`; a distributed preset assigns these
    to its parts. The bounds read `^lower.<x>` and `^upper.<x>`, valued from the
    configuration's design (`bound_values`)."""
    problem = configuration.problem
    if not isinstance(problem, Optimisation):
        raise TypeError("a distributed architecture distributes an optimisation")
    constraints = (*problem.equalities, *problem.inequalities)
    requirements = {
        held(c).segments[-1].name: cx.absolute.requirement(
            held(c), cx.Eq if c in problem.equalities else cx.Le)
        for c in constraints
    }
    bounds = {x.segments[-1].name: _bound(x) for x in problem.design}
    merit = problem.minimise or problem.maximise
    sense = "minimise" if problem.minimise is not None else "maximise"
    bodies = {held(c).segments[-1].name: c for c in constraints}
    return cx.absolute.declare(configuration.machine, bodies | {
        "merit": merit,
        "require": requirements,
        "bounds": bounds,
        "min_merit": cx.absolute.optimise(design=(), **{sense: merit.function_outputs[0]}),
        # WORKAROUND (old pair): no bare top at `Opt`: cottax af5a701 refuses a condition
        # relating nothing. An architecture lands its problems on names of its own.
    })


def _bound(x):
    """`lo <= x <= hi` as a requirement of its own, reading `^lower.x` and `^upper.x`."""
    lo, hi = Lower()(x), Upper()(x)
    return ConditionalNode(cx.RelationalCondition(
        (cx.Relation(lo, x, cx.Le), cx.Relation(x, hi, cx.Le)), (), (), (lo, hi)))


def bound_values(configuration: Configuration) -> dict:
    """`{^lower.x: lo, ^upper.x: hi}` over the design: what `distributed_model`'s bounds
    read."""
    out = {}
    for x, (lo, hi) in configuration.problem.design.items():
        out[Lower()(x)], out[Upper()(x)] = float(lo), float(hi)
    return out


__all__ = ["TOP", "problem_model", "distributed_model", "bound_values"]
