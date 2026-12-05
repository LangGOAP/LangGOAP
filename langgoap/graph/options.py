"""One options object for every ``GoapGraph`` on-ramp (issue #148).

:class:`GoapOptions` holds every option :class:`~langgoap.graph.builder.GoapGraph`
takes besides its actions.  ``GoapGraph``, ``create_goap_agent``,
``GoapSubgraph``, ``add_goap_subgraph`` and the DeepAgents bridges accept
it, and the same names as keyword sugar, and forward it along the one path
in this module, so an option added to ``GoapGraph`` reaches every on-ramp
and a misspelt one raises everywhere with the same message.
"""

from __future__ import annotations

import dataclasses
import random
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from langgraph.types import Checkpointer

    from langgoap.conditions import AsyncConditionResolver, ConditionResolver
    from langgoap.goals import GoalSpec, MultiGoal
    from langgoap.guards import ActionGuard, AsyncActionGuard
    from langgoap.history import StoreExecutionHistory
    from langgoap.planner.strategy import PlanningStrategy
    from langgoap.planner.transitions import TransitionModel
    from langgoap.sensors import AsyncSensor, Sensor
    from langgoap.stuck import StuckHandler
    from langgoap.termination import TerminationPolicy
    from langgoap.tracing import PlanningTracer

__all__ = [
    "COMPILE_OPTIONS",
    "GoapOptions",
    "OPTION_NAMES",
    "split_options",
]

#: Keyword arguments that :meth:`GoapGraph.compile` accepts.
COMPILE_OPTIONS: frozenset[str] = frozenset(
    {"checkpointer", "store", "interrupt_before", "interrupt_after"}
)


@dataclass(frozen=True, kw_only=True)
class GoapOptions:
    """Every :class:`~langgoap.graph.builder.GoapGraph` option, in one value.

    Build it once and hand it to any on-ramp::

        options = GoapOptions(tracer=tracer, max_actions=20, effect_mode="merged")
        graph = GoapGraph(actions, options=options)
        agent = create_goap_agent(tools, goal, actions=overrides, options=options)

    Keywords given next to ``options`` override it when they differ from
    their default, on every on-ramp alike: a keyword passed *at* its default
    cannot be told apart from one not passed, so it leaves ``options`` as is.
    :meth:`replace` returns a copy with some fields changed.  See
    :class:`~langgoap.graph.builder.GoapGraph` for what each option does;
    ``effect_mode`` is its ``effect_mode`` (formerly ``effects``, still
    accepted with a ``DeprecationWarning``).

    ``checkpointer`` is the thread API's (``start`` / ``notify`` /
    ``resume``).  ``create_goap_agent`` also compiles its agent with it
    when no compile ``checkpointer=`` is given; ``GoapGraph.compile()``
    takes its own, and a subgraph uses its parent graph's.
    """

    strategy: PlanningStrategy | None = None
    tracer: PlanningTracer | None = None
    history: StoreExecutionHistory | None = None
    sensors: (
        Sequence[Sensor | AsyncSensor | Callable[[dict[str, Any]], dict[str, Any]]]
        | None
    ) = None
    guards: list[ActionGuard | AsyncActionGuard] | None = None
    resolvers: list[ConditionResolver | AsyncConditionResolver] | None = None
    record_expansions: bool = False
    transition_model: TransitionModel | None = None
    rng: random.Random | None = None
    stuck_handlers: list[StuckHandler] | None = None
    max_stuck_iterations: int = 3
    termination_policies: list[TerminationPolicy] | None = None
    executor: Literal["sequential", "parallel"] = "sequential"
    history_state: Literal["full", "delta", "planning"] = "full"
    goal: GoalSpec | MultiGoal | Mapping[str, Any] | None = None
    effect_mode: Literal["declared", "merged", "observed"] = "declared"
    always_observe: Iterable[str] = field(default=())
    max_actions: int | None = None
    checkpointer: Checkpointer | None = None
    on_stop: Callable[..., Any] | None = None
    strict_contracts: bool = False
    strict_costs: bool = False

    def replace(self, **changes: Any) -> GoapOptions:
        """A copy with ``changes`` applied; an unknown name raises ``TypeError``."""
        _check_names("GoapOptions.replace", changes)
        return dataclasses.replace(self, **changes)

    def as_kwargs(self) -> dict[str, Any]:
        """The options as ``GoapGraph`` keyword arguments."""
        return {f.name: getattr(self, f.name) for f in fields(self)}

    def merged(self, explicit: Mapping[str, Any]) -> GoapOptions:
        """Apply the ``explicit`` keywords that differ from their default."""
        changes = {
            name: value
            for name, value in explicit.items()
            if not _is_default(name, value)
        }
        return self.replace(**changes) if changes else self


#: The names :class:`GoapOptions` accepts.
OPTION_NAMES: frozenset[str] = frozenset(f.name for f in fields(GoapOptions))

_DEFAULTS: dict[str, Any] = {
    f.name: (f.default if f.default is not dataclasses.MISSING else None)
    for f in fields(GoapOptions)
}


def _is_default(name: str, value: Any) -> bool:
    default = _DEFAULTS[name]
    if default is None:
        return value is None
    if isinstance(default, tuple) and isinstance(value, (list, tuple)):
        return tuple(value) == default  # always_observe=[] is the default too
    return bool(value == default)


def _unknown_message(func_name: str, name: str, *, compile_ok: bool) -> str:
    known = sorted(OPTION_NAMES | (COMPILE_OPTIONS if compile_ok else frozenset()))
    return (
        f"{func_name}() got an unexpected keyword argument {name!r}. "
        f"GoapOptions fields{' and compile options' if compile_ok else ''} are: "
        f"{', '.join(known)}."
    )


def _check_names(func_name: str, names: Iterable[str]) -> None:
    for name in sorted(names):
        if name not in OPTION_NAMES:
            raise TypeError(_unknown_message(func_name, name, compile_ok=False))


def split_options(
    func_name: str,
    options: GoapOptions | None,
    kwargs: Mapping[str, Any],
    *,
    compile_ok: bool = False,
    stacklevel: int = 2,
) -> tuple[GoapOptions, dict[str, Any]]:
    """The one forwarding path: ``(graph options, compile options)``.

    ``kwargs`` may carry any :class:`GoapOptions` field (overriding
    ``options``) and, when ``compile_ok``, :meth:`GoapGraph.compile` options.
    ``checkpointer`` is both: given as a keyword to an on-ramp that compiles,
    it is the compile checkpointer.  Anything else raises ``TypeError``
    naming what is accepted.  ``stacklevel`` locates the user's call for
    the deprecation warning, as seen from the caller of this function
    (``2``: its caller).
    """
    if options is not None and not isinstance(options, GoapOptions):
        raise TypeError(
            f"{func_name}(options=...) takes a GoapOptions, got "
            f"{type(options).__name__}"
        )
    kwargs = _effects_alias(func_name, kwargs, stacklevel + 2)
    graph_kwargs: dict[str, Any] = {}
    compile_kwargs: dict[str, Any] = {}
    for name in sorted(kwargs):
        if compile_ok and name in COMPILE_OPTIONS:
            compile_kwargs[name] = kwargs[name]
        elif name in OPTION_NAMES:
            graph_kwargs[name] = kwargs[name]
        else:
            raise TypeError(_unknown_message(func_name, name, compile_ok=compile_ok))
    # The same rule as GoapGraph(options=..., **keywords): see GoapOptions.
    resolved = (options or GoapOptions()).merged(graph_kwargs)
    return resolved, compile_kwargs


def _effects_alias(
    func_name: str, kwargs: Mapping[str, Any], stacklevel: int
) -> Mapping[str, Any]:
    """Map the deprecated ``effects=`` mode keyword to ``effect_mode``."""
    if "effects" not in kwargs:
        return kwargs
    if "effect_mode" in kwargs:
        raise TypeError(
            f"{func_name}() got both effects= and effect_mode=; effects= is the "
            "deprecated name of effect_mode="
        )
    warnings.warn(
        f"{func_name}(effects=...) is deprecated; use effect_mode=... (#148).",
        DeprecationWarning,
        stacklevel=stacklevel,
    )
    rest = {k: v for k, v in kwargs.items() if k != "effects"}
    rest["effect_mode"] = kwargs["effects"]
    return rest
