"""Give an action's ``execute`` LangGraph's runtime or config (issue #144).

An ``execute`` / ``aexecute`` may declare, after ``world_state``, a
``runtime`` parameter (LangGraph's :class:`~langgraph.runtime.Runtime`:
store, context, stream writer) and/or a ``config`` parameter
(``RunnableConfig``).  They are found the way LangGraph finds them on
nodes: by name, or by annotation.  One-argument actions are called as
before.  Outside a graph run (a node called directly) both are ``None``.
"""

from __future__ import annotations

import inspect
from functools import lru_cache
from typing import Any, Callable, get_origin

from langchain_core.runnables import RunnableConfig
from langgraph.config import get_config
from langgraph.runtime import Runtime, get_runtime

_RUNTIME, _CONFIG = "runtime", "config"


def _kind(parameter: inspect.Parameter) -> str | None:
    annotation = parameter.annotation
    if isinstance(annotation, str):  # postponed annotations
        text = annotation.replace(" ", "")
        if text == "Runtime" or text.startswith("Runtime["):
            return _RUNTIME
        if text == "RunnableConfig":
            return _CONFIG
    else:
        if annotation is Runtime or get_origin(annotation) is Runtime:
            return _RUNTIME
        if annotation is RunnableConfig:
            return _CONFIG
    if parameter.name == "runtime":
        return _RUNTIME
    if parameter.name == "config":
        return _CONFIG
    return None


@lru_cache(maxsize=2048)
def _wanted(func: Callable[..., Any]) -> tuple[tuple[str, str], ...]:
    """``(parameter name, kind)`` for each injectable parameter of *func*."""
    try:
        parameters = list(inspect.signature(func).parameters.values())
    except (TypeError, ValueError):  # builtins, some C callables
        return ()
    wanted = []
    for parameter in parameters[1:]:  # the first is the world state
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            continue
        kind = _kind(parameter)
        if kind is not None:
            wanted.append((parameter.name, kind))
    return tuple(wanted)


def _value(kind: str) -> Any:
    try:
        return get_runtime() if kind == _RUNTIME else get_config()
    except RuntimeError:  # not inside a graph run
        return None


def injections_for(func: Callable[..., Any]) -> dict[str, Any]:
    """The keyword arguments *func* asks for, read from the current run."""
    try:
        wanted = _wanted(func)
    except TypeError:  # unhashable callable: no cache
        wanted = _wanted.__wrapped__(func)
    return {name: _value(kind) for name, kind in wanted}


def call_with_injections(func: Callable[..., Any], world_state: dict[str, Any]) -> Any:
    """``func(world_state, **what it asks for)``."""
    return func(world_state, **injections_for(func))
