"""Run a step of a node once per node execution, across replays (issue #141).

LangGraph re-runs a node from the top when a run resumes after an
``interrupt()`` or a crash.  A LangGraph ``@task`` called inside the node
records its result in the checkpoint as soon as it returns, and a replay
gets that result back without running the function again.  The executor
wraps its side-effecting steps (guards and ``on_action_start``, the intent,
``execute``) in :func:`run_once` / :func:`arun_once`.

Task results go through the checkpointer's serializer, so each step returns
plain data.  Outside a graph run (a node called directly in a unit test)
there is nothing to replay and the function is called as is.  Tasks are
matched to their recorded results by the order they are called in, so the
steps of one node execution must always be called in the same order and
never concurrently.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, TypeVar, cast

# The keys LangGraph puts in a running task's config so that ``@task`` calls
# made inside it are scheduled and recorded, and that hold its checkpointer.
# Internal to LangGraph 1.x
# (pinned ``<2``); used only to tell "inside a graph run" from "called
# directly", never to change what LangGraph does.
from langgraph._internal._constants import CONFIG_KEY_CALL, CONFIG_KEY_CHECKPOINTER
from langgraph.config import get_config
from langgraph.func import task

T = TypeVar("T")


def in_graph_run() -> bool:
    """``True`` inside a checkpointed LangGraph run that can record ``@task`` calls.

    Without a checkpointer nothing survives to be replayed (an interrupt
    needs one, and so does resuming after a crash), so recording would only
    cost time.
    """
    try:
        config = get_config()
    except RuntimeError:
        return False
    configurable = config.get("configurable") or {}
    # ``checkpointer=False`` (a subgraph that opts out) means none, too.
    return CONFIG_KEY_CALL in configurable and bool(
        configurable.get(CONFIG_KEY_CHECKPOINTER)
    )


def run_once(name: str, func: Callable[..., T], *args: Any) -> T:
    """``func(*args)``, recorded as task *name*: a replay reuses the result."""
    if not in_graph_run():
        return func(*args)
    return task(name=name)(func)(*args).result()


async def arun_once(name: str, func: Callable[..., Awaitable[T]], *args: Any) -> T:
    """Async :func:`run_once`; *func* is a coroutine function."""
    if not in_graph_run():
        return await func(*args)
    wrapped: Any = task(name=name)(cast(Callable[..., Any], func))
    return cast(T, await wrapped(*args))
