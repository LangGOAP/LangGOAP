"""Three-valued condition logic for runtime GOAP precondition resolution.

Implements the Orient phase of the OODA loop: after sensors update the
world-state, condition resolvers fill in values that cannot be directly
observed — they must be *inferred* (e.g. by asking an LLM whether a
prerequisite is true given the current context).

Three values are possible for any condition key:

* :attr:`ConditionStatus.TRUE` — the condition is satisfied; the resolved
  value ``True`` is written into world_state so the A* planner can use it.
* :attr:`ConditionStatus.FALSE` — the condition is known to be unsatisfied;
  ``False`` is written into world_state so precondition checks fail cleanly.
* :attr:`ConditionStatus.UNKNOWN` — the resolver cannot determine the value;
  the key is left absent from world_state, which causes the A* planner to
  treat actions that require it as unreachable (safe degradation).

A resolver that raises is logged and the next resolver is tried; if none
answers, the key stays unknown.  An async-only resolver (``aresolve``
without ``resolve``, or a :class:`FunctionalConditionResolver` around a
coroutine function) runs only under the async driver: the sync path
(``invoke``, ``start``, ``notify``, ``resume``) raises ``TypeError`` rather
than plan from facts the resolver never supplied.

Usage::

    from langgoap.conditions import FunctionalConditionResolver, resolve_conditions

    resolver = FunctionalConditionResolver(
        "check_ready",
        lambda key, ws: ConditionStatus.TRUE if ws.get("loaded") else ConditionStatus.UNKNOWN,
    )
    updated_ws = resolve_conditions([resolver], ["ready"], world_state)
"""

from __future__ import annotations

import asyncio
import inspect
import logging
from typing import Any, Callable, Protocol, runtime_checkable

from langgoap._worker import run_in_worker

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Status enum
# ---------------------------------------------------------------------------


class ConditionStatus(str):
    """Three-valued truth value for runtime condition resolution.

    Subclasses ``str`` (not ``enum.Enum``) for JSON-serialisation
    compatibility and direct use as a dict key.  Use the module-level
    constants :data:`TRUE`, :data:`FALSE`, and :data:`UNKNOWN` instead of
    constructing instances directly.
    """

    TRUE: ConditionStatus
    FALSE: ConditionStatus
    UNKNOWN: ConditionStatus

    def __repr__(self) -> str:
        return f"ConditionStatus.{self.upper()}"

    def __bool__(self) -> bool:
        return self == ConditionStatus.TRUE


ConditionStatus.TRUE = ConditionStatus("true")
ConditionStatus.FALSE = ConditionStatus("false")
ConditionStatus.UNKNOWN = ConditionStatus("unknown")


def _to_status(value: Any) -> ConditionStatus:
    """Coerce a raw resolver return value to a :class:`ConditionStatus`."""
    if isinstance(value, ConditionStatus):
        return value
    if value is None:
        return ConditionStatus.UNKNOWN
    if isinstance(value, bool):
        return ConditionStatus.TRUE if value else ConditionStatus.FALSE
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in ("true", "yes", "1"):
            return ConditionStatus.TRUE
        if norm in ("false", "no", "0"):
            return ConditionStatus.FALSE
    return ConditionStatus.UNKNOWN


# ---------------------------------------------------------------------------
# Protocols
# ---------------------------------------------------------------------------


@runtime_checkable
class ConditionResolver(Protocol):
    """Synchronous condition resolver — duck-typed protocol."""

    @property
    def name(self) -> str:
        """Human-readable resolver name."""
        ...  # pragma: no cover

    def resolve(self, key: str, world_state: dict[str, Any]) -> ConditionStatus:
        """Return the truth value of *key* given the current *world_state*."""
        ...  # pragma: no cover


@runtime_checkable
class AsyncConditionResolver(Protocol):
    """Asynchronous condition resolver — duck-typed protocol."""

    @property
    def name(self) -> str:
        """Human-readable resolver name."""
        ...  # pragma: no cover

    async def aresolve(self, key: str, world_state: dict[str, Any]) -> ConditionStatus:
        """Async version of :meth:`ConditionResolver.resolve`."""
        ...  # pragma: no cover


# ---------------------------------------------------------------------------
# Concrete resolvers
# ---------------------------------------------------------------------------


class FunctionalConditionResolver:
    """Wrap a plain callable into a :class:`ConditionResolver`.

    The callable receives ``(key, world_state)`` and may return a
    :class:`ConditionStatus`, a plain ``bool``, or ``None`` (which maps
    to :attr:`ConditionStatus.UNKNOWN`).  Coroutine callables are also
    supported — they are awaitable via :meth:`aresolve` — but such a
    resolver is async-only: the sync driver refuses it with ``TypeError``.

    Args:
        name: Human-readable resolver name.
        fn:   ``(key: str, world_state: dict) -> ConditionStatus | bool | None``
              A sync or async callable.

    Example::

        FunctionalConditionResolver(
            "stock_check",
            lambda key, ws: ConditionStatus.TRUE if ws.get("stock", 0) > 0
                            else ConditionStatus.FALSE,
        )
    """

    def __init__(
        self,
        name: str,
        fn: Callable[[str, dict[str, Any]], Any],
    ) -> None:
        self._name = name
        self._fn = fn
        self._async_only = inspect.iscoroutinefunction(fn)

    @property
    def name(self) -> str:
        return self._name

    def resolve(self, key: str, world_state: dict[str, Any]) -> ConditionStatus:
        result = self._fn(key, world_state)
        if asyncio.iscoroutine(result):
            # Close the unawaited coroutine to avoid a ResourceWarning before
            # raising — the coroutine will never be awaited from this path.
            result.close()
            raise _AsyncOnlyResolverError(
                f"FunctionalConditionResolver {self._name!r}: the wrapped "
                "callable returned a coroutine but resolve() is synchronous. "
                "Either pass a sync callable or call aresolve() instead."
            )
        return _to_status(result)

    async def aresolve(self, key: str, world_state: dict[str, Any]) -> ConditionStatus:
        result = self._fn(key, world_state)
        if asyncio.iscoroutine(result):
            return _to_status(await result)
        return _to_status(result)


class PromptConditionResolver:
    """Resolve a condition key by querying an LLM.

    Uses LangChain's ``BaseChatModel.with_structured_output`` to obtain a
    structured ``TRUE / FALSE / UNKNOWN`` answer from the model.  The
    model is given the condition key and the current world-state as context.

    Args:
        llm: Any LangChain ``BaseChatModel`` (ChatOpenAI, ChatAnthropic, …).
        prompt_template: Optional f-string template.  Available variables:
            ``{key}`` — the condition key being resolved;
            ``{world_state}`` — the current world state dict as a string.
            Defaults to a concise diagnostic prompt.
        timeout_s: Per-call timeout in seconds (default 30).

    Example::

        from langchain_openai import ChatOpenAI
        from langgoap.conditions import PromptConditionResolver

        resolver = PromptConditionResolver(ChatOpenAI(model="gpt-4o-mini"))
        status = resolver.resolve("has_permission", {"user_role": "admin"})
    """

    _DEFAULT_PROMPT = (
        "You are a planning assistant. Determine whether the following condition "
        "is TRUE, FALSE, or UNKNOWN given the current world state.\n\n"
        "Condition key: {key}\n"
        "World state: {world_state}\n\n"
        "Respond with exactly one of: true, false, unknown."
    )

    def __init__(
        self,
        llm: Any,
        *,
        prompt_template: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self._llm = llm
        self._prompt = prompt_template or self._DEFAULT_PROMPT
        self._timeout_s = timeout_s
        self._chain: Any | None = None

    @property
    def name(self) -> str:
        return "PromptConditionResolver"

    def _get_chain(self) -> Any:
        if self._chain is None:
            from pydantic import BaseModel

            class _Answer(BaseModel):
                status: str
                reasoning: str = ""

            self._chain = self._llm.with_structured_output(_Answer)
        return self._chain

    def _build_prompt(self, key: str, world_state: dict[str, Any]) -> str:
        return self._prompt.format(key=key, world_state=str(world_state))

    def resolve(self, key: str, world_state: dict[str, Any]) -> ConditionStatus:
        """Synchronously query the LLM and return a :class:`ConditionStatus`."""
        try:
            from langchain_core.messages import HumanMessage

            chain = self._get_chain()
            response = chain.invoke(
                [HumanMessage(content=self._build_prompt(key, world_state))],
            )
            return _to_status(response.status)
        except Exception as exc:
            logger.warning(
                "PromptConditionResolver failed for key %r: %s — returning UNKNOWN",
                key,
                exc,
            )
            return ConditionStatus.UNKNOWN

    async def aresolve(self, key: str, world_state: dict[str, Any]) -> ConditionStatus:
        """Async LLM query."""
        try:
            from langchain_core.messages import HumanMessage

            chain = self._get_chain()
            response = await chain.ainvoke(
                [HumanMessage(content=self._build_prompt(key, world_state))],
            )
            return _to_status(response.status)
        except Exception as exc:
            logger.warning(
                "PromptConditionResolver.aresolve failed for key %r: %s — UNKNOWN",
                key,
                exc,
            )
            return ConditionStatus.UNKNOWN


# ---------------------------------------------------------------------------
# Runner helpers
# ---------------------------------------------------------------------------


class _AsyncOnlyResolverError(TypeError):
    """A resolver can only answer asynchronously.

    Unlike other resolver errors this one is not swallowed: it means the
    graph is wired for the async driver, not that the resolver failed.
    """


def _async_only_message(name: str) -> str:
    return (
        f"Resolver {name!r} is async-only (it has aresolve but no usable "
        f"resolve) and cannot run on the sync path. Use GoapGraph.ainvoke / "
        f"astart, or give the resolver a sync resolve method."
    )


def _sync_resolve(
    resolver: ConditionResolver | AsyncConditionResolver,
) -> Callable[[str, dict[str, Any]], Any]:
    """Return *resolver*'s sync ``resolve``, refusing an async-only one."""
    resolve = getattr(resolver, "resolve", None)
    if resolve is None and getattr(resolver, "aresolve", None) is None:
        raise TypeError(_neither_message(resolver.name))
    if (
        resolve is None
        or inspect.iscoroutinefunction(resolve)
        or getattr(resolver, "_async_only", False)
    ):
        raise _AsyncOnlyResolverError(_async_only_message(resolver.name))
    return resolve


def _neither_message(name: str) -> str:
    return f"Resolver {name!r} has neither resolve nor aresolve."


def resolve_conditions(
    resolvers: list[ConditionResolver | AsyncConditionResolver],
    keys: list[str],
    world_state: dict[str, Any],
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run all resolvers against *keys* and return an updated world-state copy.

    Keys already present in *world_state* are skipped unless *overwrite* is
    ``True``.  :attr:`~ConditionStatus.TRUE` writes ``True``,
    :attr:`~ConditionStatus.FALSE` writes ``False``, and
    :attr:`~ConditionStatus.UNKNOWN` leaves the key absent.

    Args:
        resolvers: Registered condition resolvers.
        keys:      Condition keys to evaluate (typically from goal + action
                   preconditions).
        world_state: Current world state (not mutated; a copy is returned).
        overwrite:   Re-evaluate even when the key is already set (default
                     ``False``).

    Returns:
        Updated world-state dict with resolved TRUE/FALSE keys merged in.

    Raises:
        TypeError: A resolver can only answer asynchronously.  Raised before
            any resolver runs when it is known up front (no ``resolve``, or
            a :class:`FunctionalConditionResolver` around a coroutine
            function), and as soon as a ``resolve`` returns a coroutine
            otherwise.  Skipping it would let the sync driver plan without
            facts the async driver resolves.
    """
    # Bind up front: refuses an async-only resolver before any resolver runs.
    bound = [(resolver, _sync_resolve(resolver)) for resolver in resolvers]
    updated = dict(world_state)
    for key in keys:
        if not overwrite and key in updated:
            continue
        resolved = False
        for resolver, resolve in bound:
            try:
                status = resolve(key, updated)
                if asyncio.iscoroutine(status):
                    status.close()
                    raise _AsyncOnlyResolverError(_async_only_message(resolver.name))
                if status == ConditionStatus.TRUE:
                    updated[key] = True
                    resolved = True
                    break
                if status == ConditionStatus.FALSE:
                    updated[key] = False
                    resolved = True
                    break
                # UNKNOWN: try next resolver
            except _AsyncOnlyResolverError:
                raise
            except Exception as exc:
                logger.warning(
                    "Resolver %r raised for key %r: %s", resolver.name, key, exc
                )
        if not resolved and key not in updated:
            logger.debug(
                "All resolvers returned UNKNOWN for key %r — leaving absent", key
            )
    return updated


async def aresolve_conditions(
    resolvers: list[ConditionResolver | AsyncConditionResolver],
    keys: list[str],
    world_state: dict[str, Any],
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Async variant of :func:`resolve_conditions`.

    Uses ``aresolve`` when available, falls back to ``resolve`` in a thread
    executor for sync-only resolvers.

    Raises:
        TypeError: A resolver has neither ``aresolve`` nor ``resolve``.
    """
    for resolver in resolvers:
        if (
            getattr(resolver, "aresolve", None) is None
            and getattr(resolver, "resolve", None) is None
        ):
            raise TypeError(_neither_message(resolver.name))
    updated = dict(world_state)

    for key in keys:
        if not overwrite and key in updated:
            continue
        resolved = False
        for resolver in resolvers:
            try:
                aresolve = getattr(resolver, "aresolve", None)
                if aresolve is not None:
                    status = await aresolve(key, updated)
                else:
                    status = await run_in_worker(
                        getattr(resolver, "resolve"), key, updated
                    )
                if status == ConditionStatus.TRUE:
                    updated[key] = True
                    resolved = True
                    break
                if status == ConditionStatus.FALSE:
                    updated[key] = False
                    resolved = True
                    break
            except Exception as exc:
                logger.warning(
                    "Resolver %r raised for key %r: %s", resolver.name, key, exc
                )
        if not resolved and key not in updated:
            logger.debug(
                "All resolvers returned UNKNOWN for key %r — leaving absent", key
            )
    return updated


__all__ = [
    "AsyncConditionResolver",
    "ConditionResolver",
    "ConditionStatus",
    "FunctionalConditionResolver",
    "PromptConditionResolver",
    "aresolve_conditions",
    "resolve_conditions",
]
