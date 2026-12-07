"""LangChain callback adapters for LangGOAP cost / token accounting.

The :class:`~langgoap.termination.MaxCostPolicy`,
:class:`~langgoap.termination.MaxTokensPolicy`, and
:class:`~langgoap.termination.MaxLLMCallsPolicy` policies read three
keys off ``world_state``:

- ``total_cost_usd`` — running USD cost across LLM calls
- ``total_tokens`` — running total of input + output tokens
- ``llm_call_count`` — running count of LLM invocations

This module provides :class:`CostAccumulator`, a
``BaseCallbackHandler`` that populates those keys automatically when
attached to a LangChain LLM client.  Drop it on a ``ChatOpenAI`` /
``ChatAnthropic`` / etc., bind the handler to the same dict you pass
as ``world_state``, and the termination policies see real numbers
without any further wiring.

It also splits the totals by the *role* of each call (issue #167) under
``world_state["llm_calls_by_role"]``: ``perception`` (reading the world),
``language`` (writing for people) and ``decision`` (choosing what to do).
A planner should make no decision calls; the split makes that measurable.
"""

from __future__ import annotations

import logging
import threading
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Mapping
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler

logger = logging.getLogger(__name__)

#: The ``world_state`` key :class:`CostAccumulator` writes per-role totals to.
LLM_CALLS_BY_ROLE_KEY = "llm_calls_by_role"
#: The ``ActionSpec.metadata`` / run-config ``metadata`` key naming a role.
LLM_ROLE_METADATA_KEY = "llm_role"
#: The role of a call nothing attributed.
UNATTRIBUTED_ROLE = "unattributed"

_ROLE: ContextVar[str | None] = ContextVar("langgoap_llm_role", default=None)


@contextmanager
def llm_role(role: str | None) -> Iterator[None]:
    """Attribute the model calls made inside the block to *role*.

    The executor enters it with an action's ``metadata["llm_role"]`` while
    the action runs, and :class:`~langgoap.interpreter.GoalInterpreter`
    with ``"decision"``.  ``None`` leaves the enclosing role in place.
    Context variables follow sync calls, ``await`` and LangGraph's worker
    threads, so the role reaches the callback.
    """
    if role is None:
        yield
        return
    token = _ROLE.set(str(role))
    try:
        yield
    finally:
        _ROLE.reset(token)


def current_llm_role() -> str | None:
    """The role set by the innermost :func:`llm_role` block, or ``None``."""
    return _ROLE.get()


class LLMUsage:
    """Model calls, tokens and USD cost by role, as :class:`CostAccumulator` counts them.

    Open one with :func:`llm_usage_scope`.  Safe to share between threads:
    the parallel executor's members may report into one scope at once.
    """

    __slots__ = ("_by_role", "_lock")

    def __init__(self) -> None:
        self._by_role: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def add(self, role: str, tokens: int, cost_usd: float) -> None:
        """Count one call of *role*."""
        with self._lock:
            entry = self._by_role.setdefault(
                role, {"calls": 0, "tokens": 0, "cost_usd": 0.0}
            )
            entry["calls"] += 1
            entry["tokens"] += int(tokens)
            entry["cost_usd"] += float(cost_usd)

    def as_dict(self) -> dict[str, dict[str, Any]]:
        """``{role: {"calls", "tokens", "cost_usd"}}``, a JSON-native copy."""
        with self._lock:
            return {role: dict(totals) for role, totals in self._by_role.items()}

    def __bool__(self) -> bool:
        with self._lock:
            return bool(self._by_role)


_USAGE: ContextVar[tuple[LLMUsage, ...]] = ContextVar("langgoap_llm_usage", default=())


@contextmanager
def llm_usage_scope(usage: LLMUsage | None = None) -> Iterator[LLMUsage]:
    """Count the model calls made inside the block, by role.

    Every :class:`CostAccumulator` call that ends inside the block is added
    to the yielded :class:`LLMUsage` (and to any enclosing scope's), with
    the role it is attributed to.  The executor opens one around each
    action attempt, which is where :attr:`langgoap.ActionResult.llm_usage`
    comes from, and the planner one around each planning round.  Like
    :func:`llm_role`, it follows sync calls, ``await`` and LangGraph's
    worker threads.
    """
    usage = LLMUsage() if usage is None else usage
    token = _USAGE.set((*_USAGE.get(), usage))
    try:
        yield usage
    finally:
        _USAGE.reset(token)


def current_llm_usage() -> LLMUsage | None:
    """The innermost open :func:`llm_usage_scope`, or ``None``."""
    scopes = _USAGE.get()
    return scopes[-1] if scopes else None


# (input_per_1k, output_per_1k) USD pricing for LangChain models.
# Pulled from publicly published pricing snapshots; users override per
# call via ``cost_per_1k_tokens=...``.
#: Convenience snapshot of per-1K-token prices (USD) for a few models.
#: Not a maintained price list: models missing here are priced at the
#: accumulator's defaults (see :class:`CostAccumulator`).
DEFAULT_COST_PER_1K_TOKENS: dict[str, tuple[float, float]] = {
    # OpenAI
    "gpt-4o": (0.0025, 0.01),
    "gpt-4o-mini": (0.00015, 0.0006),
    "gpt-4.1": (0.002, 0.008),
    "gpt-4.1-mini": (0.0004, 0.0016),
    "gpt-4.1-nano": (0.0001, 0.0004),
    "o1": (0.015, 0.06),
    "o1-mini": (0.003, 0.012),
    "o3-mini": (0.0011, 0.0044),
    # Anthropic
    "claude-3-5-sonnet": (0.003, 0.015),
    "claude-3-5-haiku": (0.001, 0.005),
    "claude-3-opus": (0.015, 0.075),
    "claude-sonnet-4": (0.003, 0.015),
    "claude-opus-4": (0.015, 0.075),
}


class CostAccumulator(BaseCallbackHandler):
    """Accumulate LLM cost / tokens / call count into a ``world_state`` dict.

    Wire it on the LLM you call from your action's ``execute`` /
    ``aexecute``::

        from langgoap.callbacks import CostAccumulator
        from langchain_openai import ChatOpenAI

        def research(world_state: dict) -> dict:
            llm = ChatOpenAI(
                model='gpt-4o-mini',
                temperature=0,
                callbacks=[CostAccumulator(world_state)],
            )
            response = llm.invoke('summarise these sources: ...')
            return {'summary': response.content}

    After the call, ``world_state['total_cost_usd']``,
    ``['total_tokens']``, and ``['llm_call_count']`` carry the running
    totals — exactly what :class:`MaxCostPolicy` /
    :class:`MaxTokensPolicy` / :class:`MaxLLMCallsPolicy` consume.

    Args:
        world_state: The dict to write totals into.  Mutated in place
            so the policies see live values across action invocations.
        cost_per_1k_tokens: Optional pricing override (``model_name``
            substring → ``(input_per_1k, output_per_1k)`` in USD).
            Merged with :data:`DEFAULT_COST_PER_1K_TOKENS` — your
            entries win on collision.
        default_input_price: Used when no model-specific entry matches.
            Defaults to ``0.0``; with both defaults at zero an unknown
            model is counted at $0 and a ``UserWarning`` is emitted once
            per model name so the gap is visible (issue #55).
        default_output_price: As above.
        require_known_pricing: When ``True``, an unknown model raises
            ``ValueError`` instead of being priced at the defaults.
        default_role: The role of a call nothing else attributes.

    Each call's role is, first match wins: the run config's
    ``metadata["llm_role"]`` (``llm.invoke(..., config={"metadata":
    {"llm_role": "perception"}})``), the innermost :func:`llm_role` block
    (an action's ``metadata["llm_role"]`` sets one while it runs),
    ``default_role``, else ``"unattributed"``.  Totals land in
    ``world_state["llm_calls_by_role"][role]`` as ``{"calls", "tokens",
    "cost_usd"}``.

    The bundled :data:`DEFAULT_COST_PER_1K_TOKENS` is a convenience
    snapshot, not a maintained price list: pass ``cost_per_1k_tokens`` for
    any model you rely on for budget enforcement.
    """

    def __init__(
        self,
        world_state: dict[str, Any],
        *,
        cost_per_1k_tokens: Mapping[str, tuple[float, float]] | None = None,
        default_input_price: float = 0.0,
        default_output_price: float = 0.0,
        require_known_pricing: bool = False,
        default_role: str | None = None,
    ) -> None:
        self._world_state = world_state
        self._default_role = default_role
        # run_id -> role read from the run's metadata at start.
        self._run_roles: dict[UUID, str] = {}
        # One accumulator is shared by every call that carries it, including
        # calls from actions running at once under the parallel executor, so
        # its shared state (run roles, world-state totals, warned models) is
        # only touched under this lock.
        self._lock = threading.Lock()
        self._require_known_pricing = require_known_pricing
        self._warned_models: set[str] = set()
        self._pricing: dict[str, tuple[float, float]] = {
            **DEFAULT_COST_PER_1K_TOKENS,
            **(dict(cost_per_1k_tokens) if cost_per_1k_tokens else {}),
        }
        self._default_input_price = default_input_price
        self._default_output_price = default_output_price

    def _resolve_pricing(self, model_name: str | None) -> tuple[float, float]:
        if not model_name:
            return self._default_input_price, self._default_output_price
        # Exact match wins.
        if model_name in self._pricing:
            return self._pricing[model_name]
        # Substring match handles versioned variants ("gpt-4o-mini-2024-07-18"
        # → "gpt-4o-mini").  Longest match wins so "gpt-4o-mini" beats
        # "gpt-4o" for "gpt-4o-mini-2024-07-18".
        candidates = sorted(
            (k for k in self._pricing if k in model_name),
            key=len,
            reverse=True,
        )
        if candidates:
            return self._pricing[candidates[0]]
        if self._require_known_pricing:
            raise ValueError(
                f"CostAccumulator has no pricing for model {model_name!r}. Pass "
                "cost_per_1k_tokens={...} with an entry for it, or set "
                "default_input_price/default_output_price."
            )
        if self._default_input_price == 0.0 and self._default_output_price == 0.0:
            with self._lock:
                first = model_name not in self._warned_models
                self._warned_models.add(model_name)
            if first:
                warnings.warn(
                    f"CostAccumulator has no pricing for model {model_name!r}; "
                    "its tokens are counted but priced at $0, so cost-based "
                    "policies cannot fire. Pass cost_per_1k_tokens={...}, set "
                    "default_input_price/default_output_price, or use "
                    "require_known_pricing=True to fail instead.",
                    UserWarning,
                    stacklevel=3,
                )
        return self._default_input_price, self._default_output_price

    def _extract_usage(self, response: Any) -> tuple[int, int, str | None]:
        """Pull (input_tokens, output_tokens, model_name) from an LLMResult.

        Handles both shapes LangChain produces:
        - Legacy: ``response.llm_output['token_usage']`` and ``['model_name']``
        - Modern: ``response.generations[0][0].message.usage_metadata`` and
          ``response_metadata['model_name']``
        """
        # Modern shape first.
        try:
            generations = getattr(response, "generations", None)
            if generations:
                gen = generations[0][0]
                msg = getattr(gen, "message", None)
                if msg is not None:
                    usage = getattr(msg, "usage_metadata", None)
                    if usage:
                        meta = getattr(msg, "response_metadata", {}) or {}
                        return (
                            int(usage.get("input_tokens", 0)),
                            int(usage.get("output_tokens", 0)),
                            meta.get("model_name") or meta.get("model"),
                        )
        except Exception:  # pragma: no cover - defensive
            logger.debug("usage_metadata extraction failed", exc_info=True)

        # Legacy shape.
        llm_output = getattr(response, "llm_output", None) or {}
        usage = llm_output.get("token_usage", {}) or {}
        return (
            int(usage.get("prompt_tokens", 0)),
            int(usage.get("completion_tokens", 0)),
            llm_output.get("model_name") or llm_output.get("model"),
        )

    def _remember_role(self, run_id: UUID | None, metadata: Any) -> None:
        role = (metadata or {}).get(LLM_ROLE_METADATA_KEY)
        # An empty role attributes nothing, as with ``llm_role("")``.
        if role and run_id is not None:
            with self._lock:
                self._run_roles[run_id] = str(role)

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: UUID | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        del serialized, prompts  # part of the LangChain callback signature
        self._remember_role(run_id, metadata)

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: UUID | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        del serialized, messages  # part of the LangChain callback signature
        self._remember_role(run_id, metadata)

    def _role_of(self, run_id: UUID | None) -> str:
        if run_id is not None:
            with self._lock:
                role = self._run_roles.pop(run_id, None)
            if role is not None:
                return role
        return current_llm_role() or self._default_role or UNATTRIBUTED_ROLE

    def on_llm_error(
        self, error: BaseException, *, run_id: UUID | None = None, **kwargs: Any
    ) -> None:
        if run_id is not None:
            with self._lock:
                self._run_roles.pop(run_id, None)

    def on_llm_end(
        self,
        response: Any,
        *,
        run_id: UUID | None = None,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        role = self._role_of(run_id)
        input_tokens, output_tokens, model_name = self._extract_usage(response)
        in_price, out_price = self._resolve_pricing(model_name)
        cost = (input_tokens / 1000.0) * in_price + (output_tokens / 1000.0) * out_price

        tokens = input_tokens + output_tokens
        ws = self._world_state
        with self._lock:
            ws["total_cost_usd"] = float(ws.get("total_cost_usd", 0.0)) + cost
            ws["total_tokens"] = int(ws.get("total_tokens", 0)) + tokens
            ws["llm_call_count"] = int(ws.get("llm_call_count", 0)) + 1
            by_role = dict(ws.get(LLM_CALLS_BY_ROLE_KEY) or {})
            entry = dict(
                by_role.get(role) or {"calls": 0, "tokens": 0, "cost_usd": 0.0}
            )
            entry["calls"] = int(entry.get("calls", 0)) + 1
            entry["tokens"] = int(entry.get("tokens", 0)) + tokens
            entry["cost_usd"] = float(entry.get("cost_usd", 0.0)) + cost
            by_role[role] = entry
            ws[LLM_CALLS_BY_ROLE_KEY] = by_role
        for usage in _USAGE.get():
            usage.add(role, tokens, cost)


__all__ = [
    "DEFAULT_COST_PER_1K_TOKENS",
    "LLM_CALLS_BY_ROLE_KEY",
    "CostAccumulator",
    "LLMUsage",
    "current_llm_role",
    "current_llm_usage",
    "llm_role",
    "llm_usage_scope",
]
