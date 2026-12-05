"""Public testing utilities for LangGOAP.

Mirrors LangChain's ``langchain.testing`` pattern: small, dependency-free
helpers that downstream tests, notebooks, and tutorials can use without
reaching into LangGOAP's internal test infrastructure.

Currently this module exposes:

- :class:`FakeStructuredModel` — a minimal :class:`BaseChatModel` subclass
  whose ``with_structured_output`` returns a pre-configured response.  Useful
  for exercising :class:`langgoap.interpreter.GoalInterpreter` and any code path that
  consumes structured LLM output, with no API key dependency.
- :func:`assert_plan_snapshot` / :func:`plan_snapshot` — snapshot tests for
  plans (issue #154): planning is deterministic, so CI can fail when a
  catalog change alters a canonical plan.

The intent is that user-facing tutorials import from here:

.. code-block:: python

    from langgoap.testing import FakeStructuredModel

instead of from ``tests.conftest`` (which is project-private and not on the
package path for installed users).
"""

from __future__ import annotations

import difflib
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda

from langgoap.fuzz import (
    FAULTS,
    FuzzFailure,
    FuzzReport,
    check_truthful_run,
    fuzz_domain,
)

if TYPE_CHECKING:
    from langgoap.planner.types import Plan

__all__ = [
    "FAULTS",
    "FakeStructuredModel",
    "FuzzFailure",
    "FuzzReport",
    "assert_plan_snapshot",
    "check_truthful_run",
    "fuzz_domain",
    "plan_snapshot",
]

#: Set to a non-empty value other than ``0`` to accept every changed snapshot.
UPDATE_SNAPSHOTS_ENV = "LANGGOAP_UPDATE_SNAPSHOTS"

#: Costs are rounded to this many decimals, so float noise is not a change.
_COST_DECIMALS = 9


class FakeStructuredModel(BaseChatModel):
    """Minimal :class:`BaseChatModel` for testing structured output.

    Returns a pre-configured response from ``with_structured_output()``.  Both
    sync and async paths work via :class:`~langchain_core.runnables.RunnableLambda`,
    so the same instance can drive ``GoalInterpreter.interpret`` and
    ``GoalInterpreter.ainterpret`` interchangeably.

    Args:
        response: The object that ``with_structured_output()`` will return.
            Typically a Pydantic model instance — for LangGOAP tutorials this
            is usually an :class:`langgoap.interpreter.InterpretedGoal`.
        expected_schema: When provided, ``with_structured_output()`` asserts
            that the requested schema matches.  Use this in tests that want
            to verify the caller is asking for the right type.

    Example:
        >>> from langgoap.interpreter import GoalInterpreter, InterpretedGoal
        >>> from langgoap.testing import FakeStructuredModel
        >>> llm = FakeStructuredModel(
        ...     response=InterpretedGoal(
        ...         conditions={"answer_ready": True},
        ...         constraints=[],
        ...         objectives=[],
        ...         reasoning="The user wants a concrete answer.",
        ...     )
        ... )
        >>> interpreter = GoalInterpreter(llm=llm, actions=[])
        >>> goal = interpreter.interpret("Give me an answer.")
        >>> goal.conditions
        {'answer_ready': True}
    """

    response: Any = None
    expected_schema: Any = None

    @property
    def _llm_type(self) -> str:
        return "fake-structured"

    def _generate(
        self,
        messages: Any,
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=""))])

    def with_structured_output(self, schema: Any, **kwargs: Any) -> RunnableLambda:
        if self.expected_schema is not None and schema is not self.expected_schema:
            raise AssertionError(
                f"with_structured_output called with schema={schema!r}, "
                f"expected {self.expected_schema!r}"
            )
        resp = self.response
        return RunnableLambda(lambda x: resp)


def plan_snapshot(plan: Plan | None, *, strategy: str | None = None) -> dict[str, Any]:
    """The parts of *plan* a snapshot pins: action names and total cost.

    ``None`` (no plan) snapshots as ``{"actions": None}``, so a change that
    makes a goal reachable, or unreachable, shows up too.  *strategy* is
    recorded when given.  Costs are rounded to nine decimals.
    """
    snapshot: dict[str, Any]
    if plan is None:
        snapshot = {"actions": None}
    else:
        snapshot = {
            "actions": list(plan.action_names),
            "total_cost": round(float(plan.total_cost), _COST_DECIMALS),
        }
    if strategy is not None:
        snapshot["strategy"] = strategy
    return snapshot


def render_plan_snapshot(snapshot: dict[str, Any]) -> str:
    """The file form of a snapshot: sorted, indented JSON with a final newline."""
    return json.dumps(snapshot, indent=2, sort_keys=True) + "\n"


def check_plan_snapshot(
    snapshot: dict[str, Any], path: str | os.PathLike[str], *, update: bool = False
) -> str | None:
    """Compare *snapshot* with the file at *path*; return a diff, or ``None``.

    A missing file is written (the first run records the plan).  With
    *update* a different snapshot is written instead of reported.

    Raises:
        ValueError: The file at *path* is not valid JSON (and *update* is
            false).
    """
    target = Path(path)
    rendered = render_plan_snapshot(snapshot)
    if not target.exists() or update:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(rendered, encoding="utf-8")
        return None
    try:
        recorded = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"The plan snapshot at {target} is not valid JSON ({exc}); "
            f"fix it, delete it, or rewrite it with update=True."
        ) from exc
    if recorded == snapshot:
        return None
    return "".join(
        difflib.unified_diff(
            render_plan_snapshot(recorded).splitlines(keepends=True),
            rendered.splitlines(keepends=True),
            fromfile=f"{target} (recorded)",
            tofile=f"{target} (planned now)",
        )
    )


def assert_plan_snapshot(
    plan: Plan | None,
    path: str | os.PathLike[str],
    *,
    strategy: str | None = None,
    update: bool | None = None,
) -> None:
    """Fail when *plan* differs from the snapshot recorded at *path* (#154).

    The first run writes the snapshot (commit it).  Later runs raise
    ``AssertionError`` with a unified diff when the actions or the cost
    changed, so a catalog change that alters a canonical plan is reviewed
    in the pull request.  Accept a change with ``update=True`` or by
    setting ``LANGGOAP_UPDATE_SNAPSHOTS=1``.  A snapshot file that is not
    valid JSON raises ``ValueError`` unless the update is accepted.

    Example::

        def test_checkout_plan():
            plan_ = plan(START, CHECKOUT_GOAL, ACTIONS)
            assert_plan_snapshot(plan_, "tests/plans/checkout.json")
    """
    if update is None:
        update = os.environ.get(UPDATE_SNAPSHOTS_ENV, "") not in ("", "0")
    diff = check_plan_snapshot(
        plan_snapshot(plan, strategy=strategy), path, update=update
    )
    if diff is not None:
        raise AssertionError(
            f"The plan changed from the snapshot at {path}:\n{diff}\n"
            f"If the change is intended, accept it with update=True or "
            f"{UPDATE_SNAPSHOTS_ENV}=1."
        )
