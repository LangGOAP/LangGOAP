"""Run the preregistered τ² retail goal-inference evaluation.

This is an opt-in live evaluation. It uses the pinned τ²-bench package's
retail environment and user simulator, while the agent itself is a one-node
LangGraph that delegates tool calls to the τ² orchestrator.

Every model call of a live run, the agent's and the simulated user's, is
recorded with LLMTivo in ``conversations/`` beside the results, one tape per
task.  ``--replay-from <evaluation directory>`` runs the evaluation again from
those tapes, without network or key, to rescore a run after a harness fix.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypedDict

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_core.messages import (
    ToolMessage as LangChainToolMessage,
)
from langchain_core.tools import StructuredTool
from langgraph.graph import END, START, StateGraph

from langgoap.distill import (
    Trace,
    TraceMismatchError,
    TraceStep,
    backfill,
    check_tool_steps,
    distill_actions,
    observed_records,
)
from langgoap.goal_inference import GoalReport, infer_goals

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
PREREGISTRATION = DATA_DIR / "goal_inference_tau2_preregistered.json"
RECORD_KEYS = {"order": "order_id", "user": "user_id"}
AGENT_MODEL = "gpt-4o-mini"
USER_MODEL = "openai/gpt-4o-mini"
MAX_RESPONSE_TOKENS = 512
CONVERSATIONS = "conversations"


class _BudgetStop(RuntimeError):
    pass


class _ReplayError(RuntimeError):
    """A replay and its recording disagree, so its scores mean nothing."""


def _call_reserve_usd(prompt: Any, model_name: str) -> float:
    """Conservative token-cost reservation before a paid model call."""
    from langgoap.callbacks import DEFAULT_COST_PER_1K_TOKENS

    normalized = model_name.removeprefix("openai/")
    pricing = DEFAULT_COST_PER_1K_TOKENS.get(normalized)
    if pricing is None:
        raise RuntimeError(f"No registered cost rates for {model_name!r}")
    input_per_1k, output_per_1k = pricing
    # Count each character as a token and double that estimate to leave room
    # for provider framing and serialized tool schemas.
    input_tokens = math.ceil(len(str(prompt)) * 2)
    estimated = (
        input_tokens * input_per_1k + MAX_RESPONSE_TOKENS * output_per_1k
    ) / 1000
    return estimated * 1.25


def _ensure_budget(
    prompt: Any,
    model_name: str,
    *,
    spent_agent_usd: float,
    spent_user_usd: float,
    max_spend_usd: float,
) -> None:
    reserve = _call_reserve_usd(prompt, model_name)
    if spent_agent_usd + spent_user_usd + reserve > max_spend_usd:
        raise _BudgetStop(
            f"Budget guard stopped before a model call; reserve=${reserve:.4f}, "
            f"spent=${spent_agent_usd + spent_user_usd:.4f}, cap=${max_spend_usd:.2f}"
        )


class _GraphState(TypedDict):
    messages: list[AnyMessage]


@dataclass
class _TaskRun:
    task_id: str
    reference: dict[str, Any]
    observed: dict[str, Any]
    executed: dict[str, Any]
    trace: Trace
    status: str
    error: str | None
    cost_usd: float
    user_cost_usd: float
    tau2_reward: float | None
    reference_action_errors: tuple[str, ...] = ()


def _git_blob_sha(path: Path) -> str:
    content = path.read_bytes()
    header = f"blob {len(content)}\0".encode()
    return hashlib.sha1(header + content).hexdigest()


def _plain(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _fact_records(database: Any) -> dict[str, Any]:
    raw = _plain(database)
    facts: dict[str, Any] = {}
    for kind, table, identity in (
        ("order", "orders", "order_id"),
        ("user", "users", "user_id"),
    ):
        for entity, record in raw[table].items():
            for field, value in record.items():
                if field in {identity, "id"}:
                    continue
                if isinstance(value, (dict, list)):
                    value = json.dumps(value, sort_keys=True, default=str)
                facts[f"{kind}_{field}[{entity}]"] = value
    return facts


def _changed(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    missing = object()
    return {
        key: None if value is missing else value
        for key in before.keys() | after.keys()
        if (value := after.get(key, missing)) != before.get(key, missing)
    }


def _seen_entities(state: Mapping[str, Any]) -> set[str]:
    return {
        key.partition("[")[2].rstrip("]")
        for key in state
        if "[" in key and key.endswith("]")
    }


def _observed_trace(messages: Sequence[Any], error: str | None = None) -> Trace:
    langchain_messages = _lc_messages(messages)
    raw = Trace(
        {},
        (TraceStep("agent", {}, {"messages": langchain_messages}),),
        {},
        error=error,
    )
    # The run of #322 scored a trace that had lost most of the agent's
    # calls; a trace that does not read as the conversation stops the run.
    check_tool_steps(raw, langchain_messages)
    return backfill(observed_records(raw, records=RECORD_KEYS))


def _target_for_seen(reference: Mapping[str, Any], seen: set[str]) -> dict[str, Any]:
    return {
        key: value
        for key, value in reference.items()
        if key.partition("[")[2].rstrip("]") in seen
    }


def _score(
    runs: Sequence[_TaskRun],
    report: GoalReport,
    catalog: Sequence[Any] = (),
    *,
    data_families: Collection[str] = (),
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score inferred goals against the τ² reference end states.

    Precision and recall, the acceptance metric, count the reference facts
    outside ``data_families``: free-form values (an address, an item list)
    that the distilled catalog keeps as data, not planning facts (amendment
    of 2026-12-15).  The registered metric over every reference fact is
    reported beside it as ``all_reference_*``.
    """
    hits = proposed = targets = 0
    all_hits = all_targets = data_targets = 0
    executed_hits = executed_proposed = executed_targets = 0
    unplannable: list[str] = []
    no_change_goals: list[str] = []
    no_change_unchecked: list[str] = []
    rows: list[dict[str, Any]] = []
    catalog_facts = {
        key
        for candidate in catalog
        for key in (
            *candidate.preconditions,
            *candidate.effects,
            *(key for outcome in candidate.outcomes for key in outcome),
        )
    }

    for index, run in enumerate(runs):
        goal = next((item for item in report.goals if index in item.support), None)
        inferred = dict(goal.conditions) if goal is not None else {}
        expected = run.reference
        data = {
            key: value
            for key, value in expected.items()
            if key.partition("[")[0] in data_families
        }
        scored = {key: value for key, value in expected.items() if key not in data}
        task_hits = sum(
            value == scored.get(key, object()) for key, value in inferred.items()
        )
        hits += task_hits
        proposed += len(inferred)
        targets += len(scored)
        data_targets += len(data)
        all_hits += sum(
            value == expected.get(key, object()) for key, value in inferred.items()
        )
        all_targets += len(expected)

        actual = run.executed
        task_executed_hits = sum(
            value == actual.get(key, object()) for key, value in inferred.items()
        )
        executed_hits += task_executed_hits
        executed_proposed += len(inferred)
        executed_targets += len(actual)

        plannable = goal is None or goal.plannable == 1.0
        if not plannable:
            unplannable.append(run.task_id)
        if not expected and inferred:
            no_change_goals.append(run.task_id)
        if not expected and run.status != "completed":
            no_change_unchecked.append(run.task_id)

        rows.append(
            {
                "task_id": run.task_id,
                "status": run.status,
                "error": run.error,
                "reference_target": expected,
                "reference_action_errors": list(run.reference_action_errors),
                "reference_target_data": data,
                "reference_target_outside_catalog": {
                    key: value
                    for key, value in expected.items()
                    if key not in catalog_facts
                },
                "agent_executed_target": actual,
                "inferred_goal": inferred,
                "inference_hits": task_hits,
                "inference_proposed": len(inferred),
                "reference_target_count": len(scored),
                "execution_diagnostic_hits": task_executed_hits,
                "execution_diagnostic_target_count": len(actual),
                "plannable": plannable,
                "goal_unmodelled": dict(goal.unmodelled) if goal else {},
                "agent_cost_usd": run.cost_usd,
                "user_simulator_cost_usd": run.user_cost_usd,
                "tau2_reward": run.tau2_reward,
            }
        )

    precision = hits / proposed if proposed else (1.0 if targets == 0 else 0.0)
    recall = hits / targets if targets else 1.0
    all_precision = (
        all_hits / proposed if proposed else (1.0 if all_targets == 0 else 0.0)
    )
    all_recall = all_hits / all_targets if all_targets else 1.0
    diagnostic_precision = (
        executed_hits / executed_proposed
        if executed_proposed
        else (1.0 if executed_targets == 0 else 0.0)
    )
    diagnostic_recall = executed_hits / executed_targets if executed_targets else 1.0
    scoreable_task_count = sum(run.status == "completed" for run in runs)
    aggregate = {
        "task_count": len(runs),
        "scoreable_task_count": scoreable_task_count,
        "unscoreable_task_ids": [
            run.task_id for run in runs if run.status != "completed"
        ],
        "reference_action_error_count": sum(
            len(run.reference_action_errors) for run in runs
        ),
        "precision": precision,
        "recall": recall,
        "hits": hits,
        "proposed": proposed,
        "reference_target_count": targets,
        "reference_data_target_count": data_targets,
        "excluded_data_families": sorted(data_families),
        "all_reference_precision": all_precision,
        "all_reference_recall": all_recall,
        "all_reference_hits": all_hits,
        "all_reference_target_count": all_targets,
        "execution_diagnostic_precision": diagnostic_precision,
        "execution_diagnostic_recall": diagnostic_recall,
        "execution_diagnostic_hits": executed_hits,
        "execution_diagnostic_targets": executed_targets,
        "all_goals_plannable": not unplannable,
        "unplannable_task_ids": unplannable,
        "no_change_goal_task_ids": no_change_goals,
        "no_change_task_ids_not_checked": no_change_unchecked,
        "precision_bar": 0.9,
        "recall_bar": 0.9,
        "pass": (
            len(runs) >= 20
            and scoreable_task_count == 20
            and precision >= 0.9
            and recall >= 0.9
            and not unplannable
            and not no_change_goals
            and not no_change_unchecked
        ),
    }
    return aggregate, rows


def _lc_messages(messages: Sequence[Any]) -> list[AnyMessage]:
    from tau2.data_model.message import (
        AssistantMessage,
        MultiToolMessage,
        ToolMessage,
        UserMessage,
    )
    from tau2.data_model.message import (
        SystemMessage as TauSystemMessage,
    )

    # Without ids, messages with the same text ("yes") count as one message when
    # the trace is read.  The history only grows, so a position is a stable id.
    result: list[AnyMessage] = []
    for message in messages:
        message_id = f"tau2-{len(result)}"
        if isinstance(message, MultiToolMessage):
            result.extend(_lc_messages(message.tool_messages))
        elif isinstance(message, TauSystemMessage):
            continue
        elif isinstance(message, UserMessage):
            result.append(HumanMessage(content=message.content or "", id=message_id))
        elif isinstance(message, AssistantMessage):
            calls = [
                {
                    "name": call.name,
                    "args": dict(call.arguments),
                    "id": call.id or f"tau2-{len(result)}-{call.name}",
                }
                for call in message.tool_calls or []
            ]
            result.append(
                AIMessage(
                    content=message.content or "", tool_calls=calls, id=message_id
                )
            )
        elif isinstance(message, ToolMessage):
            result.append(
                LangChainToolMessage(
                    content=message.content or "",
                    tool_call_id=message.id,
                    id=f"tau2-tool-{message.id}",
                    status="error" if message.error else "success",
                )
            )
    return result


def _tau_message(message: AIMessage) -> Any:
    from tau2.data_model.message import AssistantMessage, ToolCall

    calls = [
        ToolCall(id=call["id"], name=call["name"], arguments=dict(call["args"]))
        for call in message.tool_calls
    ]
    return AssistantMessage.text(
        content=message.content if isinstance(message.content, str) else "",
        tool_calls=calls or None,
    )


def _build_agent_class(
    policy: str,
    tools: Sequence[Any],
    model_name: str,
    cost_meter: Any,
    spend_state: dict[str, float],
    max_spend_usd: float,
) -> type:
    from langchain_openai import ChatOpenAI
    from tau2.agent.base_agent import HalfDuplexAgent

    lc_tools = [
        StructuredTool(
            name=tool.name,
            description=tool.long_desc or tool.short_desc or tool.name,
            args_schema=tool.params,
            func=lambda **_: None,
        )
        for tool in tools
    ]
    model = ChatOpenAI(
        model=model_name,
        temperature=0,
        max_tokens=MAX_RESPONSE_TOKENS,
        callbacks=[cost_meter.llm_callback],
    ).bind_tools(lc_tools)
    graph = StateGraph(_GraphState)

    def call_model(graph_state: _GraphState) -> dict[str, list[AnyMessage]]:
        prompt = [SystemMessage(content=policy), *graph_state["messages"]]
        _ensure_budget(
            [prompt, [tool.openai_schema for tool in tools]],
            model_name,
            spent_agent_usd=cost_meter.snapshot()["total_cost_usd"],
            spent_user_usd=spend_state["user_cost_usd"],
            max_spend_usd=max_spend_usd,
        )
        return {"messages": [model.invoke(prompt)]}

    graph.add_node("agent", call_model)
    graph.add_edge(START, "agent")
    graph.add_edge("agent", END)
    app = graph.compile()

    class _LangGraphTauAgent(HalfDuplexAgent[list[Any]]):
        def get_init_state(
            self, message_history: Sequence[Any] | None = None
        ) -> list[Any]:
            return list(message_history or [])

        def generate_next_message(
            self, message: Any, state: list[Any]
        ) -> tuple[Any, list[Any]]:
            state.append(message)
            response = app.invoke({"messages": _lc_messages(state)})["messages"][-1]
            if not isinstance(response, AIMessage):
                raise TypeError("LangGraph agent did not return an AIMessage")
            tau_response = _tau_message(response)
            state.append(tau_response)
            self.final_state = state
            return tau_response, state

    agent = _LangGraphTauAgent(tools=list(tools), domain_policy=policy)
    agent.final_state = []
    return agent


@contextmanager
def _recorded_conversation(
    directory: Path, task_id: str, *, replay: bool
) -> Iterator[None]:
    """Record one task's model calls to a tape, or answer them from it.

    Each call is written as it is made, so a run that dies keeps what it paid
    for.  A replay reaches no network, and raises when the block asks anything
    the tape does not answer, or stops before its end: the harness turns a
    task's exceptions into a result, which would hide both.
    """
    from llmtivo import FileStore, Mode, Recorder
    from llmtivo.guard import blocked_network
    from llmtivo.intercept import patched
    from llmtivo.langchain import patched_langchain
    from llmtivo.litellm import RESPONSE_CODEC, litellm_request
    from tau2.utils import llm_utils

    store, name = FileStore(directory), f"task-{task_id}"
    if replay and not store.exists(name):
        raise _ReplayError(f"No recording of task {task_id} in {directory}")
    recorder = Recorder(store, name, mode=Mode.REPLAY if replay else Mode.RECORD)
    blocked: list[Exception] = []
    failure: Exception | None = None
    with ExitStack() as stack:
        if replay:
            stack.enter_context(
                blocked_network(on_block=lambda _, error: blocked.append(error))
            )
        # τ² imports LiteLLM's ``completion`` by name, so patching it in the
        # litellm module would not reach the user simulator.
        stack.enter_context(
            patched(
                llm_utils,
                "completion",
                recorder,
                build_request=litellm_request,
                codec=RESPONSE_CODEC,
            )
        )
        stack.enter_context(patched_langchain(recorder))
        try:
            yield
        except Exception as exc:
            if not replay:
                raise
            failure = exc  # the recorded run's own failure, or the replay's?
    if replay and (problems := [*recorder.violations, *blocked]):
        raise _ReplayError(
            f"The replay of task {task_id} left the recording: {problems[0]}"
        ) from problems[0]
    if replay and not recorder.all_played:
        raise _ReplayError(
            f"The replay of task {task_id} ended with {recorder.unplayed} calls of "
            "the recording unused"
        ) from failure
    if failure is not None:
        raise failure


def _run() -> int:
    from loguru import logger
    from tau2.evaluator.evaluator import EvaluationType
    from tau2.orchestrator.orchestrator import Orchestrator
    from tau2.runner import build_environment, build_user, get_tasks, run_simulation
    from tau2.utils.utils import DATA_DIR

    logger.remove()
    logger.add(sys.stderr, level="WARNING")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-spend-usd", type=float, required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("research/goal-inference-tau2")
    )
    parser.add_argument("--agent-model", default=AGENT_MODEL)
    parser.add_argument("--user-model", default=USER_MODEL)
    parser.add_argument(
        "--replay-from",
        type=Path,
        help="rescore the recorded conversations of this evaluation directory, "
        "without calling a model",
    )
    args = parser.parse_args()
    if not 0 < args.max_spend_usd <= 5:
        parser.error("--max-spend-usd must be greater than 0 and at most 5")
    replay = args.replay_from is not None
    if replay:
        # The client wants a key to be built; a replay never sends it.
        os.environ["OPENAI_API_KEY"] = "replay"
    elif not os.environ.get("OPENAI_API_KEY"):
        parser.error("OPENAI_API_KEY is required for this live run")
    if args.agent_model != AGENT_MODEL or args.user_model != USER_MODEL:
        parser.error("The preregistered run freezes both models to gpt-4o-mini")

    prereg = json.loads(PREREGISTRATION.read_text())
    retail_data = DATA_DIR / "tau2" / "domains" / "retail"
    tasks_path = retail_data / "tasks.json"
    database_path = retail_data / "db.json"
    expected_source = prereg["source"]
    checks = {
        "tasks_blob": _git_blob_sha(tasks_path),
        "database_blob": _git_blob_sha(database_path),
    }
    for key, actual in checks.items():
        if actual != expected_source[key]:
            raise RuntimeError(
                f"τ² source mismatch for {key}: expected {expected_source[key]}, got {actual}"
            )
    tau2_version = importlib.metadata.version("tau2")
    if tau2_version != "1.0.1":
        raise RuntimeError(f"Expected tau2==1.0.1, found tau2=={tau2_version}")

    ids = list(prereg["sampling"]["task_ids"])
    tasks = get_tasks("retail", task_ids=ids)
    if [str(task.id) for task in tasks] != ids:
        raise RuntimeError(
            "τ² loader did not return the preregistered task IDs in order"
        )
    if any(task.initial_state is not None for task in tasks):
        raise RuntimeError(
            "Sample requires task initial states from the pinned default DB"
        )

    # LangGOAP's callback prices provider usage from response token metadata.
    from examples.screencast.research_agent.shared.cost_meter import CostMeter

    meter_state: dict[str, Any] = {}
    meter = CostMeter(meter_state)
    output = args.output_dir / datetime.now(timezone.utc).strftime(
        "evaluation-%Y%m%dT%H%M%SZ"
    )
    output.mkdir(parents=True, exist_ok=False)
    conversations = (args.replay_from if replay else output) / CONVERSATIONS
    runs: list[_TaskRun] = []
    spend_state = {"user_cost_usd": 0.0}
    for task in tasks:
        if meter.snapshot()["total_cost_usd"] >= args.max_spend_usd:
            break
        initial_env = build_environment("retail")
        initial = _fact_records(initial_env.tools.db)
        reference_env = build_environment("retail")
        reference_tools = {tool.name: tool for tool in reference_env.get_tools()}
        reference_action_errors: list[str] = []
        for action in task.evaluation_criteria.actions:
            try:
                reference_tools[action.name](**dict(action.arguments))
            except (KeyError, TypeError, ValueError) as exc:
                # Keep invalid alternatives in the report and try later actions.
                reference_action_errors.append(
                    f"{action.name}: {type(exc).__name__}: {exc}"
                )
        reference = _changed(initial, _fact_records(reference_env.tools.db))
        expected_state_writes = [
            action
            for action in task.evaluation_criteria.actions
            if action.name in reference_env.tools.tools
            and reference_env.tools.tool_mutates_state(action.name)
        ]

        env = build_environment("retail")
        agent = _build_agent_class(
            env.get_policy(),
            env.get_tools(),
            args.agent_model,
            meter,
            spend_state,
            args.max_spend_usd,
        )
        user_cost_before = spend_state["user_cost_usd"]
        user = build_user(
            "user_simulator",
            env,
            task,
            llm=args.user_model,
            llm_args={"temperature": 0, "max_tokens": MAX_RESPONSE_TOKENS},
        )

        original_generate_user = user.generate_next_message

        def budgeted_user_call(
            message: Any,
            state: Any,
            scenario: Any = task.user_scenario,
            generate_user: Any = original_generate_user,
        ) -> Any:
            _ensure_budget(
                [message, state, scenario],
                args.user_model,
                spent_agent_usd=meter.snapshot()["total_cost_usd"],
                spent_user_usd=spend_state["user_cost_usd"],
                max_spend_usd=args.max_spend_usd,
            )
            response, next_state = generate_user(message, state)
            spend_state["user_cost_usd"] += float(response.cost or 0.0)
            return response, next_state

        user.generate_next_message = budgeted_user_call
        orchestrator = Orchestrator(
            domain="retail",
            agent=agent,
            user=user,
            environment=env,
            task=task,
            max_steps=40,
            max_errors=5,
            seed=328 + int(task.id),
        )
        error = None
        tau2_reward = None
        agent_cost_before = meter.snapshot()["total_cost_usd"]
        try:
            with _recorded_conversation(conversations, str(task.id), replay=replay):
                result = run_simulation(
                    orchestrator, evaluation_type=EvaluationType.ALL
                )
            reward = getattr(result.reward_info, "reward", None)
            tau2_reward = None if reward is None else float(reward)
            executed = _changed(initial, _fact_records(env.tools.db))
            observed = _observed_trace(agent.final_state or [])
            user_cost = spend_state["user_cost_usd"] - user_cost_before
            status = "completed"
        except (_ReplayError, TraceMismatchError):
            raise
        except _BudgetStop as exc:
            error = str(exc)
            observed = _observed_trace(agent.final_state or [], error=error)
            executed = _changed(initial, _fact_records(env.tools.db))
            user_cost = spend_state["user_cost_usd"] - user_cost_before
            status = "budget_stopped"
        # Keep runtime/API failures in the task denominator and report them.
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"
            observed = _observed_trace(agent.final_state or [], error=error)
            executed = _changed(initial, _fact_records(env.tools.db))
            user_cost = spend_state["user_cost_usd"] - user_cost_before
            status = "unscoreable"

        seen = _seen_entities(observed.final)
        expected_entities = _seen_entities(reference)
        scoreable = not expected_entities or expected_entities <= seen
        score_reference = (
            _target_for_seen(reference, seen) if scoreable else dict(reference)
        )
        if not scoreable:
            status = "unscoreable"
        if expected_state_writes and not reference:
            status = "unscoreable_reference"
        runs.append(
            _TaskRun(
                task_id=str(task.id),
                reference=score_reference,
                observed=dict(observed.final),
                executed=executed,
                trace=observed,
                status=status,
                error=error,
                cost_usd=meter.snapshot()["total_cost_usd"] - agent_cost_before,
                user_cost_usd=user_cost,
                tau2_reward=tau2_reward,
                reference_action_errors=tuple(reference_action_errors),
            )
        )
        print(
            json.dumps(
                {
                    "task_id": str(task.id),
                    "status": status,
                    "agent_cost_usd": runs[-1].cost_usd,
                    "user_simulator_cost_usd": user_cost,
                    "reference_action_errors": reference_action_errors,
                },
                sort_keys=True,
            ),
            flush=True,
        )
        if (
            meter.snapshot()["total_cost_usd"] + sum(r.user_cost_usd for r in runs)
            >= args.max_spend_usd
        ):
            break

    traces = [run.trace for run in runs]
    catalog = distill_actions(traces)
    report = infer_goals(traces, candidates=catalog, min_support=1)
    aggregate, rows = _score(
        runs,
        report,
        catalog,
        data_families=prereg["acceptance"]["excluded_data_families"],
    )
    summary = {
        "protocol": prereg["protocol"],
        "replayed_from": str(args.replay_from) if replay else None,
        "registered_at": prereg["registered_at"],
        "source": expected_source,
        "tau2_version": tau2_version,
        "python": platform.python_version(),
        "repository_revision": os.environ.get("GITHUB_SHA")
        or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "preregistration_sha256": hashlib.sha256(
            PREREGISTRATION.read_bytes()
        ).hexdigest(),
        "agent_model": args.agent_model,
        "user_model": args.user_model,
        "max_spend_usd": args.max_spend_usd,
        "spent_agent_usd": meter.snapshot()["total_cost_usd"],
        "spent_user_simulator_usd": sum(run.user_cost_usd for run in runs),
        "selected_task_ids": ids,
        "evaluated_task_ids": [run.task_id for run in runs],
        "completed_task_ids": [
            run.task_id for run in runs if run.status == "completed"
        ],
        "evaluation": aggregate,
        "inference": {
            "catalog_action_count": len(catalog),
            "goal_count": len(report.goals),
            "unexplained_trace_indices": list(report.unexplained),
        },
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    (output / "tasks.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"Task results: {output / 'tasks.jsonl'}")
    return 0 if aggregate["pass"] else 1


def main() -> None:
    raise SystemExit(_run())


if __name__ == "__main__":
    main()
