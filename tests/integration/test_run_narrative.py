"""A first run with no API key, and a narrative of what the planner did (#140).

The final state used to keep only the last plan, so a run that chose
``summarize_fast``, saw it fail and switched to ``summarize_slow`` looked
like any other success.  Every plan is now kept in ``plan_log`` (action
names, cost, why it was made, at which step), and ``GoapResult.narrative()``
/ ``explain()`` tell the story; ``langgoap plan --run`` prints it.
"""

from __future__ import annotations

import contextlib
import io
import re
import warnings
from pathlib import Path
from typing import Any

from click.testing import CliRunner

from langgoap import GoalSpec, GoapGraph, goap_action

README = Path(__file__).resolve().parents[2] / "README.md"


def _catalog() -> list[Any]:
    @goap_action(effects={"has_data": True})
    def fetch(s: dict[str, Any]) -> dict[str, Any]:
        return {"data": [1, 2, 3]}

    @goap_action(
        preconditions={"has_data": True}, effects={"has_summary": True}, cost=1
    )
    def summarize_fast(s: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("rate limited")

    @goap_action(
        preconditions={"has_data": True}, effects={"has_summary": True}, cost=5
    )
    def summarize_slow(s: dict[str, Any]) -> dict[str, Any]:
        return {"summary": sum(s["data"])}

    @goap_action(preconditions={"has_summary": True}, effects={"published": True})
    def publish(s: dict[str, Any]) -> dict[str, Any]:
        return {"url": "http://x"}

    return [fetch, summarize_fast, summarize_slow, publish]


EXPECTED = [
    "plan: fetch → summarize_fast → publish (cost 3)",
    "summarize_fast failed: rate limited",
    "re-plan (blacklist): summarize_slow → publish (cost 6)",
    "goal achieved",
]


def test_the_issue_script_tells_its_story(driver: Any) -> None:
    from tests.parity import Invoke

    [outcome] = driver.run(
        GoapGraph(_catalog(), effect_mode="merged"),
        [Invoke(GoalSpec({"published": True}), {})],
    )
    result = outcome.result

    assert result.status == "goal_achieved"
    assert result.narrative() == EXPECTED
    assert result.explain() == "\n".join(EXPECTED)
    log = result["plan_log"]
    assert [e["actions"] for e in log] == [
        ["fetch", "summarize_fast", "publish"],
        ["summarize_slow", "publish"],
    ]
    assert [e["kind"] for e in log] == [None, "blacklist"]
    assert [e["at_step"] for e in log] == [0, 2]


def test_a_run_with_no_trouble_is_one_plan_and_the_outcome() -> None:
    catalog = [a for a in _catalog() if a.name != "summarize_fast"]
    result = GoapGraph(catalog, effect_mode="merged").invoke(
        GoalSpec({"published": True}), {}
    )

    assert result.narrative() == [
        "plan: fetch → summarize_slow → publish (cost 7)",
        "goal achieved",
    ]


def test_each_sub_goal_plan_of_a_multi_goal_is_a_plan_not_a_replan() -> None:
    from langgoap import ActionSpec, MultiGoal

    goal = MultiGoal(
        goals=(GoalSpec({"a": True}), GoalSpec({"b": True})),
        mode="sequential",
    )
    result = GoapGraph(
        [ActionSpec("make_a", {}, {"a": True}), ActionSpec("make_b", {}, {"b": True})]
    ).invoke(goal, {})

    lines = result.narrative()
    assert lines[-1] == "goal achieved"
    assert all(line.startswith("plan: ") for line in lines[:-1]), lines
    assert "plan: make_a (cost 1)" in lines


def test_a_run_that_cannot_finish_says_why() -> None:
    catalog = [a for a in _catalog() if a.name != "summarize_slow"]
    result = GoapGraph(catalog, effect_mode="merged").invoke(
        GoalSpec({"published": True}), {}
    )

    lines = result.narrative()
    assert lines[:2] == [
        "plan: fetch → summarize_fast → publish (cost 3)",
        "summarize_fast failed: rate limited",
    ]
    assert lines[-1].startswith("no plan: ")
    assert result.status == "no_plan"


def test_a_compensated_run_tells_the_compensation() -> None:
    """A run that gives up on its goal for the safe goal (#143) says so."""
    from collections import Counter

    from tests.integration.test_compensation import START, _booking, _goal

    result = GoapGraph(_booking(Counter())).invoke(_goal(), dict(START))

    assert result.narrative() == [
        "plan: charge_card → reserve_table → confirm (cost 3)",
        "confirm failed: venue closed",
        "re-plan (compensation): refund_card → release_table (cost 2)",
        "compensated: reached the safe goal after no_plan",
    ]


def test_the_plan_log_survives_a_checkpoint_round_trip() -> None:
    import json

    from langgoap import rehydrate_state
    from langgoap.graph.state import GoapResult

    graph = GoapGraph(_catalog(), effect_mode="merged")
    compiled = graph.compile()
    raw = compiled.invoke(graph.initial_state(GoalSpec({"published": True}), {}))

    # JSON-native: it survives any serializer unchanged...
    assert raw["plan_log"] == json.loads(json.dumps(raw["plan_log"]))
    # ...and the narrative reads from the raw channel form as from the typed one.
    typed = GoapResult(rehydrate_state(raw, _catalog()))
    assert typed["plan_log"] == raw["plan_log"]
    assert typed.narrative() == EXPECTED


def test_a_fresh_start_on_a_thread_clears_the_log() -> None:
    graph = GoapGraph(_catalog(), effect_mode="merged", goal={"published": True})
    graph.start({}, thread_id="t")
    again = graph.start({}, thread_id="t", fresh=True)

    assert again is not None
    assert [e["actions"][0] for e in again["plan_log"]] == ["fetch", "summarize_slow"]


def test_plan_run_prints_the_narrative(tmp_path: Path) -> None:
    from langgoap.cli.main import cli

    module = tmp_path / "story_domain.py"
    module.write_text(
        "from langgoap import GoalSpec, goap_action\n"
        "@goap_action(effects={'has_data': True})\n"
        "def fetch(s): return {'has_data': True, 'data': [1, 2, 3]}\n"
        "@goap_action(preconditions={'has_data': True}, effects={'has_summary': True}, cost=1)\n"
        "def summarize_fast(s): raise RuntimeError('rate limited')\n"
        "@goap_action(preconditions={'has_data': True}, effects={'has_summary': True}, cost=5)\n"
        "def summarize_slow(s): return {'has_summary': True, 'summary': sum(s['data'])}\n"
        "@goap_action(preconditions={'has_summary': True}, effects={'published': True})\n"
        "def publish(s): return {'published': True, 'url': 'http://x'}\n"
        "ACTIONS = [fetch, summarize_fast, summarize_slow, publish]\n"
        "GOAL = GoalSpec({'published': True})\n"
    )
    import sys

    sys.path.insert(0, str(tmp_path))
    try:
        out = CliRunner().invoke(
            cli, ["plan", "story_domain:ACTIONS", "story_domain:GOAL", "--run"]
        )
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop("story_domain", None)

    assert out.exit_code == 0, out.output
    for line in EXPECTED[1:]:
        assert line in out.output


def test_the_readme_quickstart_runs_without_a_key_and_prints_the_story() -> None:
    text = README.read_text()
    match = re.search(
        r"<!-- quickstart-no-key -->\s*```python\n(.*?)```", text, flags=re.S
    )
    assert match, "README must carry the no-key quickstart block"
    source = match.group(1)
    assert len(source.strip().splitlines()) <= 25
    assert "ChatOpenAI" not in source and "API_KEY" not in source

    printed = io.StringIO()
    with contextlib.redirect_stdout(printed), warnings.catch_warnings():
        # The first thing a reader runs must not use a deprecated spelling.
        warnings.simplefilter("error", DeprecationWarning)
        # Dependencies' own deprecations (e.g. langchain_core on Python 3.14)
        # are not the snippet's fault.
        warnings.filterwarnings(
            "default", category=DeprecationWarning, module=r"(langchain|langgraph)"
        )
        exec(compile(source, "README.md", "exec"), {"__name__": "readme"})

    for line in EXPECTED:
        assert line in printed.getvalue()
