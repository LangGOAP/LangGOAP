"""The Agent Skills shipped in ``skills/`` stay valid and runnable (#149).

Each skill is a directory with a ``SKILL.md`` in the open Agent Skills
format (YAML front matter with ``name`` and ``description``, then
Markdown) that coding assistants load.  Skills that sprawl or go stale stop
being reused, so this test keeps them small and executes every Python block
in each one, in order, in one namespace, with no API key.
"""

from __future__ import annotations

import contextlib
import io
import re
import warnings
from pathlib import Path

import pytest

SKILLS = Path(__file__).resolve().parents[2] / "skills"
NAMES = sorted(p.name for p in SKILLS.iterdir() if (p / "SKILL.md").is_file())
MAX_LINES = 250


def _front_matter(text: str) -> dict[str, str]:
    match = re.match(r"---\n(.*?)\n---\n", text, flags=re.S)
    assert match, "SKILL.md must open with YAML front matter"
    fields: dict[str, str] = {}
    for line in match.group(1).splitlines():
        key, _, value = line.partition(":")
        fields[key.strip()] = value.strip()
    return fields


def test_both_skills_exist() -> None:
    assert NAMES == ["langgoap-authoring", "stategraph-to-langgoap"]


@pytest.mark.parametrize("name", NAMES)
def test_front_matter_follows_the_agent_skills_format(name: str) -> None:
    text = (SKILLS / name / "SKILL.md").read_text(encoding="utf-8")
    fields = _front_matter(text)

    assert fields["name"] == name  # must match the directory
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", name) and len(name) <= 64
    assert 0 < len(fields["description"]) <= 1024
    assert "Use when" in fields["description"]  # says when to load it


@pytest.mark.parametrize("name", NAMES)
def test_skills_stay_small(name: str) -> None:
    lines = (SKILLS / name / "SKILL.md").read_text(encoding="utf-8").splitlines()
    assert len(lines) <= MAX_LINES


@pytest.mark.parametrize("name", NAMES)
def test_every_code_block_runs(name: str) -> None:
    text = (SKILLS / name / "SKILL.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", text, flags=re.S)
    assert blocks, "a skill should show runnable code"

    namespace: dict[str, object] = {"__name__": f"skill_{name}"}
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed), warnings.catch_warnings():
        # A skill teaches current spellings, never a deprecated alias.
        warnings.simplefilter("error", DeprecationWarning)
        # Dependencies' own deprecations (e.g. langchain_core on Python 3.14)
        # are not the snippet's fault.
        warnings.filterwarnings(
            "default", category=DeprecationWarning, module=r"(langchain|langgraph)"
        )
        for index, block in enumerate(blocks):
            exec(compile(block, f"{name}/SKILL.md#block{index}", "exec"), namespace)
    assert "API_KEY" not in text  # nothing here needs a key
