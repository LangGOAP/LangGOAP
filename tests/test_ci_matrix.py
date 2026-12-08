"""The test workflow's matrix: full on pull requests, trimmed macOS on main.

GitHub's hosted macOS runners are often short of capacity; a job that is
never acquired is cancelled, which marks the run, and the README's tests
badge, failed with no test failing.  Pushes to ``main`` therefore run macOS
on the oldest and newest supported Python only, while pull requests keep the
full matrix.  GitHub evaluates the ``exclude`` expression; these tests
evaluate the same JSON for each event.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml  # type: ignore[import-untyped]

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "test.yml"
EXPRESSION = re.compile(
    r"^\$\{\{ github\.event_name == 'push' && fromJSON\('(?P<push>.*)'\)"
    r" \|\| fromJSON\('(?P<other>.*)'\) \}\}$"
)


def _matrix() -> dict:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    return workflow["jobs"]["test"]["strategy"]["matrix"]


def _jobs(event: str) -> set[tuple[str, str]]:
    matrix = _matrix()
    match = EXPRESSION.match(matrix["exclude"])
    assert match, matrix["exclude"]
    excluded = json.loads(match["push" if event == "push" else "other"])
    dropped = {(e["os"], e["python-version"]) for e in excluded}
    return {
        (os, py)
        for os in matrix["os"]
        for py in matrix["python-version"]
        if (os, py) not in dropped
    }


def test_pull_requests_run_the_full_matrix() -> None:
    matrix = _matrix()
    assert len(_jobs("pull_request")) == len(matrix["os"]) * len(
        matrix["python-version"]
    )


def test_pushes_run_macos_on_the_oldest_and_newest_python_only() -> None:
    versions = _matrix()["python-version"]
    oldest, newest = versions[0], versions[-1]
    jobs = _jobs("push")
    assert {py for os, py in jobs if os == "macos-latest"} == {oldest, newest}
    for os in ("ubuntu-latest", "windows-latest"):
        assert {py for o, py in jobs if o == os} == set(versions)


def test_the_supported_pythons_match_the_classifiers() -> None:
    """A version added to the classifiers must reach the matrix (and so the
    macOS 'newest' slot), not only the badge."""
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    classified = re.findall(r'"Programming Language :: Python :: (3\.\d+)"', text)
    assert _matrix()["python-version"] == classified
