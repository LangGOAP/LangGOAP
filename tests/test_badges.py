"""The README's MFCQI badge must show a number CI measured.

Until v0.2.0 the badge read a hand-maintained ``.github/badges/mfcqi.json``
that said ``0.90`` while CI measured ``0.81``.  The badge now comes from the
same gist as the coverage badge, written on every push to ``main`` by the
badge workflow from ``mfcqi badge langgoap`` output.  These tests pin that
wiring so the number cannot silently go stale again.

Every badge is served by something that answers well within the four
seconds GitHub's image proxy waits for a README image: the gist holds
finished SVGs, and nothing asks shields.io to look a value up (PyPI, the
GitHub API, a JSON endpoint), which on a cache miss often took longer and
left badges blank.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml  # type: ignore[import-untyped]

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
WORKFLOW = ROOT / ".github" / "workflows" / "coverage-gist.yml"
RELEASE = ROOT / ".github" / "workflows" / "release.yml"
STATIC_BADGE = ROOT / ".github" / "badges" / "mfcqi.json"
BADGE_ACTION = "schneegans/dynamic-badges-action"
GIST_RAW = re.compile(
    r"https://gist\.githubusercontent\.com/(?P<user>[^/]+)/(?P<gist>[0-9a-f]+)/raw/(?P<file>[\w.-]+)"
)


def _badge_steps() -> list[dict]:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    (job,) = workflow["jobs"].values()
    return job["steps"]


def _published(path: Path) -> set[str]:
    """The gist files a workflow's badge steps write."""
    workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {
        step["with"]["filename"]
        for job in workflow["jobs"].values()
        for step in job.get("steps", [])
        if step.get("uses", "").startswith(BADGE_ACTION)
    }


def _readme_badges() -> dict[str, str]:
    """Map README badge ``alt`` text to its image URL."""
    return {
        alt: src
        for src, alt in re.findall(
            r'<img src="([^"]+)" alt="([^"]+)"', README.read_text(encoding="utf-8")
        )
    }


def _gist_badges() -> dict[str, tuple[str, str]]:
    """Map README badge ``alt`` text to the (gist id, file) it reads."""
    found: dict[str, tuple[str, str]] = {}
    for match in re.finditer(
        r'<img src="([^"]+)" alt="([^"]+)"', README.read_text(encoding="utf-8")
    ):
        src, alt = match.groups()
        gist = GIST_RAW.search(src)
        if gist:
            found[alt] = (gist["gist"], gist["file"])
    return found


class TestNoHandMaintainedBadge:
    def test_static_badge_file_is_gone(self) -> None:
        assert not STATIC_BADGE.exists(), "the MFCQI badge must not be a committed file"

    def test_readme_reads_no_badge_from_the_repository_tree(self) -> None:
        assert ".github/badges/" not in README.read_text(encoding="utf-8")


class TestReadmeBadge:
    def test_mfcqi_badge_reads_the_coverage_gist(self) -> None:
        badges = _gist_badges()
        assert badges["MFCQI Score"][1] == "langgoap-mfcqi.svg"
        assert (
            badges["MFCQI Score"][0] == badges["Coverage"][0]
        ), "both badges share one gist"

    def test_every_gist_badge_is_a_file_a_workflow_publishes(self) -> None:
        files = {file for _, file in _gist_badges().values()}
        assert files == {
            "langgoap-coverage.svg",
            "langgoap-mfcqi.svg",
            "langgoap-python.svg",
            "langgoap-pypi.svg",
        }
        assert files <= _published(WORKFLOW) | _published(RELEASE)
        assert all(file.endswith(".svg") for file in files), "finished SVGs only"

    def test_no_badge_asks_shields_to_look_a_value_up(self) -> None:
        for alt, src in _readme_badges().items():
            if src.startswith("https://img.shields.io/"):
                assert src.startswith(
                    "https://img.shields.io/badge/"
                ), f"{alt}: a shields lookup is too slow for GitHub's image proxy"

    def test_workflow_badges_come_from_github(self) -> None:
        badges = _readme_badges()
        for alt, workflow in (("Tests", "test.yml"), ("Docs", "docs.yml")):
            assert badges[alt].startswith(
                f"https://github.com/LangGOAP/LangGOAP/actions/workflows/{workflow}/badge.svg"
            )


class TestBadgeWorkflow:
    def test_mfcqi_badge_is_published_from_mfcqi_output(self) -> None:
        steps = _badge_steps()
        (compute,) = [s for s in steps if s.get("id") == "mfcqi"]
        assert "python -m mfcqi badge langgoap -f json" in compute["run"]
        (publish,) = [
            s
            for s in steps
            if s.get("uses", "").startswith(BADGE_ACTION)
            and s["with"]["filename"] == "langgoap-mfcqi.svg"
        ]
        assert publish["with"]["label"] == "MFCQI"
        assert publish["with"]["message"] == "${{ steps.mfcqi.outputs.message }}"
        assert publish["with"]["color"] == "${{ steps.mfcqi.outputs.color }}"

    def test_mfcqi_badge_is_published_before_the_test_suite_runs(self) -> None:
        """A failing test must not leave a stale quality number on the README."""
        names = [s.get("name", "") for s in _badge_steps()]
        assert names.index("Create MFCQI Badge") < names.index(
            "Run tests with coverage"
        )

    def test_coverage_badge_still_published(self) -> None:
        steps = _badge_steps()
        filenames = {
            s["with"]["filename"]
            for s in steps
            if s.get("uses", "").startswith(BADGE_ACTION)
        }
        assert filenames == {
            "langgoap-coverage.svg",
            "langgoap-mfcqi.svg",
            "langgoap-python.svg",
        }

    def test_python_versions_badge_reads_the_classifiers(self) -> None:
        (read,) = [s for s in _badge_steps() if s.get("id") == "pyversions"]
        assert "pyproject.toml" in read["run"]
        assert "Programming Language :: Python :: 3." in read["run"]

    def test_release_publishes_the_version_it_released(self) -> None:
        workflow = yaml.safe_load(RELEASE.read_text(encoding="utf-8"))
        steps = workflow["jobs"]["publish-pypi"]["steps"]
        names = [s.get("name", "") for s in steps]
        (badge,) = [s for s in steps if s.get("uses", "").startswith(BADGE_ACTION)]
        assert badge["with"]["filename"] == "langgoap-pypi.svg"
        assert badge["with"]["message"] == (
            "v${{ needs.verify-version.outputs.version }}"
        )
        assert names.index(badge["name"]) > names.index("Publish to production PyPI")


class TestMfcqiBadgeContract:
    def test_badge_json_has_the_fields_the_workflow_reads(self, tmp_path: Path) -> None:
        """``mfcqi badge -f json`` must keep emitting ``message`` and ``color``.

        UTF-8 mode is forced for the child: mfcqi 0.0.6 prints a tick mark
        after writing the JSON, which raises ``UnicodeEncodeError`` on a
        cp1252 stdout (Windows runners) even though the file is complete.
        """
        pytest.importorskip("mfcqi")
        pkg = tmp_path / "tiny"
        pkg.mkdir()
        (pkg / "__init__.py").write_text(
            '"""Tiny package."""\n\n\ndef add(a: int, b: int) -> int:\n    """Add."""\n    return a + b\n'
        )
        out = tmp_path / "badge.json"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "mfcqi",
                "badge",
                str(tmp_path),
                "-f",
                "json",
                "-o",
                str(out),
            ],
            capture_output=True,
            text=True,
            timeout=300,
            env={**os.environ, "PYTHONUTF8": "1"},
        )
        assert (
            proc.returncode == 0
        ), f"mfcqi badge failed:\n{proc.stdout}\n{proc.stderr}"
        badge = json.loads(out.read_text(encoding="utf-8"))
        assert badge["schemaVersion"] == 1
        assert re.fullmatch(r"\d\.\d\d( \(\w+\))?", badge["message"]), badge["message"]
        assert isinstance(badge["color"], str) and badge["color"]
