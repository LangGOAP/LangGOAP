"""The top level exports a core API; everything else lives in its module (#159).

``langgoap`` exported 166 names, from node classes to MCTS internals, so a
newcomer could not tell what the API was.  The top level now holds the
core set only; every other public name imports from its module, and the
old top-level spelling fails like any missing attribute.
"""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
import warnings

import pytest

import langgoap


def test_the_core_set_is_small() -> None:
    assert 35 <= len(langgoap.__all__) <= 50


@pytest.mark.parametrize(
    "module, name",
    [
        ("langgoap.termination", "MaxCostPolicy"),
        ("langgoap.planner.strategy", "LazyDecompositionStrategy"),
        ("langgoap.graph.nodes", "GoapPlanner"),
        ("langgoap.viz", "render_mermaid"),
    ],
)
def test_formerly_exported_names_live_only_in_their_module(
    module: str, name: str
) -> None:
    assert getattr(importlib.import_module(module), name) is not None
    assert not hasattr(langgoap, name)
    with pytest.raises(AttributeError, match=f"no attribute '{name}'"):
        getattr(langgoap, name)
    with pytest.raises(ImportError):
        exec(f"from langgoap import {name}", {})


def test_pipeline_plan_is_not_a_top_level_alias() -> None:
    from langgoap.planner.pipeline import plan as pipeline_plan

    assert not hasattr(langgoap, "pipeline_plan")
    assert langgoap.plan is not pipeline_plan


def test_core_names_do_not_warn() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for name in langgoap.__all__:
            getattr(langgoap, name)


def test_unknown_names_still_raise_attribute_error() -> None:
    with pytest.raises(AttributeError, match="no attribute 'NotAThing'"):
        langgoap.NotAThing  # noqa: B018
    with pytest.raises(ImportError):
        from langgoap import NotAThing  # type: ignore[attr-defined]  # noqa: F401


def test_dir_shows_the_core() -> None:
    listed = set(dir(langgoap))
    assert set(langgoap.__all__) <= listed
    assert "MaxCostPolicy" not in listed


_RECORD_IMPORT_WARNINGS = """
import json, os, warnings
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    import langgoap
package = os.path.dirname(langgoap.__file__)
print(json.dumps([
    [w.filename, str(w.message)]
    for w in caught
    if issubclass(w.category, DeprecationWarning)
]))
print(package)
"""


def test_importing_the_package_warns_nothing() -> None:
    """The package itself raises no ``DeprecationWarning`` on import.
    Third-party deprecations (langsmith on Python 3.14) are not ours."""
    result = subprocess.run(
        [sys.executable, "-c", _RECORD_IMPORT_WARNINGS],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    caught_json, package = result.stdout.strip().splitlines()[-2:]
    ours = [
        (filename, message)
        for filename, message in json.loads(caught_json)
        if filename.startswith(package) or "from 'langgoap'" in message
    ]
    assert ours == [], ours
