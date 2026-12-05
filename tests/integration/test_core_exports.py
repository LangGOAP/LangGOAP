"""The top level exports a core API; everything else moved, with shims (#159).

``langgoap`` exported 166 names, from node classes to MCTS internals, so a
newcomer could not tell what the API was.  The top level now holds the
core set; every other former export resolves for one minor release through
a module ``__getattr__`` that warns with the new import path.
"""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
import warnings

import pytest

import langgoap
from langgoap._moved import MOVED


def test_the_core_set_is_small() -> None:
    assert 35 <= len(langgoap.__all__) <= 50
    assert not set(langgoap.__all__) & set(MOVED)


@pytest.mark.parametrize("name", sorted(MOVED))
def test_every_moved_name_resolves_with_a_warning(name: str) -> None:
    module, _, attribute = MOVED[name].partition(":")
    expected = getattr(importlib.import_module(module), attribute or name)
    with pytest.warns(DeprecationWarning, match=module) as record:
        value = getattr(langgoap, name)
    assert value is expected
    assert "#159" in str(record[0].message)
    assert not any(part.startswith("_") for part in module.split("."))


def test_from_import_warns_once_and_names_the_new_line() -> None:
    with pytest.warns(DeprecationWarning) as record:
        from langgoap import MaxCostPolicy  # noqa: F401
    # The import machinery asks twice; both point at this line with the same
    # text, so Python's default filter shows one warning.
    assert {(w.filename, w.lineno, str(w.message)) for w in record} == {
        (__file__, record[0].lineno, str(record[0].message))
    }
    assert "from langgoap.termination import MaxCostPolicy" in str(record[0].message)

    with pytest.warns(DeprecationWarning, match="import plan as pipeline_plan"):
        from langgoap import pipeline_plan  # noqa: F401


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
    """No deprecated name is used inside the package, so its own shims stay
    quiet.  Third-party deprecations (langsmith on Python 3.14) are not ours."""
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
