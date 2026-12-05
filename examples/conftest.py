"""Run the published notebooks with ``pytest --nbmake examples`` (#136).

A notebook that calls a real model declares the environment variables it
needs in its metadata::

    "metadata": {"langgoap": {"requires_env": ["OPENAI_API_KEY"]}}

Such a notebook is marked ``api``, like the tests that call real APIs, so
``make test-notebooks`` (``-m "not api"``) deselects it; when it is
selected without its keys it is skipped with the missing names.  Keys are
read from the environment and from ``.env`` at the repository root, as the
notebooks themselves read them.

The integration test for each notebook stays the source of truth; this only
checks that the published notebook still runs.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")


def _required_env(notebook: Path) -> list[str]:
    metadata = json.loads(notebook.read_text(encoding="utf-8")).get("metadata", {})
    return list(metadata.get("langgoap", {}).get("requires_env", ()))


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    for item in items:
        if item.path.suffix != ".ipynb":
            continue
        required = _required_env(item.path)
        if not required:
            continue
        item.add_marker(pytest.mark.api)
        missing = [name for name in required if not os.environ.get(name)]
        if missing:
            item.add_marker(pytest.mark.skip(reason=f"needs {', '.join(missing)}"))
