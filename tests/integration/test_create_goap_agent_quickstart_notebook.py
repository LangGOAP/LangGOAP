"""The basics quickstart notebook runs top to bottom (#135).

It broke by reading a compiled agent's JSON history as typed objects.  This
runs its code cells in order, without a kernel, until #136 runs every
notebook in CI.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

NOTEBOOK = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "basics"
    / "create_goap_agent_quickstart.ipynb"
)


def _code_cells() -> list[str]:
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    return ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]


def test_the_quickstart_notebook_runs_and_reads_its_history() -> None:
    namespace: dict[str, Any] = {}
    for index, source in enumerate(_code_cells()):
        exec(compile(source, f"{NOTEBOOK.name}[{index}]", "exec"), namespace)

    assert namespace["result"]["status"] == "goal_achieved"
    assert namespace["executed"] == [
        "research_topic",
        "write_article",
        "publish_article",
    ]
