"""The API reference is generated from ``langgoap.__all__`` (issue #66).

``docs/api/index.md`` used to be a hand-written list that named 63 of the
146 public symbols and called itself the "v0.1.0 surface".  It is now the
output of ``docs/generate_api_index.py``, which reads the grouping comments
inside ``langgoap/__init__.py``'s ``__all__``; these tests fail when the
committed page and the generator disagree, or when a public name is not
documented.
"""

from __future__ import annotations

import re
from pathlib import Path

import langgoap
from docs.generate_api_index import (
    INIT_FILE,
    MODULE_ONLY,
    TARGET,
    parse_groups,
    render,
)

ROOT = Path(__file__).resolve().parents[1]


def _documented(markdown: str) -> set[str]:
    """Dotted paths on autosummary lines plus constants listed as bullets."""
    summary = re.findall(r"^\s+(langgoap(?:\.\w+)+)$", markdown, re.M)
    constants = re.findall(r"^- `(langgoap(?:\.\w+)+)`", markdown, re.M)
    return set(summary) | set(constants)


class TestGeneratedApiIndex:
    def test_committed_page_matches_the_generator(self) -> None:
        expected = render(parse_groups(INIT_FILE.read_text(encoding="utf-8")))
        assert (
            TARGET.read_text(encoding="utf-8") == expected
        ), "run `python docs/generate_api_index.py`"

    def test_every_public_name_is_documented_once(self) -> None:
        markdown = TARGET.read_text(encoding="utf-8")
        from langgoap._moved import MOVED

        core = {f"langgoap.{n}" for n in langgoap.__all__} - {"langgoap.__version__"}
        moved = set()
        for name, home in MOVED.items():
            module, _, attribute = home.partition(":")
            moved.add(f"{module}.{attribute or name}")
        module_only = {
            f"{module}.{attribute}"
            for module, attributes in MODULE_ONLY.items()
            for attribute in attributes
        }
        assert _documented(markdown) == core | moved | module_only
        entries = re.findall(r"^\s+langgoap(?:\.\w+)+$", markdown, re.M)
        assert len(entries) == len(set(entries))

    def test_module_only_names_resolve_and_have_no_shim(self) -> None:
        """Names first exported in 0.5 live only in their module: never
        exported from the top level, they need no deprecation shim."""
        import importlib

        from langgoap._moved import MOVED

        for module, attributes in MODULE_ONLY.items():
            home = importlib.import_module(module)
            for attribute in attributes:
                assert attribute in getattr(
                    home, "__all__", vars(home)
                ), f"{module}.{attribute}"
                assert attribute not in MOVED
                assert attribute not in langgoap.__all__
                assert not hasattr(langgoap, attribute), attribute

    def test_constants_are_listed_not_autosummarised(self) -> None:
        """Instances such as ``FIRE_ONCE`` would duplicate their class's attribute
        descriptions on a stub page, so they are listed with their type instead."""
        markdown = TARGET.read_text(encoding="utf-8")
        assert "- `langgoap.qos.FIRE_ONCE` (`ActionQos`)" in markdown
        assert "- `langgoap.planner.utility.NIRVANA_NAME` (`str`)" in markdown
        assert not re.search(
            r"^\s+langgoap(?:\.\w+)*\.[A-Z][A-Z0-9_]*$", markdown, re.M
        )

    def test_groups_follow_the_comment_headers(self) -> None:
        groups = parse_groups(INIT_FILE.read_text(encoding="utf-8"))
        titles = [title for title, _ in groups]
        assert titles[0] == "Package"
        assert "Planning" in titles
        assert all(names for _, names in groups)

    def test_no_stale_version_claim(self) -> None:
        assert "v0.1.0" not in TARGET.read_text(encoding="utf-8")
