"""``make docs`` publishes llms.txt and llms-full.txt (issue #150).

``docs/generate_llms_txt.py`` writes an llmstxt.org index of the docs and
the public API (one line per symbol) and a full-text companion with the
concepts guide, the examples index and every public symbol's signature and
docstring, so coding assistants can use the API without scraping HTML.
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import pytest

import langgoap
from docs.generate_llms_txt import BASE_URL, build

PUBLIC = sorted(set(langgoap.__all__) - {"__version__"})


@pytest.fixture(scope="module")
def out(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("llms")
    build(directory)
    return directory


def test_both_files_are_written(out: Path) -> None:
    assert (out / "llms.txt").is_file()
    assert (out / "llms-full.txt").is_file()


def test_the_index_follows_the_llmstxt_shape(out: Path) -> None:
    text = (out / "llms.txt").read_text(encoding="utf-8")
    lines = text.splitlines()

    assert lines[0] == "# LangGOAP"
    assert lines[2].startswith("> ")
    assert re.search(r"^## Docs$", text, re.M)
    assert f"[Concepts]({BASE_URL}concepts/index.html)" in text


def test_the_index_names_every_public_symbol_with_a_description(out: Path) -> None:
    text = (out / "llms.txt").read_text(encoding="utf-8")

    for name in PUBLIC:
        assert re.search(rf"^- \[{name}\]\(.*\)", text, re.M), name


def test_the_full_text_documents_every_public_symbol(out: Path) -> None:
    text = (out / "llms-full.txt").read_text(encoding="utf-8")

    for name in PUBLIC:
        assert f"### langgoap.{name}" in text, name


def test_the_full_text_mentions_every_public_module(out: Path) -> None:
    text = (out / "llms-full.txt").read_text(encoding="utf-8")
    modules = {
        inspect.getmodule(getattr(langgoap, name)).__name__  # type: ignore[union-attr]
        for name in PUBLIC
        if inspect.getmodule(getattr(langgoap, name)) is not None
    }

    for module in sorted(m for m in modules if m.startswith("langgoap")):
        assert module in text, module


def test_the_full_text_carries_the_concepts_guide(out: Path) -> None:
    text = (out / "llms-full.txt").read_text(encoding="utf-8")
    concepts = (Path(__file__).parents[1] / "docs/concepts/index.md").read_text(
        encoding="utf-8"
    )

    first_heading = next(l for l in concepts.splitlines() if l.startswith("## "))
    assert first_heading in text


def test_a_docstring_reaches_the_full_text(out: Path) -> None:
    text = (out / "llms-full.txt").read_text(encoding="utf-8")

    assert inspect.getdoc(langgoap.GoapGraph).splitlines()[0] in text  # type: ignore[union-attr]


def test_sphinx_copies_the_files_to_the_site_root() -> None:
    conf = (Path(__file__).parents[1] / "docs/conf.py").read_text(encoding="utf-8")

    assert re.search(r'html_extra_path\s*=\s*\["_llms"\]', conf)
