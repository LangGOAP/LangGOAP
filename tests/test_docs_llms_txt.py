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
from docs.generate_api_index import module_groups
from docs.generate_llms_txt import BASE_URL, build
from langgoap.tracing import NullTracer

PUBLIC = sorted(set(langgoap.__all__) - {"__version__"})
#: ``(module, attribute)`` for every name documented under its module.
BY_MODULE = [(module, a) for module, attributes in module_groups() for a in attributes]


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
    for module, name in BY_MODULE:
        assert re.search(rf"^- \[{re.escape(module)}\.{name}\]\(.*\)", text, re.M)


def test_the_full_text_documents_every_public_symbol(out: Path) -> None:
    text = (out / "llms-full.txt").read_text(encoding="utf-8")

    for name in PUBLIC:
        assert f"### langgoap.{name}" in text, name
    for module, name in BY_MODULE:
        assert f"### {module}.{name}\n" in text, name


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


def _generated_pages() -> set[str]:
    """Site paths Sphinx builds for the docs and the API reference."""
    from docs.generate_api_index import INIT_FILE, parse_groups, render

    docs = Path(__file__).parents[1] / "docs"
    pages = {
        md.relative_to(docs).with_suffix(".html").as_posix()
        for md in docs.rglob("*.md")
        if "_build" not in md.parts
    }
    api_index = render(parse_groups(INIT_FILE.read_text(encoding="utf-8")))
    # Only names in an autosummary block get a page under api/generated/.
    for block in re.findall(r"\.\. autosummary::\n(.*?)```", api_index, re.S):
        pages.update(
            f"api/generated/{name}.html"
            for name in re.findall(r"^\s+(langgoap(?:\.\w+)+)$", block, re.M)
        )
    return pages


def test_every_link_in_the_index_points_at_a_generated_page(out: Path) -> None:
    text = (out / "llms.txt").read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)]+)\)", text)
    pages = _generated_pages() | {"llms-full.txt"}  # written next to llms.txt

    assert len(links) > len(PUBLIC) + len(BY_MODULE)
    for link in links:
        assert link.startswith(BASE_URL), link
        assert link[len(BASE_URL) :] in pages, link


def test_constants_link_to_the_api_index_with_their_own_description(
    out: Path,
) -> None:
    import importlib

    text = (out / "llms.txt").read_text(encoding="utf-8")
    constants = [(module, name) for module, name in BY_MODULE if name.upper() == name]

    assert constants
    for module, name in constants:
        label = f"{module}.{name}"
        line = next(l for l in text.splitlines() if l.startswith(f"- [{label}]"))
        assert f"({BASE_URL}api/index.html)" in line, line
        value = getattr(importlib.import_module(module), name)
        type_doc = inspect.getdoc(type(value)) or ""
        if type_doc:
            assert type_doc.splitlines()[0] not in line, line


@pytest.mark.parametrize(
    "path",
    [
        "langgoap.PlanningTracer",
        "langgoap.conditions.ConditionResolver",
        "langgoap.GoapState",
        "langgoap.actions.EffectFunction",
    ],
)
def test_no_signature_claims_args_and_kwargs_that_do_not_exist(path: str) -> None:
    import importlib

    from docs.generate_llms_txt import _signature

    module, _, name = path.rpartition(".")
    obj = getattr(importlib.import_module(module), name)
    assert "*args, **kwargs" not in _signature(name, obj)


def test_protocols_print_as_protocol_classes() -> None:
    from docs.generate_llms_txt import _signature

    assert _signature("PlanningTracer", langgoap.PlanningTracer) == (
        "class PlanningTracer(Protocol)"
    )


def test_typed_dicts_print_their_fields() -> None:
    from docs.generate_llms_txt import _signature

    text = _signature("GoapState", langgoap.GoapState)

    assert text.startswith("class GoapState(TypedDict, total=False):")
    assert "\n    world_state: dict[str, Any]" in text
    assert "\n    status: str" in text


def test_callable_aliases_print_their_definition() -> None:
    from docs.generate_llms_txt import _signature
    from langgoap.actions import EffectFunction

    assert _signature("EffectFunction", EffectFunction).startswith(
        "EffectFunction = Callable["
    )


def test_classes_without_an_init_print_an_empty_call() -> None:
    from docs.generate_llms_txt import _signature

    assert _signature("NullTracer", NullTracer) == "NullTracer()"


def test_positional_only_parameters_keep_their_slash() -> None:
    from docs.generate_llms_txt import _signature

    def f(a: int, b: str = "x", /, c: float = 1.0, *, d: bool = False) -> None:
        pass

    class C:
        def __init__(self, a: int, /, b: int) -> None:
            pass

    assert _signature("f", f) == (
        "f(a: int, b: str = 'x', /, c: float = 1.0, *, d: bool = False) -> None"
    )
    assert _signature("C", C) == "C(a: int, /, b: int)"


def test_enums_print_their_members() -> None:
    from docs.generate_llms_txt import _signature

    text = _signature("GuardSeverity", langgoap.GuardSeverity)

    assert text.startswith("class GuardSeverity(")
    for member in langgoap.GuardSeverity:
        assert f"\n    {member.name} = {member.value!r}" in text
