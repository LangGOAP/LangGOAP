#!/usr/bin/env python3
"""Generate ``llms.txt`` and ``llms-full.txt`` for the docs site (issue #150).

``llms.txt`` follows https://llmstxt.org: a title, a one-line summary, then
Markdown link lists, here the docs pages and every public symbol with the
first line of its docstring.  ``llms-full.txt`` is the full text a coding
assistant needs without scraping HTML: the concepts guide, the examples
index and, for every symbol in the API reference (the core in
``langgoap.__all__``, then the names documented under their module), its
module, signature and docstring, grouped as in the API reference.

Both are written to ``docs/_llms/``; ``conf.py`` lists it in
``html_extra_path`` so Sphinx copies them to the root of the built site.

Usage:
    python docs/generate_llms_txt.py              # write docs/_llms/
    python docs/generate_llms_txt.py OUT_DIR      # write elsewhere
"""

from __future__ import annotations

import enum
import inspect
import sys
import typing
from pathlib import Path
from typing import Any

import typing_extensions

DOCS_DIR = Path(__file__).resolve().parent
if str(DOCS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(DOCS_DIR.parent))

from docs.generate_api_index import (  # noqa: E402
    INIT_FILE,
    is_constant,
    module_groups,
    parse_groups,
)

#: Where the published pages live; links in llms.txt are absolute.
BASE_URL = "https://langgoap.github.io/LangGOAP/main/"
TARGET = DOCS_DIR / "_llms"

SUMMARY = (
    "Goal-Oriented Action Planning for LangGraph: a goal and a set of "
    "actions (or LangChain tools) become a compiled StateGraph that plans "
    "with A* (optionally refined by OR-Tools CP-SAT), executes, observes "
    "and replans on failure, with JSON-native state that works with any "
    "LangGraph checkpointer."
)

DOC_PAGES = [
    ("Overview and quickstart", "index.md", "index.html"),
    ("Concepts", "concepts/index.md", "concepts/index.html"),
    ("Examples", "examples/index.md", "examples/index.html"),
    ("API reference", "api/index.md", "api/index.html"),
]


def _doc(name: str, obj: Any) -> str:
    """*obj*'s docstring, or ``""`` for a constant that only has its type's."""
    doc = inspect.getdoc(obj) or ""
    if is_constant(name) and doc == inspect.getdoc(type(obj)):
        return ""
    return doc.strip()


def _first_line(name: str, obj: Any) -> str:
    doc = _doc(name, obj)
    return doc.splitlines()[0] if doc else ""


def _annotation(annotation: Any) -> str:
    # ``from __future__ import annotations`` leaves annotations as strings
    # (or, in a TypedDict, forward references); print them bare.
    if isinstance(annotation, typing.ForwardRef):
        return annotation.__forward_arg__
    if isinstance(annotation, str):
        return annotation.strip("'\"")
    return inspect.formatannotation(annotation)


def _is_typeddict(obj: Any) -> bool:
    return typing.is_typeddict(obj) or typing_extensions.is_typeddict(obj)


def _class_header(name: str, obj: type) -> str | None:
    """A ``class`` line for classes that are not built by calling them.

    Protocols and TypedDicts have no constructor of their own, so their
    ``__init__`` signature (``*args, **kwargs``) would be misleading;
    a TypedDict is shown with its keys instead.  An enum is looked up by
    value rather than constructed, so it is shown with its members.
    """
    if issubclass(obj, enum.Enum):
        bases = ", ".join(base.__name__ for base in obj.__bases__)
        members = "".join(
            f"\n    {member.name} = {member.value!r}" for member in obj
        )
        return f"class {name}({bases}):{members}"
    if _is_typeddict(obj):
        total = "" if getattr(obj, "__total__", True) else ", total=False"
        fields = "".join(
            f"\n    {key}: {_annotation(value)}"
            for key, value in obj.__annotations__.items()
        )
        return f"class {name}(TypedDict{total}):{fields}"
    if getattr(obj, "_is_protocol", False):
        return f"class {name}(Protocol)"
    return None


def _signature(name: str, obj: Any) -> str:
    """``name(params) -> return`` with annotations as written in the source.

    Classes show their constructor's parameters; Protocols and TypedDicts
    a ``class`` line; type aliases their definition; constants nothing.
    """
    if inspect.isclass(obj):
        header = _class_header(name, obj)
        if header is not None:
            return header
    elif typing.get_origin(obj) is not None:
        return f"{name} = {_annotation(obj)}"
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return ""
    params: list[str] = []
    star_written = False
    positional_only = False
    for param in sig.parameters.values():
        if positional_only and param.kind is not param.POSITIONAL_ONLY:
            params.append("/")
        positional_only = param.kind is param.POSITIONAL_ONLY
        if param.kind is param.VAR_POSITIONAL:
            star_written = True
        elif param.kind is param.KEYWORD_ONLY and not star_written:
            params.append("*")
            star_written = True
        text = {
            param.VAR_POSITIONAL: f"*{param.name}",
            param.VAR_KEYWORD: f"**{param.name}",
        }.get(param.kind, param.name)
        if param.annotation is not param.empty:
            text += f": {_annotation(param.annotation)}"
        if param.default is not param.empty:
            text += f" = {param.default!r}"
        params.append(text)
    if positional_only:
        params.append("/")
    returns = ""
    if not inspect.isclass(obj) and sig.return_annotation is not sig.empty:
        returns = f" -> {_annotation(sig.return_annotation)}"
    return f"{name}({', '.join(params)}){returns}"


#: One API reference entry: (label, dotted path, short name, object).  The
#: label is the short name for a core export and the dotted path otherwise.
Entry = tuple[str, str, str, Any]


def api_sections(groups: list[tuple[str, list[str]]]) -> list[tuple[str, list[Entry]]]:
    """The API reference's sections: the core groups, then one per module."""
    import importlib

    import langgoap

    sections: list[tuple[str, list[Entry]]] = [
        (title, [(n, f"langgoap.{n}", n, getattr(langgoap, n)) for n in names])
        for title, names in groups
    ]
    for module, attributes in module_groups():
        home = importlib.import_module(module)
        sections.append(
            (
                module,
                [
                    (f"{module}.{a}", f"{module}.{a}", a, getattr(home, a))
                    for a in attributes
                ],
            )
        )
    return sections


def _api_url(name: str, path: str) -> str:
    """The page that documents *path* (whose last segment is *name*).

    ``generate_api_index`` gives classes and functions an autosummary page
    but lists constants as bullets on the API index, so link those there.
    """
    if is_constant(name):
        return f"{BASE_URL}api/index.html"
    return f"{BASE_URL}api/generated/{path}.html"


def render_index(groups: list[tuple[str, list[str]]]) -> str:
    parts = [
        "# LangGOAP",
        "",
        f"> {SUMMARY}",
        "",
        "Names in the core sections are importable from the top-level "
        "`langgoap` package; the others from the module shown. Preconditions, effects and goal conditions are equality matches on "
        "hashable values.",
        "",
        "## Docs",
        "",
    ]
    parts.extend(f"- [{title}]({BASE_URL}{url})" for title, _, url in DOC_PAGES)
    parts += ["", f"- [Full text for LLMs]({BASE_URL}llms-full.txt)", ""]
    for title, entries in api_sections(groups):
        parts += [f"## API: {title}", ""]
        for label, path, name, obj in entries:
            line = _first_line(name, obj)
            suffix = f": {line}" if line else ""
            parts.append(f"- [{label}]({_api_url(name, path)}){suffix}")
        parts.append("")
    return "\n".join(parts)


def render_full(groups: list[tuple[str, list[str]]]) -> str:
    parts = [f"# LangGOAP\n\n> {SUMMARY}\n"]
    for title, source, _ in DOC_PAGES[1:3]:
        text = (DOCS_DIR / source).read_text(encoding="utf-8")
        parts.append(f"\n<!-- {source} -->\n\n{text.strip()}\n")
    parts.append("\n# API reference\n")
    for title, entries in api_sections(groups):
        parts.append(f"\n## {title}\n")
        for _, path, name, obj in entries:
            module = inspect.getmodule(obj)
            parts.append(f"\n### {path}\n")
            if module is not None:
                parts.append(f"\nDefined in `{module.__name__}`.\n")
            signature = _signature(name, obj)
            if signature:
                parts.append(f"\n```python\n{signature}\n```\n")
            doc = _doc(name, obj)
            if doc:
                parts.append(f"\n{doc}\n")
            elif is_constant(name):
                parts.append(f"\nConstant of type `{type(obj).__name__}`.\n")
    return "".join(parts)


def build(out_dir: Path = TARGET) -> None:
    """Write ``llms.txt`` and ``llms-full.txt`` into *out_dir*."""
    groups = parse_groups(INIT_FILE.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "llms.txt").write_text(render_index(groups), encoding="utf-8")
    (out_dir / "llms-full.txt").write_text(render_full(groups), encoding="utf-8")


def main(argv: list[str]) -> int:
    out_dir = Path(argv[1]) if len(argv) > 1 else TARGET
    build(out_dir)
    print(f"wrote {out_dir / 'llms.txt'} and {out_dir / 'llms-full.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
