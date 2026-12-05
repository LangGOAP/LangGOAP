#!/usr/bin/env python3
"""Generate ``llms.txt`` and ``llms-full.txt`` for the docs site (issue #150).

``llms.txt`` follows https://llmstxt.org: a title, a one-line summary, then
Markdown link lists, here the docs pages and every public symbol with the
first line of its docstring.  ``llms-full.txt`` is the full text a coding
assistant needs without scraping HTML: the concepts guide, the examples
index and, for every symbol in ``langgoap.__all__``, its module, signature
and docstring, grouped as in the API reference.

Both are written to ``docs/_llms/``; ``conf.py`` lists it in
``html_extra_path`` so Sphinx copies them to the root of the built site.

Usage:
    python docs/generate_llms_txt.py              # write docs/_llms/
    python docs/generate_llms_txt.py OUT_DIR      # write elsewhere
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path
from typing import Any

DOCS_DIR = Path(__file__).resolve().parent
if str(DOCS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(DOCS_DIR.parent))

from docs.generate_api_index import INIT_FILE, parse_groups  # noqa: E402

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


def _first_line(obj: Any) -> str:
    doc = inspect.getdoc(obj) or ""
    return doc.strip().splitlines()[0] if doc.strip() else ""


def _annotation(annotation: Any) -> str:
    # ``from __future__ import annotations`` leaves annotations as strings;
    # print them bare rather than quoted.
    if isinstance(annotation, str):
        return annotation.strip("'\"")
    return inspect.formatannotation(annotation)


def _signature(name: str, obj: Any) -> str:
    """``name(params) -> return`` with annotations as written in the source."""
    target = obj.__init__ if inspect.isclass(obj) else obj
    try:
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return ""
    params: list[str] = []
    star_written = False
    for param in sig.parameters.values():
        if inspect.isclass(obj) and param.name == "self":
            continue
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
    returns = ""
    if not inspect.isclass(obj) and sig.return_annotation is not sig.empty:
        returns = f" -> {_annotation(sig.return_annotation)}"
    return f"{name}({', '.join(params)}){returns}"


def _api_url(name: str) -> str:
    return f"{BASE_URL}api/generated/langgoap.{name}.html"


def render_index(groups: list[tuple[str, list[str]]]) -> str:
    import langgoap

    parts = [
        "# LangGOAP",
        "",
        f"> {SUMMARY}",
        "",
        "Every name below is importable from the top-level `langgoap` package. "
        "Preconditions, effects and goal conditions are equality matches on "
        "hashable values.",
        "",
        "## Docs",
        "",
    ]
    parts.extend(f"- [{title}]({BASE_URL}{url})" for title, _, url in DOC_PAGES)
    parts += ["", f"- [Full text for LLMs]({BASE_URL}llms-full.txt)", ""]
    for title, names in groups:
        parts += [f"## API: {title}", ""]
        for name in names:
            line = _first_line(getattr(langgoap, name))
            suffix = f": {line}" if line else ""
            parts.append(f"- [{name}]({_api_url(name)}){suffix}")
        parts.append("")
    return "\n".join(parts)


def render_full(groups: list[tuple[str, list[str]]]) -> str:
    import langgoap

    parts = [f"# LangGOAP\n\n> {SUMMARY}\n"]
    for title, source, _ in DOC_PAGES[1:3]:
        text = (DOCS_DIR / source).read_text(encoding="utf-8")
        parts.append(f"\n<!-- {source} -->\n\n{text.strip()}\n")
    parts.append("\n# API reference\n")
    for title, names in groups:
        parts.append(f"\n## {title}\n")
        for name in names:
            obj = getattr(langgoap, name)
            module = inspect.getmodule(obj)
            parts.append(f"\n### langgoap.{name}\n")
            if module is not None:
                parts.append(f"\nDefined in `{module.__name__}`.\n")
            signature = _signature(name, obj)
            if signature:
                parts.append(f"\n```python\n{signature}\n```\n")
            doc = inspect.getdoc(obj)
            if doc and not (name.isupper() and doc == inspect.getdoc(type(obj))):
                parts.append(f"\n{doc.strip()}\n")
            elif name.isupper():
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
