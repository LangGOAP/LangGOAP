"""The keyword arguments every on-ramp forwards to :meth:`GoapGraph.compile`.

Shared by :func:`~langgoap.integrations.prebuilt.create_goap_agent`,
:meth:`~langgoap.integrations.subgraph.GoapSubgraph.compile` and
:func:`~langgoap.integrations.subgraph.add_goap_subgraph`, so a typo or a
``GoapGraph.__init__`` option passed through ``**compile_kwargs`` raises the
same ``TypeError`` naming both option sets everywhere (issue #19).
"""

from __future__ import annotations

from typing import Any

#: Keyword arguments that :meth:`GoapGraph.compile` accepts.  Anything else
#: passed through ``**compile_kwargs`` is a typo or a ``GoapGraph.__init__``
#: option that must be passed by its explicit name.
from langgoap.graph.options import COMPILE_OPTIONS  # noqa: E402  (one definition)


def _check_compile_kwargs(func_name: str, compile_kwargs: dict[str, Any]) -> None:
    unknown = sorted(set(compile_kwargs) - COMPILE_OPTIONS)
    if unknown:
        raise TypeError(
            f"{func_name}() got an unexpected keyword argument "
            f"{unknown[0]!r}. Compile options are "
            f"{sorted(COMPILE_OPTIONS)}; GoapGraph options go in "
            "GoapOptions (options=...) or as keywords where the on-ramp "
            "accepts them."
        )


__all__ = ["COMPILE_OPTIONS", "_check_compile_kwargs"]
