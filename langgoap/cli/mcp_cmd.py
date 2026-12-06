"""``langgoap mcp`` command (issue #160)."""

from __future__ import annotations

import click


@click.command("mcp")
@click.option(
    "--transport",
    type=click.Choice(["stdio", "streamable-http"]),
    default="stdio",
    show_default=True,
    help="stdio for a coding assistant that launches the server; "
    "streamable-http to serve it over HTTP.",
)
def mcp(transport: str) -> None:
    """Serve the lint, dry-run planning and explain tools over MCP (stdio).

    Catalogs and goals are module:variable references resolved from the
    current directory, re-imported on every call. Needs the 'mcp' extra:
    pip install 'langgoap[mcp]'.
    """
    try:
        from langgoap.integrations.mcp import create_mcp_server

        server = create_mcp_server()
    except ImportError as exc:
        raise click.ClickException(str(exc)) from exc
    if transport == "stdio":
        server.run(transport="stdio")
    else:
        server.run(transport="streamable-http")
