"""Command-line entry point.

This is a stub: without a command it reports a usage error. The commands ``init``,
``update``, ``status``, ``check-update``, ``serve`` and the debug commands are added
in iteration It13.
"""

from __future__ import annotations

import typer

app = typer.Typer(
    name="dicom-docs-mcp",
    help="MCP server that gives AI agents offline access to the DICOM Standard.",
    invoke_without_command=True,
    no_args_is_help=False,
)


@app.callback()
def _root(ctx: typer.Context) -> None:
    """Report a usage error (stderr, exit code 2) when no command is given."""
    if ctx.invoked_subcommand is None:
        ctx.fail("Missing command.")


def main() -> None:
    """Console-script entry point."""
    app()
