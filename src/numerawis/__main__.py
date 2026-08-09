"""Command-line entry point for Numerawis."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    """Build the Numerawis command-line argument parser.

    Returns
    -------
    argparse.ArgumentParser
        Configured command-line parser.
    """
    parser = argparse.ArgumentParser(
        prog="numerawis",
        description=(
            "Numerawis: computational mathematics and independent "
            "mathematical verification through MCP."
        ),
    )

    subparsers = parser.add_subparsers(
        dest="command",
        metavar="COMMAND",
    )

    serve_parser = subparsers.add_parser(
        "serve",
        help="Start the Numerawis MCP server.",
    )
    serve_parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="MCP transport to use.",
    )
    serve_parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host for Streamable HTTP transport.",
    )
    serve_parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port for Streamable HTTP transport.",
    )

    subparsers.add_parser(
        "version",
        help="Display the Numerawis version.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the Numerawis command-line interface.

    Parameters
    ----------
    argv:
        Optional command-line arguments. If omitted, arguments are read
        from ``sys.argv``.

    Returns
    -------
    int
        Process exit status.
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "version":
        from numerawis import __version__

        print(f"Numerawis {__version__}")
        return 0

    if args.command == "serve":
        # The server implementation is intentionally imported lazily.
        # This keeps commands such as ``numerawis version`` lightweight and
        # prevents optional runtime initialization during package inspection.
        from numerawis.server.app import create_server

        server = create_server()

        if args.transport == "stdio":
            server.run(transport="stdio")
        else:
            server.run(
                transport="streamable-http",
                host=args.host,
                port=args.port,
            )

        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())