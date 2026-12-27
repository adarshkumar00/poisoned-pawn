"""``pp serve``: start the game server (FastAPI on Uvicorn) with settings from ``.env.<PP_ENV>``."""

from __future__ import annotations

import argparse
import sys

from poisoned_pawn.llm.errors import ConfigError
from poisoned_pawn.settings import Settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pp")
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="run the game server")
    serve.add_argument("--env", help="env file to use (.env.<ENV>); default: $PP_ENV or dev")
    serve.add_argument("--host")
    serve.add_argument("--port", type=int)
    args = parser.parse_args(argv)

    try:
        settings = Settings.load(env=args.env)
        if settings.max_concurrent_games is None:
            raise ConfigError("PP_MAX_CONCURRENT_GAMES must be set")
    except ConfigError as exc:
        print(f"pp: {exc}", file=sys.stderr)
        return 2

    import uvicorn

    from poisoned_pawn.server.app import create_app

    uvicorn.run(
        create_app(settings),
        host=args.host or settings.host,
        port=args.port or settings.port,
        log_level=settings.log_level,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
