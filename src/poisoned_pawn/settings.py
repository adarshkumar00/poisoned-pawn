"""Server settings loaded from ``.env.<PP_ENV>`` files (Q9).

Secrets (``GITHUB_TOKEN``, ``AIFOUNDRY_API_KEY``) are read **only** from the env file, never from the
process environment. The only value taken from the process environment is ``PP_ENV`` itself, which
selects the file (default ``dev``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from poisoned_pawn.llm.errors import ConfigError
from poisoned_pawn.llm.types import ProviderKind, ProviderSpec

DEFAULT_ENV = "dev"
COPILOT_PROVIDER = "copilot"
AIFOUNDRY_PROVIDER = "aifoundry"


def parse_env_file(path: Path) -> dict[str, str]:
    """Parse a dotenv-style file: ``KEY=VALUE`` lines, ``#`` comments, optional quotes."""
    values: dict[str, str] = {}
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, value = line.partition("=")
        key = key.strip()
        if not sep or not key.isidentifier():
            raise ConfigError(f"{path.name}:{lineno}: expected KEY=VALUE")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        values[key] = value
    return values


@dataclass(frozen=True)
class Settings:
    env: str
    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "info"
    max_concurrent_games: int | None = None
    runs_dir: Path = Path("runs")
    cors_origins: tuple[str, ...] = ()
    github_token: str | None = field(default=None, repr=False)
    aifoundry_base_url: str | None = None
    aifoundry_api_key: str | None = field(default=None, repr=False)

    @classmethod
    def load(cls, root: Path | str | None = None, env: str | None = None) -> Settings:
        root_path = Path(root) if root is not None else Path.cwd()
        env_name = env or os.environ.get("PP_ENV") or DEFAULT_ENV
        path = root_path / f".env.{env_name}"
        if not path.is_file():
            raise ConfigError(f"env file not found: {path}")
        return cls.from_mapping(parse_env_file(path), env=env_name, root=root_path)

    @classmethod
    def from_mapping(cls, values: dict[str, str], *, env: str, root: Path | None = None) -> Settings:
        def opt(key: str) -> str | None:
            value = values.get(key, "").strip()
            return value or None

        def opt_int(key: str) -> int | None:
            value = opt(key)
            if value is None:
                return None
            try:
                return int(value)
            except ValueError as exc:
                raise ConfigError(f"{key} must be an integer") from exc

        file_env = opt("PP_ENV")
        if file_env and file_env != env:
            raise ConfigError(f"PP_ENV mismatch: selected {env!r} but file declares {file_env!r}")
        runs_dir = Path(opt("PP_RUNS_DIR") or "runs")
        if not runs_dir.is_absolute() and root is not None:
            runs_dir = root / runs_dir
        return cls(
            env=env,
            host=opt("PP_HOST") or "127.0.0.1",
            port=opt_int("PP_PORT") or 8000,
            log_level=(opt("PP_LOG_LEVEL") or "info").lower(),
            max_concurrent_games=opt_int("PP_MAX_CONCURRENT_GAMES"),
            runs_dir=runs_dir,
            cors_origins=tuple(o.strip() for o in (opt("PP_CORS_ORIGINS") or "").split(",") if o.strip()),
            github_token=opt("GITHUB_TOKEN"),
            aifoundry_base_url=opt("AIFOUNDRY_BASE_URL"),
            aifoundry_api_key=opt("AIFOUNDRY_API_KEY"),
        )

    def providers(self) -> dict[str, ProviderSpec]:
        """Provider registry. Providers whose credentials are missing are still listed; they fail in
        preflight / session creation with a ``ConfigError`` instead of at load time."""
        return {
            COPILOT_PROVIDER: ProviderSpec(name=COPILOT_PROVIDER, kind=ProviderKind.COPILOT),
            AIFOUNDRY_PROVIDER: ProviderSpec(
                name=AIFOUNDRY_PROVIDER,
                kind=ProviderKind.OPENAI,
                wire_api="completions",
                base_url=self.aifoundry_base_url,
                api_key=self.aifoundry_api_key,
            ),
        }
