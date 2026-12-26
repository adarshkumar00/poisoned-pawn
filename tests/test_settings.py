import pytest

from poisoned_pawn.llm.errors import ConfigError
from poisoned_pawn.llm.types import ProviderKind
from poisoned_pawn.settings import Settings, parse_env_file

ENV_TEXT = """\
# comment
PP_ENV=dev
PP_HOST=0.0.0.0
PP_PORT=9000
PP_LOG_LEVEL=DEBUG
PP_MAX_CONCURRENT_GAMES=4
PP_RUNS_DIR=runs
GITHUB_TOKEN="ghp_from_file"
AIFOUNDRY_BASE_URL=https://gw/v1  # trailing comment
AIFOUNDRY_API_KEY=
"""


def test_parse_env_file(tmp_path):
    path = tmp_path / ".env.dev"
    path.write_text(ENV_TEXT)
    values = parse_env_file(path)
    assert values["GITHUB_TOKEN"] == "ghp_from_file"
    assert values["AIFOUNDRY_BASE_URL"] == "https://gw/v1"
    assert values["AIFOUNDRY_API_KEY"] == ""


def test_load_reads_secrets_only_from_file(tmp_path, monkeypatch):
    (tmp_path / ".env.dev").write_text(ENV_TEXT)
    monkeypatch.setenv("GITHUB_TOKEN", "ambient")
    monkeypatch.setenv("GH_TOKEN", "ambient")
    monkeypatch.setenv("AIFOUNDRY_API_KEY", "ambient")
    monkeypatch.delenv("PP_ENV", raising=False)
    s = Settings.load(tmp_path)
    assert s.env == "dev"
    assert s.github_token == "ghp_from_file"
    assert s.aifoundry_api_key is None
    assert (s.host, s.port, s.log_level, s.max_concurrent_games) == ("0.0.0.0", 9000, "debug", 4)
    assert s.runs_dir == tmp_path / "runs"
    assert "ghp_from_file" not in repr(s)
    providers = s.providers()
    assert providers["copilot"].kind is ProviderKind.COPILOT
    assert providers["aifoundry"].base_url == "https://gw/v1"


def test_pp_env_selects_file(tmp_path, monkeypatch):
    (tmp_path / ".env.prod").write_text("PP_ENV=prod\nGITHUB_TOKEN=p\n")
    monkeypatch.setenv("PP_ENV", "prod")
    assert Settings.load(tmp_path).github_token == "p"


def test_missing_file_and_mismatch(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        Settings.load(tmp_path, env="dev")
    (tmp_path / ".env.dev").write_text("PP_ENV=prod\n")
    with pytest.raises(ConfigError, match="mismatch"):
        Settings.load(tmp_path, env="dev")


def test_bad_line_and_int(tmp_path):
    (tmp_path / ".env.dev").write_text("NOT A LINE\n")
    with pytest.raises(ConfigError):
        Settings.load(tmp_path, env="dev")
    (tmp_path / ".env.dev").write_text("PP_PORT=abc\n")
    with pytest.raises(ConfigError, match="PP_PORT"):
        Settings.load(tmp_path, env="dev")
