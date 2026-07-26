import pytest

from cs336_scaling.config import settings_from_env


_ENV_NAMES = (
    "DB_ENV",
    "DATABASE_URL_DEV",
    "DATABASE_URL_PROD",
    "INTERNAL_API_KEY",
    "API_BASE_URL",
    "LAUNCH_MODE",
)


def _clear_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    settings_from_env.cache_clear()


def test_settings_load_explicit_local_environment(monkeypatch: pytest.MonkeyPatch):
    _clear_settings(monkeypatch)
    monkeypatch.setenv("DATABASE_URL_DEV", "postgresql+psycopg:///cs336_test")
    monkeypatch.setenv("INTERNAL_API_KEY", "test-key")
    monkeypatch.setenv("API_BASE_URL", "http://localhost:8000/")

    settings = settings_from_env()

    assert settings.database_url == "postgresql+psycopg:///cs336_test"
    assert settings.internal_api_key == "test-key"
    assert settings.api_base_url == "http://localhost:8000"
    assert settings.launch_mode == "local"


def test_settings_report_missing_internal_api_key(monkeypatch: pytest.MonkeyPatch):
    _clear_settings(monkeypatch)
    monkeypatch.setenv("DATABASE_URL_DEV", "postgresql+psycopg:///cs336_test")

    with pytest.raises(RuntimeError, match="INTERNAL_API_KEY"):
        settings_from_env()


def test_settings_report_missing_database_url(monkeypatch: pytest.MonkeyPatch):
    _clear_settings(monkeypatch)
    monkeypatch.setenv("INTERNAL_API_KEY", "test-key")

    with pytest.raises(RuntimeError, match="DATABASE_URL_DEV"):
        settings_from_env()


def test_settings_validate_launch_mode(monkeypatch: pytest.MonkeyPatch):
    _clear_settings(monkeypatch)
    monkeypatch.setenv("DATABASE_URL_DEV", "postgresql+psycopg:///cs336_test")
    monkeypatch.setenv("INTERNAL_API_KEY", "test-key")
    monkeypatch.setenv("LAUNCH_MODE", "invalid")

    with pytest.raises(ValueError, match="LAUNCH_MODE"):
        settings_from_env()
