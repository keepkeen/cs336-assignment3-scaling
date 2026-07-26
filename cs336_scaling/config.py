import datetime as dt
import os
from dataclasses import dataclass
from functools import cache
from typing import Literal, cast

try:
    from dotenv import load_dotenv
except ImportError:  # The lightweight analysis/client install does not require python-dotenv.
    def load_dotenv(*_args, **_kwargs) -> bool:
        return False

LaunchMode = Literal["local", "modal"]


@dataclass(frozen=True)
class Settings:
    database_url: str
    internal_api_key: str
    api_base_url: str
    launch_mode: LaunchMode = "local"
    max_concurrent_workers: int = 100
    zero_running_user_headroom: int = 10
    dispatch_interval_seconds: float = 5
    reconcile_interval_seconds: float = 30
    total_budget_seconds: float = 12.0 * 3600.0
    modal_app_name: str = "a3-scaling"

    @property
    def soft_cap_for_users_with_running_jobs(self) -> int:
        return self.max_concurrent_workers - self.zero_running_user_headroom


def _required_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(
            f"Missing required environment variable {name}. "
            "Copy .env.example to .env and configure the local service before starting the API or dispatcher."
        )
    return value


@cache
def settings_from_env() -> Settings:
    load_dotenv(override=False)
    match os.environ.get("DB_ENV", "dev"):
        case "dev":
            database_url_env_var = "DATABASE_URL_DEV"
        case "prod":
            database_url_env_var = "DATABASE_URL_PROD"
        case db_env:
            raise ValueError(f"DB_ENV must be 'dev' or 'prod', got {db_env!r}")

    launch_mode = os.getenv("LAUNCH_MODE", "local")
    if launch_mode not in {"local", "modal"}:
        raise ValueError(f"LAUNCH_MODE must be 'local' or 'modal', got {launch_mode!r}")

    return Settings(
        database_url=_required_env(database_url_env_var),
        internal_api_key=_required_env("INTERNAL_API_KEY"),
        api_base_url=os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/"),
        launch_mode=cast(LaunchMode, launch_mode),
    )


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)
