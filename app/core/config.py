from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "LLM Hallucination Monitor"
    environment: str = "development"
    log_level: str = "INFO"

    model_name: str = "Qwen/Qwen2.5-0.5B"
    model_artifact_path: Path = Path("artifacts/probe.joblib")
    model_device: str = "auto"
    model_load_on_startup: bool = False
    max_length: int = 512
    max_text_chars: int = 20_000
    batch_limit: int = 32

    database_enabled: bool = False
    database_url: str = (
        "postgresql+psycopg://hallucination:hallucination@postgres:5432/hallucination"
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
