from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_env: str = "development"
    log_level: str = "INFO"

    data_dir: Path = Path("data")
    max_upload_mb: int = 25

    llm_provider: str = "mock"

    openai_api_key: str | None = None
    openai_model: str = "gpt-4.1-mini"

    ollama_base_url: str = "http://172.24.16.1:11434"
    ollama_model: str = "qwen3:8b"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def synthetic_dir(self) -> Path:
        return self.data_dir / "synthetic"


@lru_cache
def get_settings() -> Settings:
    return Settings()
