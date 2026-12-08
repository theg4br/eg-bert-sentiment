from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables."""

    model_path: Path = Path("models/eg-bert-sentiment")
    base_model_name: str = "aubmindlab/bert-base-arabertv02"
    max_length: int = Field(default=62, ge=1, le=512)
    device: str = "auto"
    keep_emojis: bool = True

    model_config = SettingsConfigDict(
        env_prefix="EG_BERT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @field_validator("device")
    @classmethod
    def validate_device(cls, value: str) -> str:
        normalized = value.lower()
        if normalized not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be one of: auto, cpu, cuda")
        return normalized


@lru_cache
def get_settings() -> Settings:
    return Settings()

