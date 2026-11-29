from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_PATH = Path(__file__).resolve().parents[2] / ".env"


class Settings(BaseSettings):
    GROQ_API_KEY: str
    GEMINI_API_KEY: str
    MONGODB_URL: str
    DATABASE_NAME: str = Field(validation_alias="DB_NAME")
    INTERNAL_API_KEY: str
    FLAGSMITH_SERVER_KEY: str = ""

    model_config = SettingsConfigDict(
        env_file=ENV_PATH,
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()