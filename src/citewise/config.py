from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Values from .env. GROQ_API_KEY in .env fills groq_api_key here."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    database_url: str

    # SecretStr prints as "**********", so the key can't end up in a log by accident.
    # It may be empty: ingestion and search work without it.
    groq_api_key: SecretStr = SecretStr("")
    # Optional: a second provider, for when Groq is busy or down.
    cerebras_api_key: SecretStr = SecretStr("")
    llm_model: str = "openai/gpt-oss-120b"
    # Ollama runs a small AI model on our own computer: free and without a daily limit.
    # Empty = don't use it.
    ollama_url: str
    ollama_model: str = "llama3.2:3b"


settings = Settings()
