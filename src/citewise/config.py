from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL


class Settings(BaseSettings):
    """Values from .env. GROQ_API_KEY in .env fills groq_api_key here."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # The same names that the Postgres container uses, so .env has them only once.
    postgres_user: str
    postgres_password: SecretStr
    postgres_db: str
    postgres_host: str = "localhost"  # inside Docker it is "db", see docker-compose.yml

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

    @property  # used like a normal field: settings.database_url
    def database_url(self) -> URL:
        # URL.create also handles a password with signs like @ or %.
        return URL.create(
            "postgresql+asyncpg",
            username=self.postgres_user,
            password=self.postgres_password.get_secret_value(),
            host=self.postgres_host,
            port=5432,
            database=self.postgres_db,
        )


settings = Settings()
