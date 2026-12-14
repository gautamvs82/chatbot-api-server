from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict
from pydantic import field_validator
from typing import Annotated


class Settings(BaseSettings):
    # .env also holds the LLM_* settings, read by chatbot.llm.LlmSettings
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_host: str
    database_port: int = 5432
    database_name: str
    user_name: str
    password: str
    # Logs every SQL statement when true. Off by default, since it is slow under load.
    database_echo: bool = False
    # Set to false behind PgBouncer in transaction mode, or another pooler that hands each transaction to any server
    # connection: psycopg prepares statements it runs often, and they only exist on the connection that prepared them.
    database_prepared_statements: bool = True
    # Connections each server process keeps open, and how many more it may open under load
    database_pool_size: int = 10
    database_max_overflow: int = 20

    # How long a message in a conversation may be processed before another message in it may start anyway, in case
    # the server processing it died
    turn_lock_seconds: int = 120
    # How long a message waits for the previous message in the same conversation to finish before getting a 409
    turn_lock_wait_seconds: int = 30


class ServerSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # The frontend URLs allowed to call the API from a browser, separated by commas
    cors_allowed_origins: Annotated[list[str], NoDecode] = ["http://localhost:5173", "https://localhost:5173"]

    @field_validator("cors_allowed_origins", mode="before")
    @classmethod
    def split_origins(cls, value):
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value
