from pydantic_settings import BaseSettings, SettingsConfigDict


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
    # Connections each server process keeps open, and how many more it may open under load
    database_pool_size: int = 10
    database_max_overflow: int = 20

    # How long a message in a conversation may be processed before another message in it may start anyway, in case
    # the server processing it died
    turn_lock_seconds: int = 120
    # How long a message waits for the previous message in the same conversation to finish before getting a 409
    turn_lock_wait_seconds: int = 30
