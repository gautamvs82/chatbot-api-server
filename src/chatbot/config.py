from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env")

    database_host: str
    database_name: str
    user_name: str
    password: str
    # Logs every SQL statement when true. Off by default, since it is slow under load.
    database_echo: bool = False
