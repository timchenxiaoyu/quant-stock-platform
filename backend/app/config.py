from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    APP_NAME: str = "Quant Stock Platform"
    DEBUG: bool = True

    DATABASE_URL: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/quant_platform"
    DATABASE_URL_SYNC: str = "postgresql+psycopg2://postgres:postgres@localhost:5432/quant_platform"

    REDIS_URL: str = "redis://localhost:6379/0"
    CELERY_BROKER_URL: str = "redis://localhost:6379/1"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/2"

    TUSHARE_TOKEN: str = ""

    QLIB_DATA_DIR: str = "~/.qlib/qlib_data/cn_data"
    QLIB_DATA_DIR_HK: str = "~/.qlib/qlib_data/hk_data"
    QLIB_DATA_DIR_US: str = "~/.qlib/qlib_data/us_data"
    QLIB_REGION: str = "cn"

    MODEL_SAVE_DIR: str = "./model_artifacts"
    BACKTEST_RESULT_DIR: str = "./backtest_results"

    SMTP_HOST: str = ""
    SMTP_PORT: int = 465
    SMTP_USER: str = ""
    SMTP_PASSWORD: str = ""
    NOTIFY_EMAIL: str = ""

    WECHAT_WEBHOOK_URL: str = ""
    SERVERCHAN_KEY: str = ""

    model_config = {"env_file": ".env", "extra": "ignore"}


@lru_cache()
def get_settings() -> Settings:
    return Settings()
