"""
Central configuration for the GenAI BI Assistant.
Loads settings from environment variables (via .env) with sensible defaults.
"""
import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    # App
    APP_TITLE = os.getenv("APP_TITLE", "GenAI Business Intelligence Assistant")
    FORECAST_HORIZON_MONTHS = int(os.getenv("FORECAST_HORIZON_MONTHS", 3))

    # MySQL
    USE_MYSQL = os.getenv("USE_MYSQL", "false").lower() == "true"
    MYSQL_HOST = os.getenv("MYSQL_HOST", "localhost")
    MYSQL_PORT = int(os.getenv("MYSQL_PORT", 3306))
    MYSQL_USER = os.getenv("MYSQL_USER", "root")
    MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "")
    MYSQL_DATABASE = os.getenv("MYSQL_DATABASE", "genai_bi")

    # LLM
    ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

    # Paths
    SAMPLE_DATA_PATH = os.path.join(
        os.path.dirname(__file__), "data", "sample_sales_data.csv"
    )

    @classmethod
    def llm_available(cls) -> bool:
        return bool(cls.ANTHROPIC_API_KEY or cls.OPENAI_API_KEY)
