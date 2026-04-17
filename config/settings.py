import os
from typing import Optional
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()


@dataclass
class Settings:
    app_name: str = "AIAgent Studio"
    app_version: str = "1.0.0"
    
    openai_api_key: Optional[str] = field(default_factory=lambda: os.getenv("OPENAI_API_KEY"))
    openai_base_url: Optional[str] = field(default_factory=lambda: os.getenv("OPENAI_BASE_URL"))
    
    dashscope_api_key: Optional[str] = field(default_factory=lambda: os.getenv("DASHSCOPE_API_KEY"))
    
    qianfan_api_key: Optional[str] = field(default_factory=lambda: os.getenv("QIANFAN_API_KEY"))
    qianfan_secret_key: Optional[str] = field(default_factory=lambda: os.getenv("QIANFAN_SECRET_KEY"))
    
    spark_app_id: Optional[str] = field(default_factory=lambda: os.getenv("SPARK_APP_ID"))
    spark_api_key: Optional[str] = field(default_factory=lambda: os.getenv("SPARK_API_KEY"))
    spark_api_secret: Optional[str] = field(default_factory=lambda: os.getenv("SPARK_API_SECRET"))
    
    zhipu_api_key: Optional[str] = field(default_factory=lambda: os.getenv("ZHIPU_API_KEY"))
    
    default_temperature: float = 0.7
    default_max_tokens: int = 1024
    default_timeout: int = 60
    
    debug: bool = field(default_factory=lambda: os.getenv("DEBUG", "false").lower() == "true")


_settings: Optional[Settings] = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
