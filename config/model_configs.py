from enum import Enum
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any


class ModelProvider(str, Enum):
    OPENAI = "openai"
    QWEN = "qwen"
    ERNIE = "ernie"
    SPARK = "spark"
    GLM = "glm"


@dataclass
class ModelConfig:
    provider: ModelProvider
    model_name: str
    display_name: str
    description: str
    max_tokens: int = 4096
    supports_streaming: bool = True
    supports_function_calling: bool = False
    required_credentials: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


MODEL_CONFIGS: Dict[ModelProvider, List[ModelConfig]] = {
    ModelProvider.OPENAI: [
        ModelConfig(
            provider=ModelProvider.OPENAI,
            model_name="gpt-3.5-turbo",
            display_name="GPT-3.5 Turbo",
            description="OpenAI GPT-3.5 Turbo，快速且经济实惠",
            max_tokens=4096,
            supports_function_calling=True,
            required_credentials=["api_key"],
            metadata={"category": "chat"}
        ),
        ModelConfig(
            provider=ModelProvider.OPENAI,
            model_name="gpt-4",
            display_name="GPT-4",
            description="OpenAI GPT-4，更强大的推理能力",
            max_tokens=8192,
            supports_function_calling=True,
            required_credentials=["api_key"],
            metadata={"category": "chat"}
        ),
        ModelConfig(
            provider=ModelProvider.OPENAI,
            model_name="gpt-4-turbo-preview",
            display_name="GPT-4 Turbo",
            description="OpenAI GPT-4 Turbo，最新版本",
            max_tokens=128000,
            supports_function_calling=True,
            required_credentials=["api_key"],
            metadata={"category": "chat"}
        ),
    ],
    ModelProvider.QWEN: [
        ModelConfig(
            provider=ModelProvider.QWEN,
            model_name="qwen-turbo",
            display_name="通义千问 Turbo",
            description="阿里云通义千问 Turbo，快速响应",
            max_tokens=6000,
            supports_function_calling=True,
            required_credentials=["api_key"],
            metadata={"category": "chat", "company": "阿里云"}
        ),
        ModelConfig(
            provider=ModelProvider.QWEN,
            model_name="qwen-plus",
            display_name="通义千问 Plus",
            description="阿里云通义千问 Plus，更强能力",
            max_tokens=30000,
            supports_function_calling=True,
            required_credentials=["api_key"],
            metadata={"category": "chat", "company": "阿里云"}
        ),
        ModelConfig(
            provider=ModelProvider.QWEN,
            model_name="qwen-max",
            display_name="通义千问 Max",
            description="阿里云通义千问 Max，最强大版本",
            max_tokens=30000,
            supports_function_calling=True,
            required_credentials=["api_key"],
            metadata={"category": "chat", "company": "阿里云"}
        ),
        ModelConfig(
            provider=ModelProvider.QWEN,
            model_name="qwen-long",
            display_name="通义千问 Long",
            description="阿里云通义千问 Long，超长上下文",
            max_tokens=10000000,
            supports_function_calling=True,
            required_credentials=["api_key"],
            metadata={"category": "chat", "company": "阿里云"}
        ),
    ],
    ModelProvider.ERNIE: [
        ModelConfig(
            provider=ModelProvider.ERNIE,
            model_name="ernie-3.5",
            display_name="文心一言 3.5",
            description="百度文心一言 3.5，稳定可靠",
            max_tokens=4096,
            supports_function_calling=True,
            required_credentials=["api_key", "secret_key"],
            metadata={"category": "chat", "company": "百度"}
        ),
        ModelConfig(
            provider=ModelProvider.ERNIE,
            model_name="ernie-4.0",
            display_name="文心一言 4.0",
            description="百度文心一言 4.0，更强能力",
            max_tokens=4096,
            supports_function_calling=True,
            required_credentials=["api_key", "secret_key"],
            metadata={"category": "chat", "company": "百度"}
        ),
        ModelConfig(
            provider=ModelProvider.ERNIE,
            model_name="ernie-speed",
            display_name="文心一言 Speed",
            description="百度文心一言 Speed，极速响应",
            max_tokens=4096,
            supports_function_calling=False,
            required_credentials=["api_key", "secret_key"],
            metadata={"category": "chat", "company": "百度"}
        ),
    ],
    ModelProvider.SPARK: [
        ModelConfig(
            provider=ModelProvider.SPARK,
            model_name="spark-v1.5",
            display_name="星火 V1.5",
            description="科大讯飞星火 V1.5",
            max_tokens=4096,
            supports_function_calling=False,
            required_credentials=["app_id", "api_key", "api_secret"],
            metadata={"category": "chat", "company": "科大讯飞"}
        ),
        ModelConfig(
            provider=ModelProvider.SPARK,
            model_name="spark-v2.0",
            display_name="星火 V2.0",
            description="科大讯飞星火 V2.0",
            max_tokens=8192,
            supports_function_calling=False,
            required_credentials=["app_id", "api_key", "api_secret"],
            metadata={"category": "chat", "company": "科大讯飞"}
        ),
        ModelConfig(
            provider=ModelProvider.SPARK,
            model_name="spark-v3.0",
            display_name="星火 V3.0",
            description="科大讯飞星火 V3.0，最新版本",
            max_tokens=8192,
            supports_function_calling=True,
            required_credentials=["app_id", "api_key", "api_secret"],
            metadata={"category": "chat", "company": "科大讯飞"}
        ),
    ],
    ModelProvider.GLM: [
        ModelConfig(
            provider=ModelProvider.GLM,
            model_name="glm-3-turbo",
            display_name="智谱 GLM-3 Turbo",
            description="智谱AI GLM-3 Turbo，快速高效",
            max_tokens=128000,
            supports_function_calling=True,
            required_credentials=["api_key"],
            metadata={"category": "chat", "company": "智谱AI"}
        ),
        ModelConfig(
            provider=ModelProvider.GLM,
            model_name="glm-4",
            display_name="智谱 GLM-4",
            description="智谱AI GLM-4，强大推理",
            max_tokens=128000,
            supports_function_calling=True,
            required_credentials=["api_key"],
            metadata={"category": "chat", "company": "智谱AI"}
        ),
        ModelConfig(
            provider=ModelProvider.GLM,
            model_name="glm-4v",
            display_name="智谱 GLM-4V",
            description="智谱AI GLM-4V，多模态能力",
            max_tokens=128000,
            supports_function_calling=True,
            required_credentials=["api_key"],
            metadata={"category": "chat", "company": "智谱AI", "multimodal": True}
        ),
    ],
}


def get_available_providers() -> List[ModelProvider]:
    return list(MODEL_CONFIGS.keys())


def get_provider_models(provider: ModelProvider) -> List[ModelConfig]:
    return MODEL_CONFIGS.get(provider, [])


def get_model_config(provider: ModelProvider, model_name: str) -> Optional[ModelConfig]:
    models = get_provider_models(provider)
    for model in models:
        if model.model_name == model_name:
            return model
    return None


def get_all_models() -> List[ModelConfig]:
    all_models = []
    for models in MODEL_CONFIGS.values():
        all_models.extend(models)
    return all_models
