from typing import Dict, Any, Optional, Type
from .base import BaseLLM, LLMConfig
from .openai_model import OpenAILLM
from .qwen_model import QwenLLM
from .ernie_model import ErnieLLM
from .spark_model import SparkLLM
from .glm_model import GLMLLM
from config.model_configs import ModelProvider


class LLMFactory:
    _providers: Dict[ModelProvider, Type[BaseLLM]] = {
        ModelProvider.OPENAI: OpenAILLM,
        ModelProvider.QWEN: QwenLLM,
        ModelProvider.ERNIE: ErnieLLM,
        ModelProvider.SPARK: SparkLLM,
        ModelProvider.GLM: GLMLLM,
    }
    
    @classmethod
    def register_provider(cls, provider: ModelProvider, llm_class: Type[BaseLLM]) -> None:
        cls._providers[provider] = llm_class
    
    @classmethod
    def get_available_providers(cls) -> list:
        return list(cls._providers.keys())
    
    @classmethod
    def create(
        cls,
        provider: ModelProvider,
        config: LLMConfig,
        credentials: Dict[str, Any]
    ) -> BaseLLM:
        if provider not in cls._providers:
            raise ValueError(f"Unknown provider: {provider}. Available providers: {cls._providers.keys()}")
        
        llm_class = cls._providers[provider]
        return llm_class(config, credentials)


def create_llm(
    provider: str,
    model_name: str,
    credentials: Dict[str, Any],
    temperature: float = 0.7,
    max_tokens: int = 1024,
    **kwargs
) -> BaseLLM:
    try:
        provider_enum = ModelProvider(provider)
    except ValueError:
        raise ValueError(f"Invalid provider: {provider}. Must be one of: {[p.value for p in ModelProvider]}")
    
    config = LLMConfig(
        model_name=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
        **kwargs
    )
    
    return LLMFactory.create(provider_enum, config, credentials)
