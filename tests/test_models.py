import pytest
from datetime import datetime
from typing import Dict, Any

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.model_configs import (
    ModelProvider,
    ModelConfig,
    get_available_providers,
    get_provider_models,
    get_model_config,
    get_all_models
)
from config.settings import Settings, get_settings
from models.base import (
    BaseLLM,
    LLMConfig,
    ChatMessage,
    ChatResponse,
    MessageRole
)
from models.factory import LLMFactory, create_llm
from agents.base import (
    BaseAgent,
    AgentConfig,
    AgentResponse,
    AgentMessage,
    AgentType
)
from agents.factory import AgentFactory, create_agent
from agents.chat_agent import ChatAgent
from agents.tool_agent import ToolAgent, Tool


class TestModelConfigs:
    def test_model_provider_enum(self):
        assert ModelProvider.OPENAI.value == "openai"
        assert ModelProvider.QWEN.value == "qwen"
        assert ModelProvider.ERNIE.value == "ernie"
        assert ModelProvider.SPARK.value == "spark"
        assert ModelProvider.GLM.value == "glm"
    
    def test_model_config_creation(self):
        config = ModelConfig(
            provider=ModelProvider.OPENAI,
            model_name="test-model",
            display_name="Test Model",
            description="A test model",
            max_tokens=4096,
            required_credentials=["api_key"]
        )
        
        assert config.provider == ModelProvider.OPENAI
        assert config.model_name == "test-model"
        assert config.display_name == "Test Model"
        assert config.max_tokens == 4096
        assert "api_key" in config.required_credentials
    
    def test_get_available_providers(self):
        providers = get_available_providers()
        assert len(providers) > 0
        assert ModelProvider.OPENAI in providers
        assert ModelProvider.QWEN in providers
    
    def test_get_provider_models(self):
        models = get_provider_models(ModelProvider.OPENAI)
        assert len(models) > 0
        for model in models:
            assert model.provider == ModelProvider.OPENAI
    
    def test_get_model_config(self):
        config = get_model_config(ModelProvider.OPENAI, "gpt-3.5-turbo")
        assert config is not None
        assert config.model_name == "gpt-3.5-turbo"
        
        config_none = get_model_config(ModelProvider.OPENAI, "non-existent-model")
        assert config_none is None
    
    def test_get_all_models(self):
        all_models = get_all_models()
        assert len(all_models) > 0
        providers = set(model.provider for model in all_models)
        assert len(providers) > 1


class TestSettings:
    def test_settings_defaults(self):
        settings = Settings()
        assert settings.app_name == "AIAgent Studio"
        assert settings.default_temperature == 0.7
        assert settings.default_max_tokens == 1024
        assert settings.debug is False
    
    def test_get_settings_singleton(self):
        s1 = get_settings()
        s2 = get_settings()
        assert s1 is s2


class TestChatMessage:
    def test_chat_message_creation(self):
        msg = ChatMessage(
            role=MessageRole.USER,
            content="Hello, world!"
        )
        assert msg.role == MessageRole.USER
        assert msg.content == "Hello, world!"
    
    def test_chat_message_to_dict(self):
        msg = ChatMessage(
            role=MessageRole.ASSISTANT,
            content="Hi there!",
            name="test_bot"
        )
        msg_dict = msg.to_dict()
        assert msg_dict["role"] == "assistant"
        assert msg_dict["content"] == "Hi there!"
        assert msg_dict["name"] == "test_bot"
    
    def test_chat_message_from_dict(self):
        data = {
            "role": "user",
            "content": "Test message"
        }
        msg = ChatMessage.from_dict(data)
        assert msg.role == MessageRole.USER
        assert msg.content == "Test message"


class TestChatResponse:
    def test_chat_response_creation(self):
        response = ChatResponse(
            content="This is a response",
            model="gpt-3.5-turbo",
            provider="openai",
            usage={"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}
        )
        assert response.content == "This is a response"
        assert response.model == "gpt-3.5-turbo"
        assert response.usage["total_tokens"] == 30
    
    def test_chat_response_to_dict(self):
        response = ChatResponse(
            content="Test",
            model="test-model",
            provider="test"
        )
        response_dict = response.to_dict()
        assert response_dict["content"] == "Test"
        assert response_dict["model"] == "test-model"


class TestLLMConfig:
    def test_llm_config_defaults(self):
        config = LLMConfig(model_name="test-model")
        assert config.model_name == "test-model"
        assert config.temperature == 0.7
        assert config.max_tokens == 1024
        assert config.streaming is False
    
    def test_llm_config_custom(self):
        config = LLMConfig(
            model_name="custom-model",
            temperature=0.5,
            max_tokens=2048,
            streaming=True,
            extra_params={"custom_param": "value"}
        )
        assert config.temperature == 0.5
        assert config.max_tokens == 2048
        assert config.streaming is True
        assert config.extra_params["custom_param"] == "value"


class TestLLMFactory:
    def test_get_available_providers(self):
        providers = LLMFactory.get_available_providers()
        assert len(providers) > 0
        assert ModelProvider.OPENAI in providers
    
    def test_create_llm_invalid_provider(self):
        with pytest.raises(ValueError):
            create_llm(
                provider="invalid-provider",
                model_name="test",
                credentials={}
            )


class TestAgentMessage:
    def test_agent_message_creation(self):
        msg = AgentMessage(
            role="user",
            content="Hello",
            metadata={"source": "test"}
        )
        assert msg.role == "user"
        assert msg.content == "Hello"
        assert msg.metadata["source"] == "test"
        assert isinstance(msg.timestamp, datetime)
    
    def test_agent_message_to_dict(self):
        msg = AgentMessage(role="assistant", content="Hi")
        msg_dict = msg.to_dict()
        assert msg_dict["role"] == "assistant"
        assert msg_dict["content"] == "Hi"
        assert "timestamp" in msg_dict


class TestAgentResponse:
    def test_agent_response_creation(self):
        response = AgentResponse(
            content="Agent response",
            agent_type="chat",
            model="gpt-3.5-turbo",
            provider="openai",
            thought_process=["Step 1", "Step 2"],
            usage={"total_tokens": 100}
        )
        assert response.content == "Agent response"
        assert response.agent_type == "chat"
        assert len(response.thought_process) == 2
        assert response.usage["total_tokens"] == 100


class TestAgentConfig:
    def test_agent_config_defaults(self):
        config = AgentConfig()
        assert config.agent_type == AgentType.CHAT
        assert config.max_iterations == 10
        assert config.temperature == 0.7
        assert config.memory_enabled is True
    
    def test_agent_config_custom(self):
        config = AgentConfig(
            agent_type=AgentType.TOOL,
            system_prompt="You are a helpful assistant",
            max_iterations=5,
            temperature=0.8
        )
        assert config.agent_type == AgentType.TOOL
        assert config.system_prompt == "You are a helpful assistant"
        assert config.max_iterations == 5


class TestTool:
    def test_tool_creation(self):
        def test_func(param1: str, param2: int) -> str:
            return f"{param1}: {param2}"
        
        tool = Tool(
            name="test_tool",
            description="A test tool",
            parameters={
                "type": "object",
                "properties": {
                    "param1": {"type": "string"},
                    "param2": {"type": "integer"}
                },
                "required": ["param1"]
            },
            func=test_func
        )
        
        assert tool.name == "test_tool"
        assert tool.description == "A test tool"
        assert callable(tool.func)
    
    def test_tool_to_dict(self):
        def dummy_func():
            pass
        
        tool = Tool(
            name="dummy",
            description="Dummy tool",
            parameters={"type": "object", "properties": {}},
            func=dummy_func
        )
        
        tool_dict = tool.to_dict()
        assert tool_dict["type"] == "function"
        assert tool_dict["function"]["name"] == "dummy"


class TestAgentFactory:
    def test_get_available_agent_types(self):
        types = AgentFactory.get_available_agent_types()
        assert len(types) > 0
        assert AgentType.CHAT in types


class TestIntegration:
    def test_model_config_consistency(self):
        all_models = get_all_models()
        for model in all_models:
            assert isinstance(model.provider, ModelProvider)
            assert model.model_name
            assert model.display_name
    
    def test_provider_coverage(self):
        providers = get_available_providers()
        for provider in providers:
            models = get_provider_models(provider)
            assert len(models) > 0, f"Provider {provider} has no models"
    
    def test_agent_type_enum(self):
        assert AgentType.CHAT.value == "chat"
        assert AgentType.TOOL.value == "tool"
        assert AgentType.REACT.value == "react"
        assert AgentType.PLAN_EXECUTE.value == "plan_execute"
    
    def test_message_role_enum(self):
        assert MessageRole.SYSTEM.value == "system"
        assert MessageRole.USER.value == "user"
        assert MessageRole.ASSISTANT.value == "assistant"
        assert MessageRole.FUNCTION.value == "function"
