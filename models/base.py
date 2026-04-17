from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, AsyncIterator, Iterator
from enum import Enum


class MessageRole(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    FUNCTION = "function"


@dataclass
class ChatMessage:
    role: MessageRole
    content: str
    name: Optional[str] = None
    function_call: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        result = {"role": self.role.value, "content": self.content}
        if self.name:
            result["name"] = self.name
        if self.function_call:
            result["function_call"] = self.function_call
        return result
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ChatMessage":
        return cls(
            role=MessageRole(data.get("role", "user")),
            content=data.get("content", ""),
            name=data.get("name"),
            function_call=data.get("function_call")
        )


@dataclass
class ChatResponse:
    content: str
    model: str
    provider: str
    usage: Dict[str, int] = field(default_factory=dict)
    finish_reason: Optional[str] = None
    raw_response: Optional[Any] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "content": self.content,
            "model": self.model,
            "provider": self.provider,
            "usage": self.usage,
            "finish_reason": self.finish_reason
        }


@dataclass
class LLMConfig:
    model_name: str
    temperature: float = 0.7
    max_tokens: int = 1024
    top_p: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    stop: Optional[List[str]] = None
    timeout: int = 60
    streaming: bool = False
    extra_params: Dict[str, Any] = field(default_factory=dict)


class BaseLLM(ABC):
    provider: str
    
    def __init__(self, config: LLMConfig, credentials: Dict[str, Any]):
        self.config = config
        self.credentials = credentials
        self._client = None
        self._async_client = None
    
    @abstractmethod
    def _init_client(self) -> None:
        pass
    
    @abstractmethod
    def _init_async_client(self) -> None:
        pass
    
    @abstractmethod
    def chat(
        self,
        messages: List[ChatMessage],
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> ChatResponse:
        pass
    
    @abstractmethod
    async def achat(
        self,
        messages: List[ChatMessage],
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> ChatResponse:
        pass
    
    @abstractmethod
    def stream(
        self,
        messages: List[ChatMessage],
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> Iterator[str]:
        pass
    
    @abstractmethod
    async def astream(
        self,
        messages: List[ChatMessage],
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> AsyncIterator[str]:
        pass
    
    def _prepare_messages(
        self,
        messages: List[ChatMessage],
        system_prompt: Optional[str] = None
    ) -> List[ChatMessage]:
        prepared = []
        if system_prompt:
            prepared.append(ChatMessage(role=MessageRole.SYSTEM, content=system_prompt))
        prepared.extend(messages)
        return prepared
    
    def _build_chat_params(self, **kwargs) -> Dict[str, Any]:
        params = {
            "model": self.config.model_name,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "top_p": self.config.top_p,
            "frequency_penalty": self.config.frequency_penalty,
            "presence_penalty": self.config.presence_penalty,
        }
        if self.config.stop:
            params["stop"] = self.config.stop
        params.update(self.config.extra_params)
        params.update(kwargs)
        return params
