from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, AsyncIterator, Iterator
from enum import Enum
from datetime import datetime

from models.base import BaseLLM, ChatMessage, MessageRole


class AgentType(str, Enum):
    CHAT = "chat"
    TOOL = "tool"
    REACT = "react"
    PLAN_EXECUTE = "plan_execute"


@dataclass
class AgentMessage:
    role: str
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata
        }


@dataclass
class AgentResponse:
    content: str
    agent_type: str
    model: str
    provider: str
    thought_process: Optional[List[str]] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    usage: Dict[str, int] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "content": self.content,
            "agent_type": self.agent_type,
            "model": self.model,
            "provider": self.provider,
            "thought_process": self.thought_process,
            "tool_calls": self.tool_calls,
            "usage": self.usage,
            "metadata": self.metadata
        }


@dataclass
class AgentConfig:
    agent_type: AgentType = AgentType.CHAT
    system_prompt: Optional[str] = None
    max_iterations: int = 10
    temperature: float = 0.7
    max_tokens: int = 1024
    streaming: bool = False
    memory_enabled: bool = True
    max_memory_size: int = 100
    extra_params: Dict[str, Any] = field(default_factory=dict)


class BaseAgent(ABC):
    agent_type: AgentType
    
    def __init__(self, llm: BaseLLM, config: AgentConfig):
        self.llm = llm
        self.config = config
        self.memory: List[AgentMessage] = []
        self.thought_process: List[str] = []
    
    def add_to_memory(self, message: AgentMessage) -> None:
        if self.config.memory_enabled:
            self.memory.append(message)
            if len(self.memory) > self.config.max_memory_size:
                self.memory = self.memory[-self.config.max_memory_size:]
    
    def clear_memory(self) -> None:
        self.memory = []
    
    def get_memory_context(self) -> List[ChatMessage]:
        context = []
        for msg in self.memory:
            if msg.role == "user":
                context.append(ChatMessage(role=MessageRole.USER, content=msg.content))
            elif msg.role == "assistant":
                context.append(ChatMessage(role=MessageRole.ASSISTANT, content=msg.content))
            elif msg.role == "system":
                context.append(ChatMessage(role=MessageRole.SYSTEM, content=msg.content))
        return context
    
    def _build_system_prompt(self) -> Optional[str]:
        base_prompt = self.config.system_prompt or ""
        return base_prompt if base_prompt else None
    
    @abstractmethod
    def run(self, query: str, **kwargs) -> AgentResponse:
        pass
    
    @abstractmethod
    async def arun(self, query: str, **kwargs) -> AgentResponse:
        pass
    
    @abstractmethod
    def stream(self, query: str, **kwargs) -> Iterator[str]:
        pass
    
    @abstractmethod
    async def astream(self, query: str, **kwargs) -> AsyncIterator[str]:
        pass
