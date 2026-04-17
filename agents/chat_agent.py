from typing import List, Optional, Dict, Any, AsyncIterator, Iterator

from .base import (
    BaseAgent,
    AgentConfig,
    AgentResponse,
    AgentMessage,
    AgentType
)
from models.base import BaseLLM, ChatMessage, MessageRole


class ChatAgent(BaseAgent):
    agent_type = AgentType.CHAT
    
    def __init__(self, llm: BaseLLM, config: Optional[AgentConfig] = None):
        if config is None:
            config = AgentConfig(agent_type=AgentType.CHAT)
        super().__init__(llm, config)
    
    def _prepare_messages(self, query: str) -> List[ChatMessage]:
        messages = self.get_memory_context()
        messages.append(ChatMessage(role=MessageRole.USER, content=query))
        return messages
    
    def run(self, query: str, **kwargs) -> AgentResponse:
        self.add_to_memory(AgentMessage(role="user", content=query))
        
        messages = self._prepare_messages(query)
        system_prompt = self._build_system_prompt()
        
        response = self.llm.chat(
            messages=messages,
            system_prompt=system_prompt,
            **kwargs
        )
        
        self.add_to_memory(AgentMessage(role="assistant", content=response.content))
        
        return AgentResponse(
            content=response.content,
            agent_type=self.agent_type.value,
            model=response.model,
            provider=response.provider,
            usage=response.usage,
            metadata={"finish_reason": response.finish_reason}
        )
    
    async def arun(self, query: str, **kwargs) -> AgentResponse:
        self.add_to_memory(AgentMessage(role="user", content=query))
        
        messages = self._prepare_messages(query)
        system_prompt = self._build_system_prompt()
        
        response = await self.llm.achat(
            messages=messages,
            system_prompt=system_prompt,
            **kwargs
        )
        
        self.add_to_memory(AgentMessage(role="assistant", content=response.content))
        
        return AgentResponse(
            content=response.content,
            agent_type=self.agent_type.value,
            model=response.model,
            provider=response.provider,
            usage=response.usage,
            metadata={"finish_reason": response.finish_reason}
        )
    
    def stream(self, query: str, **kwargs) -> Iterator[str]:
        self.add_to_memory(AgentMessage(role="user", content=query))
        
        messages = self._prepare_messages(query)
        system_prompt = self._build_system_prompt()
        
        full_content = ""
        for chunk in self.llm.stream(
            messages=messages,
            system_prompt=system_prompt,
            **kwargs
        ):
            full_content += chunk
            yield chunk
        
        self.add_to_memory(AgentMessage(role="assistant", content=full_content))
    
    async def astream(self, query: str, **kwargs) -> AsyncIterator[str]:
        self.add_to_memory(AgentMessage(role="user", content=query))
        
        messages = self._prepare_messages(query)
        system_prompt = self._build_system_prompt()
        
        full_content = ""
        async for chunk in self.llm.astream(
            messages=messages,
            system_prompt=system_prompt,
            **kwargs
        ):
            full_content += chunk
            yield chunk
        
        self.add_to_memory(AgentMessage(role="assistant", content=full_content))
