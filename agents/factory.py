from typing import Dict, Any, Optional, Type
from .base import BaseAgent, AgentConfig, AgentType
from .chat_agent import ChatAgent
from .tool_agent import ToolAgent, Tool
from models.base import BaseLLM


class AgentFactory:
    _agent_types: Dict[AgentType, Type[BaseAgent]] = {
        AgentType.CHAT: ChatAgent,
        AgentType.TOOL: ToolAgent,
    }
    
    @classmethod
    def register_agent_type(cls, agent_type: AgentType, agent_class: Type[BaseAgent]) -> None:
        cls._agent_types[agent_type] = agent_class
    
    @classmethod
    def get_available_agent_types(cls) -> list:
        return list(cls._agent_types.keys())
    
    @classmethod
    def create(
        cls,
        agent_type: AgentType,
        llm: BaseLLM,
        config: Optional[AgentConfig] = None,
        tools: Optional[list] = None,
        **kwargs
    ) -> BaseAgent:
        if agent_type not in cls._agent_types:
            raise ValueError(f"Unknown agent type: {agent_type}. Available types: {cls._agent_types.keys()}")
        
        agent_class = cls._agent_types[agent_type]
        
        if config is None:
            config = AgentConfig(agent_type=agent_type)
        
        if agent_type == AgentType.TOOL and tools:
            return agent_class(llm=llm, config=config, tools=tools)
        
        return agent_class(llm=llm, config=config)


def create_agent(
    agent_type: str,
    llm: BaseLLM,
    system_prompt: Optional[str] = None,
    temperature: float = 0.7,
    max_tokens: int = 1024,
    tools: Optional[list] = None,
    **kwargs
) -> BaseAgent:
    try:
        agent_type_enum = AgentType(agent_type)
    except ValueError:
        raise ValueError(f"Invalid agent type: {agent_type}. Must be one of: {[t.value for t in AgentType]}")
    
    config = AgentConfig(
        agent_type=agent_type_enum,
        system_prompt=system_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        **kwargs
    )
    
    return AgentFactory.create(
        agent_type=agent_type_enum,
        llm=llm,
        config=config,
        tools=tools
    )
