from typing import List, Optional, Dict, Any, AsyncIterator, Iterator, Callable
from dataclasses import dataclass, field
import json

from .base import (
    BaseAgent,
    AgentConfig,
    AgentResponse,
    AgentMessage,
    AgentType
)
from models.base import BaseLLM, ChatMessage, MessageRole


@dataclass
class Tool:
    name: str
    description: str
    parameters: Dict[str, Any]
    func: Callable
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters
            }
        }


class ToolAgent(BaseAgent):
    agent_type = AgentType.TOOL
    
    def __init__(
        self,
        llm: BaseLLM,
        config: Optional[AgentConfig] = None,
        tools: Optional[List[Tool]] = None
    ):
        if config is None:
            config = AgentConfig(agent_type=AgentType.TOOL)
        super().__init__(llm, config)
        self.tools: Dict[str, Tool] = {}
        if tools:
            for tool in tools:
                self.register_tool(tool)
    
    def register_tool(self, tool: Tool) -> None:
        self.tools[tool.name] = tool
    
    def unregister_tool(self, tool_name: str) -> None:
        if tool_name in self.tools:
            del self.tools[tool_name]
    
    def get_tools_list(self) -> List[Dict[str, Any]]:
        return [tool.to_dict() for tool in self.tools.values()]
    
    def _execute_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        if tool_name not in self.tools:
            return f"Error: Tool '{tool_name}' not found"
        
        tool = self.tools[tool_name]
        try:
            result = tool.func(**arguments)
            return str(result)
        except Exception as e:
            return f"Error executing tool '{tool_name}': {str(e)}"
    
    def _build_tool_system_prompt(self) -> str:
        base_prompt = self.config.system_prompt or ""
        tool_descriptions = []
        
        for tool_name, tool in self.tools.items():
            tool_descriptions.append(
                f"- {tool_name}: {tool.description}\n"
                f"  Parameters: {json.dumps(tool.parameters, ensure_ascii=False)}"
            )
        
        tool_prompt = (
            "你是一个可以使用工具的AI助手。当用户的问题需要使用工具时，"
            "请使用以下格式调用工具：\n"
            "```tool_call\n"
            '{"name": "工具名", "arguments": {"参数名": "参数值"}}\n'
            "```\n"
            "如果不需要使用工具，请直接回答用户的问题。\n\n"
            "可用工具：\n" + "\n".join(tool_descriptions)
        )
        
        if base_prompt:
            return base_prompt + "\n\n" + tool_prompt
        return tool_prompt
    
    def _parse_tool_call(self, content: str) -> Optional[Dict[str, Any]]:
        import re
        pattern = r'```tool_call\s*\n(.*?)\n```'
        match = re.search(pattern, content, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                return None
        return None
    
    def run(self, query: str, **kwargs) -> AgentResponse:
        self.add_to_memory(AgentMessage(role="user", content=query))
        self.thought_process = []
        
        messages = self.get_memory_context()
        messages.append(ChatMessage(role=MessageRole.USER, content=query))
        
        system_prompt = self._build_tool_system_prompt() if self.tools else self._build_system_prompt()
        
        iteration = 0
        final_response = None
        
        while iteration < self.config.max_iterations:
            iteration += 1
            
            response = self.llm.chat(
                messages=messages,
                system_prompt=system_prompt,
                **kwargs
            )
            
            self.thought_process.append(f"Iteration {iteration}: {response.content[:100]}...")
            
            tool_call = self._parse_tool_call(response.content)
            
            if tool_call and self.tools:
                tool_name = tool_call.get("name")
                arguments = tool_call.get("arguments", {})
                
                self.thought_process.append(f"Calling tool: {tool_name} with args: {arguments}")
                
                tool_result = self._execute_tool(tool_name, arguments)
                
                messages.append(ChatMessage(role=MessageRole.ASSISTANT, content=response.content))
                messages.append(ChatMessage(
                    role=MessageRole.FUNCTION,
                    content=tool_result,
                    name=tool_name
                ))
            else:
                final_response = response
                break
        
        if final_response is None:
            final_response = response
        
        self.add_to_memory(AgentMessage(role="assistant", content=final_response.content))
        
        return AgentResponse(
            content=final_response.content,
            agent_type=self.agent_type.value,
            model=final_response.model,
            provider=final_response.provider,
            thought_process=self.thought_process.copy(),
            usage=final_response.usage,
            metadata={"finish_reason": final_response.finish_reason, "iterations": iteration}
        )
    
    async def arun(self, query: str, **kwargs) -> AgentResponse:
        return self.run(query, **kwargs)
    
    def stream(self, query: str, **kwargs) -> Iterator[str]:
        response = self.run(query, **kwargs)
        yield response.content
    
    async def astream(self, query: str, **kwargs) -> AsyncIterator[str]:
        response = await self.arun(query, **kwargs)
        yield response.content
