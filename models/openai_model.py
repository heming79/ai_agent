from typing import List, Optional, Dict, Any, AsyncIterator, Iterator
from langchain_openai import ChatOpenAI
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    SystemMessage,
    FunctionMessage,
    BaseMessage
)
from langchain_core.outputs import ChatGeneration

from .base import (
    BaseLLM,
    LLMConfig,
    ChatMessage,
    ChatResponse,
    MessageRole
)


class OpenAILLM(BaseLLM):
    provider = "openai"
    
    def __init__(self, config: LLMConfig, credentials: Dict[str, Any]):
        super().__init__(config, credentials)
        self._init_client()
    
    def _init_client(self) -> None:
        api_key = self.credentials.get("api_key")
        base_url = self.credentials.get("base_url")
        
        self._client = ChatOpenAI(
            model=self.config.model_name,
            api_key=api_key,
            base_url=base_url,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            timeout=self.config.timeout,
            streaming=self.config.streaming,
        )
    
    def _init_async_client(self) -> None:
        if self._async_client is None:
            self._async_client = self._client
    
    def _convert_message(self, message: ChatMessage) -> BaseMessage:
        if message.role == MessageRole.SYSTEM:
            return SystemMessage(content=message.content)
        elif message.role == MessageRole.USER:
            return HumanMessage(content=message.content)
        elif message.role == MessageRole.ASSISTANT:
            return AIMessage(
                content=message.content,
                additional_kwargs={"function_call": message.function_call} if message.function_call else {}
            )
        elif message.role == MessageRole.FUNCTION:
            return FunctionMessage(content=message.content, name=message.name or "")
        return HumanMessage(content=message.content)
    
    def _convert_messages(self, messages: List[ChatMessage]) -> List[BaseMessage]:
        return [self._convert_message(msg) for msg in messages]
    
    def chat(
        self,
        messages: List[ChatMessage],
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> ChatResponse:
        prepared_messages = self._prepare_messages(messages, system_prompt)
        lc_messages = self._convert_messages(prepared_messages)
        
        response = self._client.invoke(lc_messages, **kwargs)
        
        usage = {}
        if hasattr(response, "response_metadata"):
            metadata = response.response_metadata
            if "token_usage" in metadata:
                usage = metadata["token_usage"]
        
        return ChatResponse(
            content=response.content,
            model=self.config.model_name,
            provider=self.provider,
            usage=usage,
            finish_reason=response.response_metadata.get("finish_reason") if hasattr(response, "response_metadata") else None,
            raw_response=response
        )
    
    async def achat(
        self,
        messages: List[ChatMessage],
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> ChatResponse:
        self._init_async_client()
        prepared_messages = self._prepare_messages(messages, system_prompt)
        lc_messages = self._convert_messages(prepared_messages)
        
        response = await self._async_client.ainvoke(lc_messages, **kwargs)
        
        usage = {}
        if hasattr(response, "response_metadata"):
            metadata = response.response_metadata
            if "token_usage" in metadata:
                usage = metadata["token_usage"]
        
        return ChatResponse(
            content=response.content,
            model=self.config.model_name,
            provider=self.provider,
            usage=usage,
            finish_reason=response.response_metadata.get("finish_reason") if hasattr(response, "response_metadata") else None,
            raw_response=response
        )
    
    def stream(
        self,
        messages: List[ChatMessage],
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> Iterator[str]:
        prepared_messages = self._prepare_messages(messages, system_prompt)
        lc_messages = self._convert_messages(prepared_messages)
        
        for chunk in self._client.stream(lc_messages, **kwargs):
            if chunk.content:
                yield chunk.content
    
    async def astream(
        self,
        messages: List[ChatMessage],
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> AsyncIterator[str]:
        self._init_async_client()
        prepared_messages = self._prepare_messages(messages, system_prompt)
        lc_messages = self._convert_messages(prepared_messages)
        
        async for chunk in self._async_client.astream(lc_messages, **kwargs):
            if chunk.content:
                yield chunk.content
