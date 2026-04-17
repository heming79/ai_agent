from typing import List, Optional, Dict, Any, AsyncIterator, Iterator
import qianfan
from qianfan import ChatCompletion

from .base import (
    BaseLLM,
    LLMConfig,
    ChatMessage,
    ChatResponse,
    MessageRole
)


class ErnieLLM(BaseLLM):
    provider = "ernie"
    
    def __init__(self, config: LLMConfig, credentials: Dict[str, Any]):
        super().__init__(config, credentials)
        self._init_client()
    
    def _init_client(self) -> None:
        api_key = self.credentials.get("api_key")
        secret_key = self.credentials.get("secret_key")
        
        self._client = ChatCompletion(
            model=self.config.model_name,
            ak=api_key,
            sk=secret_key
        )
    
    def _init_async_client(self) -> None:
        pass
    
    def _convert_messages(self, messages: List[ChatMessage]) -> List[Dict[str, Any]]:
        result = []
        for msg in messages:
            if msg.role == MessageRole.USER:
                result.append({"role": "user", "content": msg.content})
            elif msg.role == MessageRole.ASSISTANT:
                result.append({"role": "assistant", "content": msg.content})
        return result
    
    def _build_chat_params(self, **kwargs) -> Dict[str, Any]:
        params = {
            "temperature": self.config.temperature,
            "max_output_tokens": self.config.max_tokens,
            "top_p": self.config.top_p,
        }
        if self.config.stop:
            params["stop"] = self.config.stop
        params.update(self.config.extra_params)
        params.update(kwargs)
        return params
    
    def chat(
        self,
        messages: List[ChatMessage],
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> ChatResponse:
        prepared_messages = self._prepare_messages(messages, system_prompt)
        ernie_messages = self._convert_messages(prepared_messages)
        params = self._build_chat_params(**kwargs)
        
        if system_prompt:
            params["system"] = system_prompt
        
        response = self._client.do(
            messages=ernie_messages,
            **params
        )
        
        body = response.body
        content = body.get("result", "")
        usage = body.get("usage", {})
        finish_reason = body.get("finish_reason")
        
        return ChatResponse(
            content=content,
            model=self.config.model_name,
            provider=self.provider,
            usage=usage,
            finish_reason=finish_reason,
            raw_response=response
        )
    
    async def achat(
        self,
        messages: List[ChatMessage],
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> ChatResponse:
        return self.chat(messages, system_prompt, **kwargs)
    
    def stream(
        self,
        messages: List[ChatMessage],
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> Iterator[str]:
        prepared_messages = self._prepare_messages(messages, system_prompt)
        ernie_messages = self._convert_messages(prepared_messages)
        params = self._build_chat_params(**kwargs)
        
        if system_prompt:
            params["system"] = system_prompt
        
        responses = self._client.do(
            messages=ernie_messages,
            stream=True,
            **params
        )
        
        for response in responses:
            body = response.body
            content = body.get("result", "")
            if content:
                yield content
    
    async def astream(
        self,
        messages: List[ChatMessage],
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> AsyncIterator[str]:
        for chunk in self.stream(messages, system_prompt, **kwargs):
            yield chunk
