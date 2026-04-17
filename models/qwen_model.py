from typing import List, Optional, Dict, Any, AsyncIterator, Iterator
import dashscope
from dashscope import Generation
from http import HTTPStatus

from .base import (
    BaseLLM,
    LLMConfig,
    ChatMessage,
    ChatResponse,
    MessageRole
)


class QwenLLM(BaseLLM):
    provider = "qwen"
    
    def __init__(self, config: LLMConfig, credentials: Dict[str, Any]):
        super().__init__(config, credentials)
        self._init_client()
    
    def _init_client(self) -> None:
        api_key = self.credentials.get("api_key")
        if api_key:
            dashscope.api_key = api_key
    
    def _init_async_client(self) -> None:
        pass
    
    def _convert_messages(self, messages: List[ChatMessage]) -> List[Dict[str, Any]]:
        result = []
        for msg in messages:
            if msg.role == MessageRole.SYSTEM:
                result.append({"role": "system", "content": msg.content})
            elif msg.role == MessageRole.USER:
                result.append({"role": "user", "content": msg.content})
            elif msg.role == MessageRole.ASSISTANT:
                result.append({"role": "assistant", "content": msg.content})
        return result
    
    def _build_generation_params(self, **kwargs) -> Dict[str, Any]:
        params = {
            "model": self.config.model_name,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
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
        qwen_messages = self._convert_messages(prepared_messages)
        params = self._build_generation_params(**kwargs)
        
        response = Generation.call(
            messages=qwen_messages,
            result_format="message",
            **params
        )
        
        if response.status_code != HTTPStatus.OK:
            raise Exception(f"Qwen API error: {response.code} - {response.message}")
        
        output = response.output
        choices = output.get("choices", [])
        content = ""
        finish_reason = None
        
        if choices:
            message = choices[0].get("message", {})
            content = message.get("content", "")
            finish_reason = choices[0].get("finish_reason")
        
        usage = response.usage or {}
        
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
        qwen_messages = self._convert_messages(prepared_messages)
        params = self._build_generation_params(**kwargs)
        
        responses = Generation.call(
            messages=qwen_messages,
            result_format="message",
            stream=True,
            **params
        )
        
        for response in responses:
            if response.status_code != HTTPStatus.OK:
                raise Exception(f"Qwen API error: {response.code} - {response.message}")
            
            output = response.output
            choices = output.get("choices", [])
            if choices:
                delta = choices[0].get("delta", {})
                content = delta.get("content", "")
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
