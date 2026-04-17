from typing import List, Optional, Dict, Any, AsyncIterator, Iterator
from zhipuai import ZhipuAI

from .base import (
    BaseLLM,
    LLMConfig,
    ChatMessage,
    ChatResponse,
    MessageRole
)


class GLMLLM(BaseLLM):
    provider = "glm"
    
    def __init__(self, config: LLMConfig, credentials: Dict[str, Any]):
        super().__init__(config, credentials)
        self._init_client()
    
    def _init_client(self) -> None:
        api_key = self.credentials.get("api_key")
        self._client = ZhipuAI(api_key=api_key)
    
    def _init_async_client(self) -> None:
        pass
    
    def _convert_message(self, message: ChatMessage) -> Dict[str, Any]:
        result = {"role": message.role.value, "content": message.content}
        if message.name:
            result["name"] = message.name
        if message.function_call:
            result["function_call"] = message.function_call
        return result
    
    def _convert_messages(self, messages: List[ChatMessage]) -> List[Dict[str, Any]]:
        return [self._convert_message(msg) for msg in messages]
    
    def _build_chat_params(self, **kwargs) -> Dict[str, Any]:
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
        glm_messages = self._convert_messages(prepared_messages)
        params = self._build_chat_params(**kwargs)
        
        response = self._client.chat.completions.create(
            messages=glm_messages,
            stream=False,
            **params
        )
        
        content = ""
        usage = {}
        finish_reason = None
        
        if response.choices and len(response.choices) > 0:
            choice = response.choices[0]
            content = choice.message.content or ""
            finish_reason = choice.finish_reason
        
        if hasattr(response, "usage") and response.usage:
            usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            }
        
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
        glm_messages = self._convert_messages(prepared_messages)
        params = self._build_chat_params(**kwargs)
        
        responses = self._client.chat.completions.create(
            messages=glm_messages,
            stream=True,
            **params
        )
        
        for response in responses:
            if response.choices and len(response.choices) > 0:
                delta = response.choices[0].delta
                if delta.content:
                    yield delta.content
    
    async def astream(
        self,
        messages: List[ChatMessage],
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> AsyncIterator[str]:
        for chunk in self.stream(messages, system_prompt, **kwargs):
            yield chunk
