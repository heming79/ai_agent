from typing import List, Optional, Dict, Any, AsyncIterator, Iterator
from sparkai.llm.llm import ChatSparkLLM, ChunkPrintHandler
from sparkai.core.messages import ChatMessage as SparkChatMessage

from .base import (
    BaseLLM,
    LLMConfig,
    ChatMessage,
    ChatResponse,
    MessageRole
)


class SparkLLM(BaseLLM):
    provider = "spark"
    
    SPARK_DOMAINS = {
        "spark-v1.5": "general",
        "spark-v2.0": "generalv2",
        "spark-v3.0": "generalv3",
        "spark-v3.5": "generalv3.5",
    }
    
    SPARK_WS_URLS = {
        "spark-v1.5": "ws://spark-api.xf-yun.com/v1.1/chat",
        "spark-v2.0": "ws://spark-api.xf-yun.com/v2.1/chat",
        "spark-v3.0": "ws://spark-api.xf-yun.com/v3.1/chat",
        "spark-v3.5": "ws://spark-api.xf-yun.com/v3.5/chat",
    }
    
    def __init__(self, config: LLMConfig, credentials: Dict[str, Any]):
        super().__init__(config, credentials)
        self._init_client()
    
    def _init_client(self) -> None:
        app_id = self.credentials.get("app_id")
        api_key = self.credentials.get("api_key")
        api_secret = self.credentials.get("api_secret")
        
        model_name = self.config.model_name
        domain = self.SPARK_DOMAINS.get(model_name, "general")
        ws_url = self.SPARK_WS_URLS.get(model_name, "ws://spark-api.xf-yun.com/v1.1/chat")
        
        self._client = ChatSparkLLM(
            spark_api_url=ws_url,
            spark_app_id=app_id,
            spark_api_key=api_key,
            spark_api_secret=api_secret,
            spark_llm_domain=domain,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            streaming=self.config.streaming,
        )
    
    def _init_async_client(self) -> None:
        pass
    
    def _convert_message(self, message: ChatMessage) -> SparkChatMessage:
        role_map = {
            MessageRole.SYSTEM: "system",
            MessageRole.USER: "user",
            MessageRole.ASSISTANT: "assistant",
        }
        role = role_map.get(message.role, "user")
        return SparkChatMessage(role=role, content=message.content)
    
    def _convert_messages(self, messages: List[ChatMessage]) -> List[SparkChatMessage]:
        return [self._convert_message(msg) for msg in messages]
    
    def chat(
        self,
        messages: List[ChatMessage],
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> ChatResponse:
        prepared_messages = self._prepare_messages(messages, system_prompt)
        spark_messages = self._convert_messages(prepared_messages)
        
        response = self._client.invoke(spark_messages, **kwargs)
        
        content = response.content if hasattr(response, "content") else str(response)
        
        return ChatResponse(
            content=content,
            model=self.config.model_name,
            provider=self.provider,
            usage={},
            finish_reason=None,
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
        spark_messages = self._convert_messages(prepared_messages)
        
        for chunk in self._client.stream(spark_messages, **kwargs):
            if chunk.content:
                yield chunk.content
    
    async def astream(
        self,
        messages: List[ChatMessage],
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> AsyncIterator[str]:
        for chunk in self.stream(messages, system_prompt, **kwargs):
            yield chunk
