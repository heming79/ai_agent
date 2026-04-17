import streamlit as st
import sys
import os
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
import json
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.model_configs import (
    ModelProvider,
    get_available_providers,
    get_provider_models,
    get_model_config
)
from config.settings import get_settings
from models.factory import create_llm
from models.base import LLMConfig, ChatMessage, MessageRole
from agents.factory import create_agent
from agents.base import AgentConfig, AgentType


@dataclass
class ModelTestResult:
    provider: str
    model: str
    response: str
    usage: Dict[str, int]
    latency: float
    error: Optional[str] = None


class AIAgentStudio:
    def __init__(self):
        self.settings = get_settings()
        self._init_session_state()
    
    def _init_session_state(self):
        if "credentials" not in st.session_state:
            st.session_state.credentials = {
                "openai": {"api_key": self.settings.openai_api_key or "", "base_url": self.settings.openai_base_url or ""},
                "qwen": {"api_key": self.settings.dashscope_api_key or ""},
                "ernie": {"api_key": self.settings.qianfan_api_key or "", "secret_key": self.settings.qianfan_secret_key or ""},
                "spark": {"app_id": self.settings.spark_app_id or "", "api_key": self.settings.spark_api_key or "", "api_secret": self.settings.spark_api_secret or ""},
                "glm": {"api_key": self.settings.zhipu_api_key or ""},
            }
        
        if "chat_history" not in st.session_state:
            st.session_state.chat_history = []
        
        if "test_results" not in st.session_state:
            st.session_state.test_results = []
        
        if "selected_models" not in st.session_state:
            st.session_state.selected_models = []
    
    def render_sidebar(self):
        st.sidebar.title("⚙️ 配置")
        
        st.sidebar.subheader("模型提供商配置")
        
        provider_tabs = st.sidebar.tabs([
            "🔑 OpenAI",
            "☁️ 通义千问",
            "🌐 文心一言",
            "🔥 星火",
            "💡 智谱AI"
        ])
        
        with provider_tabs[0]:
            self._render_openai_config()
        
        with provider_tabs[1]:
            self._render_qwen_config()
        
        with provider_tabs[2]:
            self._render_ernie_config()
        
        with provider_tabs[3]:
            self._render_spark_config()
        
        with provider_tabs[4]:
            self._render_glm_config()
        
        st.sidebar.markdown("---")
        st.sidebar.subheader("通用参数")
        
        st.session_state.temperature = st.sidebar.slider(
            "Temperature",
            min_value=0.0,
            max_value=2.0,
            value=0.7,
            step=0.1,
            help="控制输出随机性，0为确定性输出"
        )
        
        st.session_state.max_tokens = st.sidebar.slider(
            "Max Tokens",
            min_value=64,
            max_value=4096,
            value=1024,
            step=64,
            help="最大生成token数"
        )
    
    def _render_openai_config(self):
        st.markdown("**OpenAI / 兼容API**")
        api_key = st.text_input(
            "API Key",
            value=st.session_state.credentials["openai"]["api_key"],
            type="password",
            key="openai_api_key"
        )
        base_url = st.text_input(
            "Base URL (可选)",
            value=st.session_state.credentials["openai"]["base_url"],
            placeholder="https://api.openai.com/v1",
            key="openai_base_url"
        )
        st.session_state.credentials["openai"]["api_key"] = api_key
        st.session_state.credentials["openai"]["base_url"] = base_url
        
        st.markdown("*支持OpenAI官方及兼容API（如Azure OpenAI、OneAPI等）*")
    
    def _render_qwen_config(self):
        st.markdown("**阿里云 通义千问**")
        api_key = st.text_input(
            "API Key (DashScope)",
            value=st.session_state.credentials["qwen"]["api_key"],
            type="password",
            key="qwen_api_key"
        )
        st.session_state.credentials["qwen"]["api_key"] = api_key
        
        st.markdown("*获取API Key: https://dashscope.console.aliyun.com/*")
    
    def _render_ernie_config(self):
        st.markdown("**百度 文心一言**")
        api_key = st.text_input(
            "API Key",
            value=st.session_state.credentials["ernie"]["api_key"],
            type="password",
            key="ernie_api_key"
        )
        secret_key = st.text_input(
            "Secret Key",
            value=st.session_state.credentials["ernie"]["secret_key"],
            type="password",
            key="ernie_secret_key"
        )
        st.session_state.credentials["ernie"]["api_key"] = api_key
        st.session_state.credentials["ernie"]["secret_key"] = secret_key
        
        st.markdown("*获取API Key: https://console.bce.baidu.com/qianfan/*")
    
    def _render_spark_config(self):
        st.markdown("**科大讯飞 星火**")
        app_id = st.text_input(
            "APP ID",
            value=st.session_state.credentials["spark"]["app_id"],
            key="spark_app_id"
        )
        api_key = st.text_input(
            "API Key",
            value=st.session_state.credentials["spark"]["api_key"],
            type="password",
            key="spark_api_key"
        )
        api_secret = st.text_input(
            "API Secret",
            value=st.session_state.credentials["spark"]["api_secret"],
            type="password",
            key="spark_api_secret"
        )
        st.session_state.credentials["spark"]["app_id"] = app_id
        st.session_state.credentials["spark"]["api_key"] = api_key
        st.session_state.credentials["spark"]["api_secret"] = api_secret
        
        st.markdown("*获取API Key: https://console.xfyun.cn/services/bm35*")
    
    def _render_glm_config(self):
        st.markdown("**智谱AI GLM**")
        api_key = st.text_input(
            "API Key",
            value=st.session_state.credentials["glm"]["api_key"],
            type="password",
            key="glm_api_key"
        )
        st.session_state.credentials["glm"]["api_key"] = api_key
        
        st.markdown("*获取API Key: https://open.bigmodel.cn/usercenter/apikeys*")
    
    def render_main_content(self):
        st.title("🤖 AI Agent Studio")
        st.markdown("一个用于学习和测试AI Agent开发的工具平台")
        
        tab1, tab2, tab3 = st.tabs([
            "💬 对话测试",
            "📊 模型对比",
            "📚 学习资源"
        ])
        
        with tab1:
            self._render_chat_tab()
        
        with tab2:
            self._render_comparison_tab()
        
        with tab3:
            self._render_learning_tab()
    
    def _render_chat_tab(self):
        st.header("对话测试")
        
        col1, col2 = st.columns([1, 3])
        
        with col1:
            st.subheader("选择模型")
            
            providers = get_available_providers()
            provider_names = {p: self._get_provider_display_name(p) for p in providers}
            
            selected_provider = st.selectbox(
                "模型提供商",
                options=list(providers),
                format_func=lambda x: provider_names[x],
                key="chat_provider"
            )
            
            models = get_provider_models(selected_provider)
            selected_model = st.selectbox(
                "选择模型",
                options=models,
                format_func=lambda x: x.display_name,
                key="chat_model"
            )
            
            st.markdown(f"**描述**: {selected_model.description}")
            st.markdown(f"**最大Token**: {selected_model.max_tokens}")
            
            agent_type = st.selectbox(
                "Agent类型",
                options=[AgentType.CHAT, AgentType.TOOL],
                format_func=lambda x: "对话Agent" if x == AgentType.CHAT else "工具Agent",
                key="chat_agent_type"
            )
            
            system_prompt = st.text_area(
                "系统提示词 (可选)",
                value="你是一个有帮助的AI助手。",
                height=100,
                key="chat_system_prompt"
            )
        
        with col2:
            st.subheader("对话")
            
            chat_container = st.container(height=400)
            
            with chat_container:
                for msg in st.session_state.chat_history:
                    with st.chat_message(msg["role"]):
                        st.markdown(msg["content"])
            
            user_input = st.chat_input("输入你的问题...")
            
            if user_input:
                st.session_state.chat_history.append({"role": "user", "content": user_input})
                
                with chat_container:
                    with st.chat_message("user"):
                        st.markdown(user_input)
                    
                    with st.chat_message("assistant"):
                        with st.spinner("思考中..."):
                            try:
                                response = self._run_chat(
                                    provider=selected_provider,
                                    model=selected_model,
                                    agent_type=agent_type,
                                    system_prompt=system_prompt,
                                    user_input=user_input
                                )
                                st.markdown(response)
                                st.session_state.chat_history.append({"role": "assistant", "content": response})
                            except Exception as e:
                                st.error(f"错误: {str(e)}")
            
            if st.button("清空对话", key="clear_chat"):
                st.session_state.chat_history = []
                st.rerun()
    
    def _render_comparison_tab(self):
        st.header("模型对比测试")
        
        st.markdown("选择多个模型进行对比测试，观察不同模型对同一问题的响应差异。")
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("选择测试模型")
            
            providers = get_available_providers()
            
            selected_models = []
            
            for provider in providers:
                provider_name = self._get_provider_display_name(provider)
                models = get_provider_models(provider)
                
                with st.expander(f"{provider_name} ({len(models)}个模型)"):
                    for model in models:
                        is_selected = st.checkbox(
                            model.display_name,
                            value=False,
                            key=f"compare_{provider.value}_{model.model_name}"
                        )
                        if is_selected:
                            selected_models.append((provider, model))
            
            st.session_state.selected_models = selected_models
            
            st.markdown(f"**已选择 {len(selected_models)} 个模型**")
        
        with col2:
            st.subheader("测试输入")
            
            test_prompt = st.text_area(
                "输入测试Prompt",
                value="请用简洁的语言解释什么是人工智能？",
                height=100,
                key="compare_prompt"
            )
            
            system_prompt = st.text_area(
                "系统提示词 (可选)",
                value="你是一个专业的AI助手，请用简洁明了的语言回答问题。",
                height=80,
                key="compare_system_prompt"
            )
            
            col_run, col_clear = st.columns([1, 1])
            
            with col_run:
                run_test = st.button("开始对比测试", type="primary", use_container_width=True)
            
            with col_clear:
                if st.button("清空结果", use_container_width=True):
                    st.session_state.test_results = []
                    st.rerun()
            
            if run_test:
                if not selected_models:
                    st.warning("请至少选择一个模型进行测试")
                else:
                    st.session_state.test_results = []
                    
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    for i, (provider, model) in enumerate(selected_models):
                        status_text.text(f"正在测试: {self._get_provider_display_name(provider)} - {model.display_name}")
                        progress_bar.progress((i) / len(selected_models))
                        
                        try:
                            start_time = time.time()
                            response = self._run_chat(
                                provider=provider,
                                model=model,
                                agent_type=AgentType.CHAT,
                                system_prompt=system_prompt,
                                user_input=test_prompt
                            )
                            latency = time.time() - start_time
                            
                            result = ModelTestResult(
                                provider=provider.value,
                                model=model.model_name,
                                response=response,
                                usage={},
                                latency=latency
                            )
                            st.session_state.test_results.append(result)
                            
                        except Exception as e:
                            result = ModelTestResult(
                                provider=provider.value,
                                model=model.model_name,
                                response="",
                                usage={},
                                latency=0,
                                error=str(e)
                            )
                            st.session_state.test_results.append(result)
                    
                    progress_bar.progress(1.0)
                    status_text.text("测试完成!")
        
        if st.session_state.test_results:
            st.markdown("---")
            st.subheader("测试结果")
            
            results = st.session_state.test_results
            
            col_metrics = st.columns(len(results))
            for i, result in enumerate(results):
                with col_metrics[i]:
                    provider_name = self._get_provider_display_name(ModelProvider(result.provider))
                    st.metric(
                        label=f"{provider_name}",
                        value=f"{result.latency:.2f}s" if not result.error else "错误",
                        delta=None
                    )
            
            for result in results:
                provider_name = self._get_provider_display_name(ModelProvider(result.provider))
                
                with st.expander(f"{provider_name} - {result.model}", expanded=True):
                    if result.error:
                        st.error(f"错误: {result.error}")
                    else:
                        st.markdown(f"**响应时间**: {result.latency:.2f}秒")
                        st.markdown("**响应内容**:")
                        st.markdown(result.response)
    
    def _render_learning_tab(self):
        st.header("学习资源")
        
        st.markdown("""
        ## 📚 AI Agent 开发学习指南
        
        ### 1. 基础概念
        
        **什么是 AI Agent？**
        AI Agent 是一个能够自主感知环境、做出决策并执行动作的智能体。它通常包含以下核心组件：
        
        - **感知模块**: 接收和理解用户输入
        - **推理模块**: 基于输入进行思考和决策
        - **动作模块**: 执行具体的操作（调用工具、生成回复等）
        - **记忆模块**: 存储历史对话和知识
        
        ### 2. 项目架构
        
        本项目采用模块化设计，主要包含以下模块：
        
        ```
        ai_agent/
        ├── config/          # 配置管理
        │   ├── settings.py      # 全局设置
        │   └── model_configs.py # 模型配置
        ├── models/          # 大模型接口
        │   ├── base.py          # 基础接口定义
        │   ├── factory.py       # 模型工厂
        │   ├── openai_model.py  # OpenAI
        │   ├── qwen_model.py    # 通义千问
        │   ├── ernie_model.py   # 文心一言
        │   ├── spark_model.py   # 星火
        │   └── glm_model.py     # 智谱AI
        ├── agents/          # Agent核心
        │   ├── base.py          # 基础Agent
        │   ├── factory.py       # Agent工厂
        │   ├── chat_agent.py    # 对话Agent
        │   └── tool_agent.py    # 工具Agent
        └── ui/              # 用户界面
            └── app.py           # Streamlit应用
        ```
        
        ### 3. 快速开始
        
        **安装依赖:**
        ```bash
        pip install -r requirements.txt
        ```
        
        **配置API Key:**
        可以通过以下方式配置：
        1. 在界面左侧配置面板输入
        2. 创建 `.env` 文件，参考 `.env.example`
        
        **运行应用:**
        ```bash
        streamlit run ui/app.py
        ```
        
        ### 4. 代码示例
        
        **基础对话示例:**
        ```python
        from models.factory import create_llm
        from agents.factory import create_agent
        from agents.base import AgentType
        
        # 创建LLM实例
        llm = create_llm(
            provider="openai",
            model_name="gpt-3.5-turbo",
            credentials={"api_key": "your-api-key"},
            temperature=0.7
        )
        
        # 创建Agent
        agent = create_agent(
            agent_type=AgentType.CHAT,
            llm=llm,
            system_prompt="你是一个有帮助的AI助手"
        )
        
        # 运行对话
        response = agent.run("你好，请介绍一下自己")
        print(response.content)
        ```
        
        **工具Agent示例:**
        ```python
        from agents.tool_agent import Tool
        
        # 定义工具
        def get_weather(city: str) -> str:
            return f"{city}今天天气晴朗，温度25°C"
        
        weather_tool = Tool(
            name="get_weather",
            description="获取指定城市的天气信息",
            parameters={
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名称"}
                },
                "required": ["city"]
            },
            func=get_weather
        )
        
        # 创建带工具的Agent
        agent = create_agent(
            agent_type=AgentType.TOOL,
            llm=llm,
            tools=[weather_tool]
        )
        
        response = agent.run("北京今天天气怎么样？")
        print(response.content)
        ```
        
        ### 5. 国内大模型对比
        
        | 提供商 | 模型名称 | 特点 | 官网 |
        |--------|----------|------|------|
        | 阿里云 | 通义千问 | 中文理解强，支持长上下文 | dashscope.aliyun.com |
        | 百度 | 文心一言 | 知识图谱丰富，搜索能力强 | console.bce.baidu.com/qianfan |
        | 科大讯飞 | 星火 | 语音交互强，多模态 | console.xfyun.cn |
        | 智谱AI | GLM | 开源友好，学术支持 | open.bigmodel.cn |
        
        ### 6. 进阶学习资源
        
        **官方文档:**
        - LangChain: https://python.langchain.com/
        - LangChain 中文: https://python.langchain.com.cn/
        
        **推荐书籍:**
        - 《Building Large Language Model Applications from Scratch》
        - 《LangChain实战》
        
        **开源项目:**
        - LangChain: https://github.com/langchain-ai/langchain
        - AutoGPT: https://github.com/Significant-Gravitas/AutoGPT
        - AgentGPT: https://github.com/reworkd/AgentGPT
        """)
    
    def _get_provider_display_name(self, provider: ModelProvider) -> str:
        names = {
            ModelProvider.OPENAI: "OpenAI",
            ModelProvider.QWEN: "通义千问",
            ModelProvider.ERNIE: "文心一言",
            ModelProvider.SPARK: "星火",
            ModelProvider.GLM: "智谱AI",
        }
        return names.get(provider, provider.value)
    
    def _run_chat(
        self,
        provider: ModelProvider,
        model,
        agent_type: AgentType,
        system_prompt: str,
        user_input: str
    ) -> str:
        credentials = st.session_state.credentials.get(provider.value, {})
        
        if not credentials:
            raise ValueError(f"未找到 {self._get_provider_display_name(provider)} 的配置")
        
        required_creds = model.required_credentials
        for cred in required_creds:
            if not credentials.get(cred):
                raise ValueError(f"请先配置 {self._get_provider_display_name(provider)} 的 {cred}")
        
        llm = create_llm(
            provider=provider.value,
            model_name=model.model_name,
            credentials=credentials,
            temperature=st.session_state.temperature,
            max_tokens=st.session_state.max_tokens
        )
        
        agent = create_agent(
            agent_type=agent_type.value,
            llm=llm,
            system_prompt=system_prompt if system_prompt else None
        )
        
        response = agent.run(user_input)
        return response.content


def main():
    st.set_page_config(
        page_title="AI Agent Studio",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    app = AIAgentStudio()
    app.render_sidebar()
    app.render_main_content()


def run_app():
    main()


if __name__ == "__main__":
    main()
