# AI Agent Studio

一个用于学习和测试AI Agent开发的工具平台，基于LangChain构建，支持国内主流大模型接口。

## 🌟 功能特性

- **多模型支持**: 集成OpenAI、通义千问、文心一言、星火、智谱AI等主流大模型
- **可视化配置**: 友好的Web界面，支持动态配置API密钥和模型参数
- **模型对比测试**: 同时选择多个模型进行对比测试，直观比较不同模型的响应效果
- **模块化设计**: 清晰的代码结构，便于学习和扩展
- **Agent框架**: 支持对话Agent、工具Agent等多种Agent类型

## 📁 项目结构

```
ai_agent/
├── config/                 # 配置管理模块
│   ├── __init__.py
│   ├── settings.py         # 全局设置管理
│   └── model_configs.py    # 模型配置定义
├── models/                 # 大模型接口模块
│   ├── __init__.py
│   ├── base.py             # 基础接口定义
│   ├── factory.py          # 模型工厂
│   ├── openai_model.py     # OpenAI接口
│   ├── qwen_model.py       # 通义千问接口
│   ├── ernie_model.py      # 文心一言接口
│   ├── spark_model.py      # 星火接口
│   └── glm_model.py        # 智谱AI接口
├── agents/                 # Agent核心模块
│   ├── __init__.py
│   ├── base.py             # 基础Agent定义
│   ├── factory.py          # Agent工厂
│   ├── chat_agent.py       # 对话Agent
│   └── tool_agent.py       # 工具Agent
├── ui/                     # 用户界面模块
│   ├── __init__.py
│   └── app.py              # Streamlit应用
├── tests/                  # 测试模块
│   ├── __init__.py
│   └── test_models.py      # 单元测试
├── main.py                 # 主入口
├── requirements.txt        # 依赖列表
├── .env.example            # 环境变量示例
└── README.md               # 项目文档
```

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置API密钥

有两种方式配置API密钥：

**方式一：通过界面配置**
运行应用后，在左侧配置面板输入各模型的API密钥。

**方式二：通过环境变量配置**
复制 `.env.example` 为 `.env`，然后填入你的API密钥：

```bash
cp .env.example .env
```

编辑 `.env` 文件：

```env
# OpenAI / 兼容API
OPENAI_API_KEY=sk-xxx
OPENAI_BASE_URL=https://api.openai.com/v1

# 通义千问
DASHSCOPE_API_KEY=sk-xxx

# 文心一言
QIANFAN_API_KEY=xxx
QIANFAN_SECRET_KEY=xxx

# 星火
SPARK_APP_ID=xxx
SPARK_API_KEY=xxx
SPARK_API_SECRET=xxx

# 智谱AI
ZHIPU_API_KEY=xxx
```

### 3. 运行应用

```bash
streamlit run ui/app.py
```

或者：

```bash
python -m streamlit run ui/app.py
```

应用将在浏览器中自动打开，默认地址为 `http://localhost:8501`

## 📖 使用指南

### 界面功能

应用包含三个主要标签页：

#### 1. 对话测试
- 选择模型提供商和具体模型
- 配置Agent类型（对话Agent/工具Agent）
- 设置系统提示词
- 进行多轮对话测试

#### 2. 模型对比
- 同时选择多个模型进行对比
- 输入测试Prompt
- 查看各模型的响应时间和内容
- 直观比较不同模型的表现

#### 3. 学习资源
- 项目架构说明
- 快速开始教程
- 代码示例
- 国内大模型对比
- 进阶学习资源

### 代码示例

#### 基础对话示例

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

#### 工具Agent示例

```python
from agents.tool_agent import Tool
from models.factory import create_llm
from agents.factory import create_agent
from agents.base import AgentType

# 定义工具函数
def get_weather(city: str) -> str:
    """获取指定城市的天气信息"""
    return f"{city}今天天气晴朗，温度25°C"

# 创建工具定义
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

# 创建LLM
llm = create_llm(
    provider="qwen",
    model_name="qwen-turbo",
    credentials={"api_key": "your-api-key"}
)

# 创建带工具的Agent
agent = create_agent(
    agent_type=AgentType.TOOL,
    llm=llm,
    tools=[weather_tool]
)

# 运行对话
response = agent.run("北京今天天气怎么样？")
print(response.content)
```

#### 异步调用示例

```python
import asyncio
from models.factory import create_llm
from agents.factory import create_agent
from agents.base import AgentType

async def main():
    llm = create_llm(
        provider="glm",
        model_name="glm-3-turbo",
        credentials={"api_key": "your-api-key"}
    )
    
    agent = create_agent(agent_type=AgentType.CHAT, llm=llm)
    
    # 异步调用
    response = await agent.arun("什么是机器学习？")
    print(response.content)
    
    # 流式输出
    async for chunk in agent.astream("解释一下深度学习"):
        print(chunk, end="")

asyncio.run(main())
```

## 🔧 支持的模型

### OpenAI / 兼容API
- `gpt-3.5-turbo` - GPT-3.5 Turbo，快速且经济实惠
- `gpt-4` - GPT-4，更强大的推理能力
- `gpt-4-turbo-preview` - GPT-4 Turbo，最新版本

### 阿里云 通义千问
- `qwen-turbo` - 通义千问 Turbo，快速响应
- `qwen-plus` - 通义千问 Plus，更强能力
- `qwen-max` - 通义千问 Max，最强大版本
- `qwen-long` - 通义千问 Long，超长上下文

### 百度 文心一言
- `ernie-3.5` - 文心一言 3.5，稳定可靠
- `ernie-4.0` - 文心一言 4.0，更强能力
- `ernie-speed` - 文心一言 Speed，极速响应

### 科大讯飞 星火
- `spark-v1.5` - 星火 V1.5
- `spark-v2.0` - 星火 V2.0
- `spark-v3.0` - 星火 V3.0，最新版本

### 智谱AI GLM
- `glm-3-turbo` - GLM-3 Turbo，快速高效
- `glm-4` - GLM-4，强大推理
- `glm-4v` - GLM-4V，多模态能力

## 📊 国内大模型对比

| 提供商 | 模型名称 | 特点 | API获取地址 |
|--------|----------|------|-------------|
| 阿里云 | 通义千问 | 中文理解强，支持长上下文 | [dashscope.console.aliyun.com](https://dashscope.console.aliyun.com/) |
| 百度 | 文心一言 | 知识图谱丰富，搜索能力强 | [console.bce.baidu.com/qianfan](https://console.bce.baidu.com/qianfan/) |
| 科大讯飞 | 星火 | 语音交互强，多模态 | [console.xfyun.cn/services/bm35](https://console.xfyun.cn/services/bm35) |
| 智谱AI | GLM | 开源友好，学术支持 | [open.bigmodel.cn/usercenter/apikeys](https://open.bigmodel.cn/usercenter/apikeys) |

## 🧪 运行测试

项目包含完整的单元测试，运行以下命令执行测试：

```bash
pytest tests/ -v
```

或者使用详细输出：

```bash
pytest tests/test_models.py -v --tb=short
```

## 📚 学习资源

### 官方文档
- [LangChain Python 文档](https://python.langchain.com/)
- [LangChain 中文文档](https://python.langchain.com.cn/)

### 推荐书籍
- 《Building Large Language Model Applications from Scratch》
- 《LangChain实战》

### 开源项目
- [LangChain](https://github.com/langchain-ai/langchain) - 构建LLM应用的框架
- [AutoGPT](https://github.com/Significant-Gravitas/AutoGPT) - 自主AI Agent
- [AgentGPT](https://github.com/reworkd/AgentGPT) - 浏览器中的AI Agent

## 🔄 扩展开发

### 添加新的模型提供商

1. 在 `config/model_configs.py` 中添加新的 `ModelProvider` 枚举值
2. 创建新的模型适配器类，继承 `BaseLLM`
3. 在 `models/factory.py` 中注册新的提供商

### 添加新的Agent类型

1. 在 `agents/base.py` 中添加新的 `AgentType` 枚举值
2. 创建新的Agent类，继承 `BaseAgent`
3. 在 `agents/factory.py` 中注册新的Agent类型

## 📝 许可证

MIT License

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

---

**提示**: 这是一个学习项目，旨在帮助开发者快速入门AI Agent开发。在生产环境中使用时，请根据实际需求进行适当的修改和优化。
