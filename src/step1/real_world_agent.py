import urllib.error
import urllib.request
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent
from langchain_deepseek import ChatDeepSeek
import os
from dotenv import load_dotenv

from deepagents import create_deep_agent


load_dotenv()

checkpointer = InMemorySaver()


api_key = os.getenv("BL_API_KEY") or ""
base_url = os.getenv("BL_BASE_URL") or ""
model_name = os.getenv("MODEL") or ""

llm = ChatDeepSeek(
    model=model_name,
    api_key=api_key,
    api_base=base_url,
)


SYSTEM_PROMPT = """您是一位文学数据助手。

## 功能

- `fetch_text_from_url`：从 URL 加载文档文本到对话中。

不要猜测行数或位置——它们基于已保存文件中的工具处理结果."""


@tool
def fetch_text_from_url(url: str) -> str:
    """Fetch the document from a URL."""
    req = urllib.request.Request(
        url=url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; quickstart-research/1.0)"},
    )

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read()

    except urllib.error.URLError as e:
        return f"请求失败:{e}"

    text = raw.decode("utf-8", errors="replace")
    return text


agent = create_agent(
    model=llm,
    tools=[fetch_text_from_url],
    system_prompt=SYSTEM_PROMPT,
    checkpointer=checkpointer,
)

deep_agent = create_deep_agent(
    model=llm,
    tools=[fetch_text_from_url],
    system_prompt=SYSTEM_PROMPT,
    checkpointer=checkpointer,
)

content = f"""古腾堡计划托管了F·斯科特·菲茨杰拉德的《了不起的盖茨比》的完整纯文本版本。

URL：https://www.gutenberg.org/files/64317/64317-0.txt

请尽可能回答以下问题：

1) 在完整的古腾堡文件中，有多少行包含子字符串“Gatsby”（统计行数，而非行内出现次数，每行以换行符结尾）。

2) 文件中第一行包含“Daisy”的行号是多少（从1开始计数）。

3) 用两句话概括原文。

请尽力回答问题 (1) 和 (2)。如果您发现无法使用现有工具和推理方法**验证**某个确切答案，请不要随意编造数字：在该字段中使用“null”，并在“how_you_computed_counts”中详细说明您的限制。

如果遇到任何错误，请报告错误内容和错误信息。"""

agent_result = agent.invoke(
    {"messages": [{"role": "user", "content": content}]},
    config={"configurable": {"thread_id": "great-gatsby-lc"}},
)

deep_agent_result = deep_agent.invoke(
    {"messages": [{"role": "user", "content": content}]},
    config={"configurable": {"thread_id": "great-gatsby-da"}},
)
