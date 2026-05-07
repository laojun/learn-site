from langchain.agents import create_agent

# from langchain_openai import ChatOpenAI
from langchain_deepseek import ChatDeepSeek
import os
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("BL_API_KEY") or ""
base_url = os.getenv("BL_BASE_URL") or ""
model_name = os.getenv("MODEL") or ""

llm = ChatDeepSeek(
    model=model_name,
    api_key=api_key,
    api_base=base_url,
)


def get_weather(city: str) -> str:
    """获取城市天气"""
    return f"{city} 天气很好"


def main():
    agent = create_agent(
        model=llm,
        tools=[get_weather],
        system_prompt="你是个友好的AI助手",
    )
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "今天杭州天气怎么样?"}]}
    )

    print(result["messages"][-1].content_blocks)


if __name__ == "__main__":
    main()
