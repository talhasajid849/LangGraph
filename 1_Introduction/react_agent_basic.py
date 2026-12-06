from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_tavily import TavilySearch
import datetime

load_dotenv()

llm = ChatOpenAI(model="gpt-6-luna")

search_tool = TavilySearch(
    max_results=5,
    search_depth="basic",  # options: "basic", "advanced", "fast", "ultra-fast"
)

tools = [search_tool]

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="Think step by step before answering and only use tools when needed.",
    debug=True,
)

def get_system_time(format: str = "%Y-%m-%d %H:%M:%S"):
    """Returns the current date and time in the specified format"""

    current_time = datetime.datetime.now()
    formatted_time = current_time.strftime(format)
    return formatted_time

tools = [search_tool, get_system_time]

result = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": "What are the most demanded skills in the Software Industry in before 3 months ago based on real data and in 2027?",
        }
    ]
})

print(result["messages"][-1].content)