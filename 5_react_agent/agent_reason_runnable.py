import datetime
import json
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.agents import AgentAction, AgentFinish
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda
from langchain_tavily import TavilySearch

load_dotenv()

llm = ChatOpenAI(model="gpt-6-luna")

search_tool = TavilySearch(search_depth="basic")


@tool
def get_system_time(format: str = "%Y-%m-%d %H:%M:%S"):
    """Return the current date and time in the specific format."""
    current_time = datetime.datetime.now()
    formatted_time = current_time.strftime(format)
    return formatted_time


tools = [search_tool, get_system_time]

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant with access to web search and system time tools."),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])


def format_scratchpad(intermediate_steps):
    messages = []
    for action, observation in intermediate_steps:
        messages.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": action.log,
                "type": "function",
                "function": {
                    "name": action.tool,
                    "arguments": json.dumps(
                        action.tool_input
                        if isinstance(action.tool_input, dict)
                        else {"input": action.tool_input}
                    ),
                },
            }],
        })
        messages.append({
            "role": "tool",
            "tool_call_id": action.log,
            "content": str(observation),
        })
    return messages


def parse_output(ai_message):
    if ai_message.tool_calls:
        tool_call = ai_message.tool_calls[0]
        return AgentAction(
            tool=tool_call["name"],
            tool_input=tool_call["args"],
            log=tool_call["id"],
        )
    return AgentFinish(
        return_values={"output": ai_message.content},
        log=str(ai_message.content),
    )


react_agent_runnable = (
    {
        "input": lambda x: x["input"],
        "agent_scratchpad": lambda x: format_scratchpad(x.get("intermediate_steps", [])),
    }
    | prompt
    | llm.bind_tools(tools)
    | RunnableLambda(parse_output)
)