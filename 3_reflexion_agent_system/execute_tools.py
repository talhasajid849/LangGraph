import json
from typing import List
from langchain_community.tools import TavilySearchResults
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

# Create the Tavily search tool
tavily_tool = TavilySearchResults(max_results=5)

SUPPORTED_TOOLS = {"AnswerQuestion", "RevisedAnswer"}


def execute_tools(state: List[BaseMessage]) -> List[BaseMessage]:
    last_ai_message: AIMessage = state[-1]

    if not hasattr(last_ai_message, "tool_calls") or not last_ai_message.tool_calls:
        return []

    tool_messages: List[ToolMessage] = []

    for tool_call in last_ai_message.tool_calls:
        call_id = tool_call["id"]
        tool_name = tool_call["name"]

        if tool_name in SUPPORTED_TOOLS:
            search_queries = tool_call.get("args", {}).get("search_queries", [])

            query_results = {}
            for query in search_queries:
                result = tavily_tool.invoke(query)
                query_results[query] = result

            tool_messages.append(
                ToolMessage(
                    content=json.dumps(query_results),
                    tool_call_id=call_id,
                )
            )
        else:
            # Always return a ToolMessage for every call_id so OpenAI never sees an unanswered tool call
            tool_messages.append(
                ToolMessage(
                    content=json.dumps({"error": f"Unsupported tool call: {tool_name}"}),
                    tool_call_id=call_id,
                )
            )

    return tool_messages