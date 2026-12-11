import datetime
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from schema import AnswerQuestion, RevisedAnswer

# Actor Agent Prompt
actor_prompt_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an expert AI researcher.
Current time: {time}
1. {first_instruction}
2. Reflect and critique your answer. Be severe to maximize improvement.
3. After the reflection, **list 1-3 search queries separately** for researching improvements. Do not include them inside the reflection.
            """,
        ),
        MessagesPlaceholder(variable_name="messages"),
        ("system", "Answer the user's question above using the required format."),
    ]
).partial(
    time=lambda: datetime.datetime.now().isoformat(),
)

first_responder_prompt_template = actor_prompt_template.partial(
    first_instruction="Provide a detailed ~250 word answer."
)

llm = ChatOpenAI(model="gpt-6-luna")

first_responder_chain = first_responder_prompt_template | llm.bind_tools(
    tools=[AnswerQuestion],
    tool_choice="AnswerQuestion",
)

# Revisor Section
revise_instructions = """Revise your previous answer using the new information.
- You should use the previous critique to add important information to your answer.
  - You MUST include numerical citations in your revised answer to ensure it can be verified.
  - Add a "References" section to the bottom of your answer (which does not count towards the word limit). In form of:
    - [1] https://example.com
    - [2] https://example.com
- You should use the previous critique to remove superfluous information from your answer and make SURE it is not more than 250 words.
"""

revisor_chain = actor_prompt_template.partial(
    first_instruction=revise_instructions
) | llm.bind_tools(
    tools=[RevisedAnswer],
    tool_choice="RevisedAnswer",
)

if __name__ == "__main__":
    response = first_responder_chain.invoke(
        {
            "messages": [
                HumanMessage(
                    content="Write a paragraph on how small business can leverage AI to grow"
                )
            ]
        }
    )
    print(response)