from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import ToolMessage


@tool
def add(a: int, b: int) -> int:
    """Add two numbers together."""
    return a + b


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers together."""
    return a * b


@tool
def subtract(a: int, b: int) -> int:
    """Subtract b from a."""
    return a - b


tools = [add, multiply, subtract]

tools_by_name = {
    tool.name: tool
    for tool in tools
}


model = ChatOllama(
    model="llama3.2:3b"
)

model_with_tools = model.bind_tools(tools)


messages = [
    {
        "role": "user",
        "content": "Calculate (25 * 12) + 50."
    }
]


while True:

    # Ask the LLM what to do
    response = model_with_tools.invoke(messages)

    # Add its response to conversation
    messages.append(response)

    # If there are no tool calls, we're done
    if not response.tool_calls:
        print("Final answer:")
        print(response.content)
        break

    # Execute requested tools
    for tool_call in response.tool_calls:

        print(
            f"Calling tool: {tool_call['name']}"
        )

        tool = tools_by_name[tool_call["name"]]

        result = tool.invoke(tool_call["args"])

        print(f"Tool result: {result}")

        messages.append(
            ToolMessage(
                content=str(result),
                tool_call_id=tool_call["id"]
            )
        )