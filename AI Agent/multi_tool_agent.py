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


# All available tools
tools = [add, multiply, subtract]

# Create a lookup table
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
        "content": "What is 25 multiplied by 12?"
    }
]


# Ask the LLM
response = model_with_tools.invoke(messages)

print("Tool calls:")
print(response.tool_calls)

# Add LLM response to conversation
messages.append(response)


# Execute every requested tool
for tool_call in response.tool_calls:

    tool = tools_by_name[tool_call["name"]]

    result = tool.invoke(tool_call["args"])

    print("Tool result:")
    print(result)

    messages.append(
        ToolMessage(
            content=str(result),
            tool_call_id=tool_call["id"]
        )
    )


# Ask LLM for final answer
final_response = model_with_tools.invoke(messages)

print("Final answer:")
print(final_response.content)