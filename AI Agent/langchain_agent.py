from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from langchain_core.tools import tool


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


model = ChatOllama(
    model="llama3.2:3b"
)

agent = create_agent(
    model=model,
    tools=[add, multiply, subtract],
    system_prompt=(
        "You are a helpful mathematical assistant. "
        "Use the available tools when appropriate."
    )
)

result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "Calculate (25 * 12) + 50."
            }
        ]
    }
)

for message in result["messages"]:
    print("\n---")
    print(type(message).__name__)
    print(message)