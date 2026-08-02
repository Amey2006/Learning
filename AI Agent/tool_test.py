from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage,HumanMessage,ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool



@tool 
def add (a:int,b:int)->int:
    """Add function to add two integers"""
    return a+b

model = ChatOllama(
    model="llama3.2:3b"
)

model_with_tools = model.bind_tools([add])

messages = [
    {
        "role": "user",
        "content": "What is 125 + 375?"
    }
]
response = model_with_tools.invoke(
   messages
)

print("LLM requested:")
print(response.tool_calls)

# 2. Add the LLM response to the conversation
messages.append(response)

# 3. Execute requested tools
for tool_call in response.tool_calls:

    if tool_call["name"] == "add":

        result = add.invoke(tool_call["args"])

        print("Tool result:")
        print(result)

        # 4. Give the tool result back to the LLM
        messages.append(
            ToolMessage(
                content=str(result),
                tool_call_id=tool_call["id"]
            )
        )

# 5. Ask the LLM again
final_response = model_with_tools.invoke(messages)

print("Final answer:")
print(final_response.content)