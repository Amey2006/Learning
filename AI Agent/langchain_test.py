from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage,HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool

prompts=ChatPromptTemplate(
    [
         (
        "system",
        "You are a helpful Python tutor. Explain concepts in short & simple."
        ),
        (
        "human",
        "Explain {topic} with a simple example."
        )
    ]
)


model=ChatOllama(
    model="llama3.2:3b"
)

messages = prompts.invoke(
    {"topic":"lambda function"}
)

response=model.invoke(
    messages
)
print(response.content)

print("*"*40)
# print(response)
