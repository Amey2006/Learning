from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from langchain_core.tools import tool



@tool
def read_file()->str:
    """Read the local knowledge file and return its contents."""
    with open("knowledge.txt","r") as file:
        return file.read()


model=ChatOllama(
    model="llama3.2:3b"
)


agent2=create_agent(
    model=model,
    tools=[read_file],
    system_prompt = (
    "You are a helpful assistant.\n"
    "1. When answering questions based on tool outputs or context, ONLY use the exact facts "
    "provided in the tool output. Do not assume, elaborate, or add outside knowledge.\n"
    "2. When performing multi-step mathematical calculations, complete every step carefully."
)
)

result=agent2.invoke(
    {
        "messages":[
            {
                "role":"user",
                "content":"What does the knowledge file say about ChromaDB?"
            }
        ]
    }
)
for message in result["messages"]:
    print("\n---")
    print(type(message).__name__)
    print(message)
