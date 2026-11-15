
import asyncio
import json
import os

from dotenv import load_dotenv
from groq import Groq
from mcp import Client
from rich import print as rprint


load_dotenv()

# Connect to Groq
groq = Groq(api_key=os.getenv("GROQ_API_KEY"))

MODEL = "openai/gpt-oss-20b"


async def main():

    # 1. Connect to MCP server
    async with Client("http://localhost:8000/mcp") as mcp_client:

        # 2. Discover available MCP tools
        tool_result = await mcp_client.list_tools()
        print(type(tool_result))
        rprint(tool_result)

        # 3. Convert MCP tools into Groq tool definitions
        groq_tools = []

        for tool in tool_result.tools:
            groq_tools.append({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": tool.input_schema
                }
            })

        print("Available tools:", [t.name for t in tool_result.tools])

        # 4. Get user question
        question = input("\nYou: ")

        messages = [
            {
                "role": "system",
                "content": "You are a helpful assistant. Use calculator tools when mathematical calculations are required."
            },
            {
                "role": "user",
                "content": question
            }
        ]

        # 5. AI tool-calling loop
        for _ in range(5):

            response = groq.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=groq_tools,
                tool_choice="auto"
            )

            ai_message = response.choices[0].message

            # If AI doesn't request a tool, show its answer
            if not ai_message.tool_calls:
                print("\nAI:", ai_message.content)
                break

            messages.append(ai_message)

            # 6. Execute requested MCP tools
            for tool_call in ai_message.tool_calls:

                name = tool_call.function.name

                arguments = json.loads(
                    tool_call.function.arguments
                )

                print(f"\nCalling MCP tool: {name}")
                print("Arguments:", arguments)

                result = await mcp_client.call_tool(
                    name,
                    arguments
                )

                if result.is_error:
                    output = str(result.content)
                elif result.structured_content is not None:
                    output = json.dumps(result.structured_content)
                else:
                    output = "\n".join(
                        block.text
                        for block in result.content
                        if hasattr(block, "text")
                    )

                # 7. Send MCP result back to Groq
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "name": name,
                    "content": output
                })

        else:
            print("Maximum tool-call iterations reached.")


asyncio.run(main())
