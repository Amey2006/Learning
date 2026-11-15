
import asyncio
from mcp import Client


async def main():

    async with Client("http://localhost:8000/mcp") as client:

        # 1. Discover available prompts
        prompts = await client.list_prompts()

        print("Available prompts:")

        for prompt in prompts.prompts:
            print(prompt.name)

        # 2. Request a particular prompt
        result = await client.get_prompt(
            "explain_topic",
            {"topic": "Python decorators"}
        )

        # 3. Display the returned prompt
        print("\nGenerated prompt:")

        for message in result.messages:
            print(message.content)

        from groq import Groq
        from dotenv import load_dotenv
        import os

        load_dotenv()
        groq = Groq(api_key=os.getenv("GROQ_API_KEY"))

        # Extract prompt text
        prompt_text = "\n".join(
            message.content.text
            for message in result.messages
            if hasattr(message.content, "text")
        )

        # Send prompt to Groq
        response = groq.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {"role": "system", "content": prompt_text},
                {"role": "user", "content": "Python decorators"}
            ]
        )

        print(response.choices[0].message.content)

asyncio.run(main())

