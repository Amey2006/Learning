
import asyncio
from mcp import Client


async def main():

    async with Client("http://localhost:8000/mcp") as client:

        # Discover available resources
        resources = await client.list_resources()

        print("Available resources:")
        print(type(resources))
        for resource in resources.resources:
            print(resource.uri)

        # Read student 101
        result = await client.read_resource("students://101")
        print(type(result))
        print(result)
        print("\nStudent information:")

        for item in result.contents:
            print(item.text)


asyncio.run(main())
