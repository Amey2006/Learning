
from mcp.server import MCPServer

# Create MCP server
mcp = MCPServer("Calculator Server")


@mcp.tool()
def add_numbers(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


@mcp.tool()
def multiply_numbers(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b


# Student data
students = {
    "101": {
        "name": "Amey",
        "branch": "AIML",
        "year": 2
    },
    "102": {
        "name": "Rahul",
        "branch": "Computer Engineering",
        "year": 3
    }
}


# Create an MCP Resource
@mcp.resource("students://{student_id}")
def get_student(student_id: str) -> str:
    """Get student information using student ID."""

    import json

    student = students.get(student_id)

    if student is None:
        return "Student not found"

    return json.dumps(student)




@mcp.prompt()
def explain_topic(topic: str) -> str:
    """
    Explain a technical topic in simple English
    with an example.
    """

    return f"""
    Explain {topic} in simple English.

    Follow these rules:
    1. Assume I am a beginner.
    2. Explain step by step.
    3. Give a real-life example.
    4. Avoid difficult technical words.
    """
