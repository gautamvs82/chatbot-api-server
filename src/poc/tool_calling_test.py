from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, ToolMessage


# 1. Define the tool using the @tool decorator
# The docstring and type hints tell the LLM when and how to use it.
@tool
def add_numbers(a: int, b: int) -> int:
    """Adds two integers together and returns the result."""
    return a + b


# 2. Initialize the ChatOllama model (ensure you pulled a tool-capable model)
# e.g., run `ollama pull llama3.2` in your terminal
llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

# 3. Bind the tool to the LLM
llm_with_tools = llm.bind_tools([add_numbers])

# 4. Step 1: Pass the user's prompt to the model
query = "What is 482 plus 931?"
messages = [HumanMessage(content=query)]

ai_msg = llm_with_tools.invoke(messages)
messages.append(ai_msg)

# Check if the LLM requested a tool call
print("LLM Output Tool Calls:", ai_msg.tool_calls)

# 5. Step 2: Execute the tool locally if requested
if ai_msg.tool_calls:
    for tool_call in ai_msg.tool_calls:
        # Match the requested tool name with our local function
        if tool_call["name"].lower() == "add_numbers":
            # Execute the python tool with arguments extracted by the LLM
            tool_output = add_numbers.invoke(tool_call["args"])

            # Append the tool result as a ToolMessage referencing the tool_call_id
            messages.append(
                ToolMessage(
                    content=str(tool_output),
                    tool_call_id=tool_call["id"]
                )
            )

    # 6. Step 3: Pass the tool's execution result back to the LLM for the final answer
    final_response = llm_with_tools.invoke(messages)
    print("\nFinal Answer:", final_response.content)