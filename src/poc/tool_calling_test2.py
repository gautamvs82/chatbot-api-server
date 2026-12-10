import csv

from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, ToolMessage

INDEX_PRICE_BASE_PATH = "C:/Users/Gautam Solanki/Desktop/projects/tmp"
# 1. Define the tool using the @tool decorator
# The docstring and type hints tell the LLM when and how to use it.
@tool
def fetch_price(index: str, dt: str) -> float:
    """Fetching the price of an index for given date in DD-MMM-YY format"""
    file_name = f"{INDEX_PRICE_BASE_PATH}/{index.upper()}.csv"

    with open(file_name, mode='r', encoding='utf-8') as file:
        reader = csv.DictReader(file)
        for row in reader:
            if row['Date'].strip() == dt.strip():
                return row['Close']
    return 0.0

@tool
def calculate_return(start_price: float, end_price: float) -> float:
    """Calculate the return in percentage given the start price and end price"""
    if start_price <= 0.0 or end_price <= 0.0:
        raise Exception("Start price and end price must be greater than zero.")
    return (end_price - start_price)*100.0 / start_price

# 2. Initialize the ChatOllama model (ensure you pulled a tool-capable model)
# e.g., run `ollama pull llama3.2` in your terminal
llm = ChatOllama(
    model="llama3:8b-instruct-q4_K_M",
    temperature=0
)

# 3. Bind the tool to the LLM
llm_with_tools = llm.bind_tools([fetch_price, calculate_return])

# 4. Step 1: Pass the user's prompt to the model
query = "Could you please show me the return on NIFTY50 over the last one month from today ?"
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
            tool_output = fetch_price.invoke(tool_call["args"])

            # Append the tool result as a ToolMessage referencing the tool_call_id
            messages.append(
                ToolMessage(
                    content=str(tool_output),
                    tool_call_id=tool_call["id"]
                )
            )
        elif tool_call["name"].lower() == "calculate_return":
            tool_output = calculate_return.invoke(tool_call["args"])
            messages.append(
                ToolMessage(
                    content=str(tool_output),
                    tool_call_id=tool_call["id"]
                )
            )

    # 6. Step 3: Pass the tool's execution result back to the LLM for the final answer
    final_response = llm_with_tools.invoke(messages)
    print("\nFinal Answer:", final_response.content)