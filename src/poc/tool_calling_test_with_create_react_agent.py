from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langchain.agents import create_agent


# 1. Define your tool
@tool
def add_numbers(a: int, b: int) -> int:
    """Adds two integers together and returns the result."""
    return a + b


# 2. Initialize the model
llm = ChatOllama(model="llama3.2:3b", temperature=0)

# 3. Pass the LLM and list of tools into create_react_agent
tools = [add_numbers]
agent_executor = create_agent(llm, tools)

# 4. Invoke the agent executor directly
query = "What is 482 plus 931?"
response = agent_executor.invoke({"messages": [("user", query)]})

# 5. Extract the final LLM output
final_message = response["messages"][-1]
print("Final Answer:", final_message.content)