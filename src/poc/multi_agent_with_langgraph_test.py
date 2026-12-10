import os
import json
from typing import Dict, Any, List, TypedDict
from pydantic import BaseModel, Field

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END

# Set your API Key
# os.environ["OPENAI_API_KEY"] = "your-api-key"
llm = ChatOllama(model="llama3.2:3b", temperature=0)


# ==========================================
# 1. DEFINE STATE & SCHEMAS
# ==========================================

class TravelState(TypedDict):
    user_request: str
    destination: str
    duration_days: int
    budget_usd: float
    flight_options: str
    hotel_options: str
    sightseeing_options: str
    final_itinerary: str


class ExtractedDetails(BaseModel):
    destination: str = Field(description="Target destination city/country")
    duration_days: int = Field(description="Number of trip days")
    budget_usd: float = Field(description="Total trip budget in USD")


# ==========================================
# 2. AGENT NODE FUNCTIONS
# ==========================================

def intent_extractor_agent(state: TravelState) -> Dict[str, Any]:
    """Extracts key travel details from the natural language prompt."""
    structured_llm = llm.with_structured_output(ExtractedDetails)
    prompt = f"Extract trip details from this request: {state['user_request']}"
    details: ExtractedDetails = structured_llm.invoke(prompt)

    return {
        "destination": details.destination,
        "duration_days": details.duration_days,
        "budget_usd": details.budget_usd
    }


def flight_search_agent(state: TravelState) -> Dict[str, Any]:
    """Searches for optimal flight options based on location and budget."""
    prompt = f"""
    Find 2 mock flight options to {state['destination']} for a {state['duration_days']}-day trip.
    Total budget is ${state['budget_usd']}. 
    Provide airline names, estimated price, and flight durations.
    """
    response = llm.invoke([SystemMessage(content="You are a flight search assistant."), HumanMessage(content=prompt)])
    return {"flight_options": response.content}


def hotel_search_agent(state: TravelState) -> Dict[str, Any]:
    """Finds accommodations based on location and budget allocation."""
    prompt = f"""
    Recommend 2 hotel accommodations in {state['destination']} for {state['duration_days']} nights.
    Allocate a reasonable portion of the total ${state['budget_usd']} budget.
    Provide hotel names, night rates, location highlights, and key amenities.
    """
    response = llm.invoke([SystemMessage(content="You are a hotel booking specialist."), HumanMessage(content=prompt)])
    return {"hotel_options": response.content}


def sightseeing_agent(state: TravelState) -> Dict[str, Any]:
    """Curates key local attractions and activities."""
    prompt = f"""
    Suggest top attractions and activities in {state['destination']} for a {state['duration_days']}-day trip.
    Group them logically into morning and afternoon slots.
    """
    response = llm.invoke(
        [SystemMessage(content="You are a local tour guide and sightseeing expert."), HumanMessage(content=prompt)])
    return {"sightseeing_options": response.content}


def itinerary_synthesizer_agent(state: TravelState) -> Dict[str, Any]:
    """Combines flight, hotel, and activity data into a day-by-day travel plan."""
    prompt = f"""
    Synthesize a comprehensive day-by-day travel itinerary for a {state['duration_days']}-day trip to {state['destination']}.
    Overall Budget: ${state['budget_usd']}

    Use the following agent outputs:
    FLIGHT DETAILS:
    {state['flight_options']}

    HOTEL DETAILS:
    {state['hotel_options']}

    SIGHTSEEING ACTIVITIES:
    {state['sightseeing_options']}

    Structure the final output with clear sections for Flight Selection, Hotel Booking, and Day-by-Day Itinerary.
    """
    response = llm.invoke([SystemMessage(content="You are a master travel planner."), HumanMessage(content=prompt)])
    return {"final_itinerary": response.content}


# ==========================================
# 3. BUILD THE LANGGRAPH WORKFLOW
# ==========================================

builder = StateGraph(TravelState)

# Add Nodes
builder.add_node("extractor", intent_extractor_agent)
builder.add_node("flight_agent", flight_search_agent)
builder.add_node("hotel_agent", hotel_search_agent)
builder.add_node("sightseeing_agent", sightseeing_agent)
builder.add_node("synthesizer", itinerary_synthesizer_agent)

# Set Graph Edges
builder.add_edge(START, "extractor")

# Fan-Out: Parallel execution of flight, hotel, and sightseeing agents
builder.add_edge("extractor", "flight_agent")
builder.add_edge("extractor", "hotel_agent")
builder.add_edge("extractor", "sightseeing_agent")

# Fan-In: Collect outputs into the synthesizer node
builder.add_edge("flight_agent", "synthesizer")
builder.add_edge("hotel_agent", "synthesizer")
builder.add_edge("sightseeing_agent", "synthesizer")

builder.add_edge("synthesizer", END)

# Compile Graph
graph = builder.compile()

# ==========================================
# 4. EXECUTION
# ==========================================

if __name__ == "__main__":
    initial_state = {
        "user_request": "Plan a 5-day trip to Tokyo with a total budget of $2500."
    }

    output = graph.invoke(initial_state)
    print("\n================ FINAL ITINERARY ================\n")
    print(output["final_itinerary"])