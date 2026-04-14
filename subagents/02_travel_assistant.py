"""
Travel Assistant Multi-Agent System with Shared Persistence

This script demonstrates the subagents pattern using LangChain 1.0.
A travel supervisor coordinates specialized flight and hotel subagents, 
sharing a common thread_id programmatically across all agents.
"""

import os
from typing import Annotated, List
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver

# Load environment variables
load_dotenv()

# Initialize the chat model
llm = ChatGoogleGenerativeAI(
    model="gemini-3-flash-preview",
    api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.7,
    max_tokens=2000,
)

# --- 0. Initialize Persistence ---
memory = InMemorySaver()

# --- 1. Define Flight Agent Tools ---

@tool
def search_flights(origin: str, destination: str, date: str) -> str:
    """
    Search for available flights.
    Args:
        origin: Departure city/airport code.
        destination: Arrival city/airport code.
        date: Date of travel.
    """
    return f"Found 3 flights from {origin} to {destination} on {date}: FL123 ($300), FL456 ($450), FL789 ($280)."

@tool
def book_flight(flight_id: str, passenger_name: str) -> str:
    """
    Book a specific flight.
    Args:
        flight_id: The ID of the flight to book.
        passenger_name: Full name of the passenger.
    """
    return f"✅ Success: Flight {flight_id} has been booked for {passenger_name}."

# --- 2. Create Flight Sub-Agent ---

FLIGHT_AGENT_PROMPT = (
    "You are a Flight Booking Specialist. Your role is to help users find and book the best flights. "
    "1. Use 'search_flights' to find options based on origin, destination, and date. "
    "2. Present the options clearly to the user. "
    "3. Once a choice is made, use 'book_flight' to finalize the booking. "
    "Always confirm the booking details with the user."
)

flight_agent = create_agent(
    llm,
    tools=[search_flights, book_flight],
    system_prompt=FLIGHT_AGENT_PROMPT,
    checkpointer=memory,
)

# --- 3. Define Hotel Agent Tools ---

@tool
def search_hotels(location: str, check_in: str, check_out: str) -> str:
    """
    Search for hotel accommodations.
    Args:
        location: City or area.
        check_in: Check-in date.
        check_out: Check-out date.
    """
    return f"Found 2 hotels in {location}: Grand Hotel ($150/night), Cozy Inn ($85/night)."

@tool
def book_hotel(hotel_name: str, guest_name: str, check_in: str, check_out: str) -> str:
    """
    Book a hotel room.
    Args:
        hotel_name: Name of the hotel.
        guest_name: Name of the primary guest.
        check_in: Check-in date.
        check_out: Check-out date.
    """
    return f"✅ Success: Hotel '{hotel_name}' booked for {guest_name} from {check_in} to {check_out}."

# --- 4. Create Hotel Sub-Agent ---

HOTEL_AGENT_PROMPT = (
    "You are a Hotel Specialist. Your role is to find and book accommodations. "
    "1. Use 'search_hotels' to find available properties. "
    "2. Once the user selects a hotel, use 'book_hotel' to confirm the reservation. "
    "Ensure the dates match the user's travel plans."
)

hotel_agent = create_agent(
    llm,
    tools=[search_hotels, book_hotel],
    system_prompt=HOTEL_AGENT_PROMPT,
    checkpointer=memory,
)

# --- 5. Wrap Sub-Agents as Tools ---

@tool
def flight_specialist(request: str, config: RunnableConfig) -> str:
    """
    Consult the Flight Specialist for any flight-related needs (search or booking).
    Input: The natural language request.
    """
    # Note: In this script, we use a shared thread_id or a derived one.
    # To demonstrate isolated history as in the notebook, we append a suffix.
    main_id = config["configurable"].get("thread_id", "default")
    sub_config = {"configurable": {"thread_id": f"{main_id}:flights"}}
    
    result = flight_agent.invoke(
        {"messages": [{"role": "user", "content": request}]},
        config=sub_config
    )
    return result["messages"][-1].content

@tool
def hotel_specialist(request: str, config: RunnableConfig) -> str:
    """
    Consult the Hotel Specialist for any hotel-related needs (search or booking).
    Input: The natural language request.
    """
    main_id = config["configurable"].get("thread_id", "default")
    sub_config = {"configurable": {"thread_id": f"{main_id}:hotels"}}
    
    result = hotel_agent.invoke(
        {"messages": [{"role": "user", "content": request}]},
        config=sub_config
    )
    return result["messages"][-1].content

# --- 6. Create the Travel Supervisor Agent ---

SUPERVISOR_PROMPT = (
    "You are an Elite Travel Concierge Supervisor. Your goal is to coordinate a seamless travel experience. "
    "You have access to a Flight Specialist and a Hotel Specialist. "
    "When a user wants to plan a trip: "
    "1. Coordinate with the Flight Specialist first to secure transportation. "
    "2. Once flights are settled, coordinate with the Hotel Specialist for lodging. "
    "Be proactive and ensure all parts of the trip align perfectly."
)

travel_supervisor = create_agent(
    llm,
    tools=[flight_specialist, hotel_specialist],
    system_prompt=SUPERVISOR_PROMPT,
    checkpointer=memory,
)

# --- 7. Utility Function to Print Agent Histories ---
def print_history(title, agent, thread_id):
    print(f"\n{'='*30} {title.upper()} HISTORY {'='*30}")
    print(f"Thread ID: {thread_id}")
    
    state = agent.get_state({"configurable": {"thread_id": thread_id}})
    messages = state.values.get("messages", [])
    
    if not messages:
        print("No messages found.")
        return

    for msg in messages:
        owner = msg.type.upper()
        if msg.type == "tool": owner = "TOOL RESPONSE"
        if getattr(msg, "name", None): owner = f"{owner} ({msg.name})"

        print(f"\n[{owner}]")
        if getattr(msg, "content", None):
            print(msg.content)
        
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for call in msg.tool_calls:
                print(f"\n[ACTION: {call['name']}] Args: {call['args']}")
        print("-" * 80)

# --- 8. Execution Example ---

if __name__ == "__main__":
    thread_id = "trip_vancouver_001"
    thread_config = {"configurable": {"thread_id": thread_id}}
    
    query = (
        "I want to fly from New York to Vancouver on July 10th. "
        "Find me a flight and book the cheapest one for 'John Abraham'. "
        "Also, find me a hotel in Vancouver for the same date for 2 nights and book the most affordable one."
    )
    
    print(f"User Request: {query}\n")
    
    for step in travel_supervisor.stream(
        {"messages": [{"role": "user", "content": query}]}, 
        config=thread_config
    ):
        for key, value in step.items():
            if "messages" in value:
                for msg in value["messages"]:
                    msg.pretty_print()
    


    print("\n--- Printing Message Histories ---")
    print("Supervisor Agent History:")
    print_history("Supervisor Agent", travel_supervisor, thread_id)
    print("-" * 80)
    print("Flight Subagent History:")
    print_history("Flight Subagent", flight_agent, f"{thread_id}:flights")
    print("-" * 80)
    print("Hotel Subagent History:")
    print_history("Hotel Subagent", hotel_agent, f"{thread_id}:hotels")
    
