
import re

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

from src.agent_state import SupportAgentState
from src.intent_classifier import detect_intent
from src.tools import get_order_status, calculator
from src.rag_chain import generate_rag_response
from src.response_formatter import format_support_response


# --------------------------------------------------
# 1. Intent Detection Node
# --------------------------------------------------

def intent_detection_node(state: SupportAgentState):

    question = state["question"]

    # Retrieve previous conversation history
    chat_history = state.get("chat_history", [])

    # Detect intent using conversation history
    intent = detect_intent(
        question,
        chat_history
    )

    print(f"Detected Intent: {intent}")

    # Reset previous turn-specific values
    return {
        "intent": intent,
        "context": None,
        "tool_result": None,
        "answer": None,
        "sources": [],
        "resolved": False,
        "escalation_required": False,
        "escalation_reason": None,
        "structured_response": None
    }


# --------------------------------------------------
# 2. Conditional Routing
# --------------------------------------------------

def route_by_intent(state: SupportAgentState):

    intent = state["intent"]

    if intent == "knowledge_search":
        return "knowledge_search"

    elif intent == "order_status":
        return "order_status"

    elif intent == "calculation":
        return "calculation"

    elif intent == "human_support":
        return "human_support"

    return "human_support"


# --------------------------------------------------
# 3. RAG Knowledge Search Node
# --------------------------------------------------

def knowledge_search_node(state: SupportAgentState):

    question = state["question"]

    chat_history = state.get("chat_history", [])

    print("Executing Context-Aware RAG Search...")

    response = generate_rag_response(
        question=question,
        chat_history=chat_history
    )

    print("RAG Response Generated Successfully!")

    sources = response["sources"]

    return {
        "answer": response["answer"],
        "sources": sources,
        "resolved": bool(sources),
        "escalation_required": False
    }


# --------------------------------------------------
# 4. Check RAG Resolution
# --------------------------------------------------

def route_after_knowledge_search(state: SupportAgentState):

    # If no relevant documents were retrieved,
    # escalate the request to human support.

    if not state.get("sources"):
        print("No relevant knowledge found. Escalating...")
        return "human_support"

    return "response_formatter"


# --------------------------------------------------
# 5. Order Status Node
# --------------------------------------------------

def order_status_node(state: SupportAgentState):

    question = state["question"]

    # Extract order ID
    match = re.search(
        r"ORD\d+",
        question,
        re.IGNORECASE
    )

    if not match:

        return {
            "tool_result": "Please provide a valid order ID.",
            "resolved": False,
            "escalation_required": False
        }

    order_id = match.group().upper()

    # Execute order status tool
    result = get_order_status.invoke({
        "order_id": order_id
    })

    print("Order Status Tool Executed Successfully!")

    return {
        "tool_result": result,
        "resolved": True,
        "escalation_required": False
    }


# --------------------------------------------------
# 6. Calculator Node
# --------------------------------------------------

def calculation_node(state: SupportAgentState):

    question = state["question"]

    # Extract integer and decimal numbers
    numbers = re.findall(
        r"\d+(?:\.\d+)?",
        question
    )

    if len(numbers) < 2:

        return {
            "tool_result": (
                "Please provide the required numbers "
                "for calculation."
            ),
            "resolved": False,
            "escalation_required": False
        }

    # Current implementation supports multiplication
    expression = f"{numbers[0]} * {numbers[1]}"

    result = calculator.invoke({
        "expression": expression
    })

    print("Calculator Tool Executed Successfully!")

    return {
        "tool_result": result,
        "resolved": not str(result).startswith("Error:"),
        "escalation_required": False
    }


# --------------------------------------------------
# 7. Human Escalation Node
# --------------------------------------------------

def human_support_node(state: SupportAgentState):

    print("Human Support Escalation Triggered!")

    return {
        "resolved": False,
        "escalation_required": True,
        "escalation_reason": (
            "The customer's issue could not be resolved "
            "using the available knowledge or tools, "
            "or requires human support."
        ),
        "answer": (
            "I'm sorry I couldn't resolve your issue. "
            "I'm escalating your request to our human "
            "support team for further assistance."
        )
    }


# --------------------------------------------------
# 8. Response Formatter Node
# --------------------------------------------------

def response_formatter_node(state: SupportAgentState):

    print("Formatting structured customer response...")

    structured_response = format_support_response(state)

    # Copy existing conversation history
    chat_history = list(
        state.get("chat_history") or []
    )

    # Add customer message
    chat_history.append({
        "role": "user",
        "content": state["question"]
    })

    # Add assistant response
    chat_history.append({
        "role": "assistant",
        "content": structured_response["answer"]
    })

    print("Conversation History Updated!")
    print("Structured Response Generated Successfully!")

    return {
        "structured_response": structured_response,
        "chat_history": chat_history
    }


# --------------------------------------------------
# 9. Build LangGraph Workflow
# --------------------------------------------------

def build_support_graph():

    workflow = StateGraph(SupportAgentState)

    # Register nodes
    workflow.add_node(
        "intent_detection",
        intent_detection_node
    )

    workflow.add_node(
        "knowledge_search",
        knowledge_search_node
    )

    workflow.add_node(
        "order_status",
        order_status_node
    )

    workflow.add_node(
        "calculation",
        calculation_node
    )

    workflow.add_node(
        "human_support",
        human_support_node
    )

    workflow.add_node(
        "response_formatter",
        response_formatter_node
    )

    # Entry point
    workflow.add_edge(
        START,
        "intent_detection"
    )

    # Conditional routing based on intent
    workflow.add_conditional_edges(
        "intent_detection",
        route_by_intent,
        {
            "knowledge_search": "knowledge_search",
            "order_status": "order_status",
            "calculation": "calculation",
            "human_support": "human_support"
        }
    )

    # Check whether RAG retrieved relevant documents
    workflow.add_conditional_edges(
        "knowledge_search",
        route_after_knowledge_search,
        {
            "human_support": "human_support",
            "response_formatter": "response_formatter"
        }
    )

    # Connect remaining paths to response formatter
    workflow.add_edge(
        "order_status",
        "response_formatter"
    )

    workflow.add_edge(
        "calculation",
        "response_formatter"
    )

    workflow.add_edge(
        "human_support",
        "response_formatter"
    )

    # Final node
    workflow.add_edge(
        "response_formatter",
        END
    )

    # Conversation memory
    memory = InMemorySaver()

    return workflow.compile(
        checkpointer=memory
    )


# --------------------------------------------------
# 10. Main Execution
# --------------------------------------------------

if __name__ == "__main__":

    app = build_support_graph()

    print("ShopEasy Support Graph Created Successfully!")

    print(app.get_graph().draw_ascii())

    # Unique conversation ID
    config = {
        "configurable": {
            "thread_id": "customer_001"
        }
    }

    # Initial customer request
    initial_state = {
        "question": "What is the warranty period for Dell laptops?",
        "chat_history": [],
        "intent": None,
        "context": None,
        "tool_result": None,
        "answer": None,
        "sources": [],
        "resolved": False,
        "escalation_required": False,
        "escalation_reason": None,
        "structured_response": None
    }

    result = app.invoke(
        initial_state,
        config=config
    )

    print("\nFINAL CUSTOMER SUPPORT RESPONSE")

    print(
        result["structured_response"]
    )
