
import json

from src.schemas import SupportResponse


def format_support_response(state: dict):

    intent = state.get("intent")
    tool_result = state.get("tool_result")
    answer = state.get("answer")
    sources = state.get("sources") or []

    tool_used = None

    resolved = (
        state.get("resolved")
        if state.get("resolved") is not None
        else True
    )

    escalation_required = (
        state.get("escalation_required") or False
    )

    escalation_reason = state.get("escalation_reason")

    # ----------------------------------------
    # Order Status
    # ----------------------------------------

    if intent == "order_status":

        tool_used = "get_order_status"

        try:
            order = json.loads(tool_result)

            if not isinstance(order, dict) or "order_id" not in order:
                raise ValueError("Order not found")

            product_name = order.get(
                "product_name",
                "product"
            )

            order_status = order.get(
                "order_status",
                order.get("status", "Unknown")
            )

            answer = (
                f"Your {product_name} order "
                f"({order['order_id']}) is currently "
                f"{order_status}."
            )

            if order.get("estimated_delivery"):
                answer += (
                    f" Estimated delivery: "
                    f"{order['estimated_delivery']}."
                )

            resolved = True

        except (json.JSONDecodeError, TypeError, ValueError):

            answer = (
                tool_result
                or "Unable to retrieve your order details."
            )

            resolved = False

    # ----------------------------------------
    # Calculation
    # ----------------------------------------

    elif intent == "calculation":

        tool_used = "calculator"

        if (
            tool_result is not None
            and str(tool_result).strip()
            and not str(tool_result).startswith("Error:")
        ):

            answer = (
                f"The calculated total is ₹{tool_result}."
            )

            resolved = True

        else:

            answer = (
                tool_result
                or "Unable to complete the calculation."
            )

            resolved = False

    # ----------------------------------------
    # Knowledge Search / RAG
    # ----------------------------------------

    elif intent == "knowledge_search":

        tool_used = "rag_retriever"

        # Preserve resolution and escalation values
        # provided by the LangGraph workflow.

        if not answer:
            answer = (
                "I'm unable to find an answer to your question."
            )

            resolved = False

    # ----------------------------------------
    # Human Escalation
    # ----------------------------------------

    elif intent == "human_support":

        tool_used = "human_escalation"

        resolved = False
        escalation_required = True

        if not escalation_reason:

            escalation_reason = (
                "Customer issue requires assistance "
                "from a human support representative."
            )

        if not answer:

            answer = (
                "I'm sorry you're experiencing this issue. "
                "I'm escalating your request to our human "
                "support team for further assistance."
            )

    # ----------------------------------------
    # Pydantic Structured Response
    # ----------------------------------------

    response = SupportResponse(
        answer=answer or "I'm unable to process your request.",
        intent=intent or "unknown",
        tool_used=tool_used,
        resolved=resolved,
        escalation_required=escalation_required,
        escalation_reason=escalation_reason,
        sources=sources
    )

    return response.model_dump()
