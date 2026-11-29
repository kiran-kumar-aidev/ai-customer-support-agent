
from typing import TypedDict, List, Optional, Any


class SupportAgentState(TypedDict):

    # Customer request
    question: str

    # Conversation memory
    chat_history: List[Any]

    # Intent classification
    intent: Optional[str]

    # RAG context
    context: Optional[str]

    # Tool execution result
    tool_result: Optional[str]

    # Generated response
    answer: Optional[str]

    # Retrieved document sources
    sources: List[dict]

    # Resolution and escalation
    resolved: Optional[bool]
    escalation_required: Optional[bool]
    escalation_reason: Optional[str]

    # Final Pydantic response
    structured_response: Optional[dict]
