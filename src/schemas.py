
from typing import Optional
from pydantic import BaseModel, Field


class SupportResponse(BaseModel):

    answer: str = Field(
        description="Final response shown to the customer"
    )

    intent: str = Field(
        description="Detected customer query intent"
    )

    tool_used: Optional[str] = Field(
        default=None,
        description="Tool used to handle the customer query"
    )

    resolved: bool = Field(
        description="Whether the customer's issue is resolved"
    )

    escalation_required: bool = Field(
        description="Whether human support is required"
    )

    escalation_reason: Optional[str] = Field(
        default=None,
        description="Reason for human escalation, if applicable"
    )

    sources: list[dict] = Field(
        default_factory=list,
        description="Knowledge-base sources used to generate the answer"
    )
