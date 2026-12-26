"""
chat_schema.py - Request and response schemas for the Chat REST API.

FastAPI uses Pydantic models to validate incoming JSON data and
automatically generate clear Swagger docs at /docs.
"""

from typing import List, Optional
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="The customer's support question.",
    )
    conversation_id: Optional[str] = Field(
        default="default_session",
        min_length=1,
        max_length=128,
        description="Session ID used to keep track of follow-up questions.",
    )


class SourceReference(BaseModel):
    document: str
    section: str
    page: int
    category: str = "general"
    policy_clause: str = ""
    effective_date: str = "October 1, 2026"
    relevance_score: float = 0.0


class ChatResponse(BaseModel):
    answer: str
    sources: List[SourceReference]
    grounded: bool
    conversation_id: str
    standalone_query: Optional[str] = None


class ResetRequest(BaseModel):
    conversation_id: str = Field(
        default="default_session",
        min_length=1,
        max_length=128,
    )
