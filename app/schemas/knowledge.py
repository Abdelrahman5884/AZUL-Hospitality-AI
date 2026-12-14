from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class KnowledgeStatus(str, Enum):
    pending = "pending"
    approved = "approved"
    rejected = "rejected"


class KnowledgePriority(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"


class KnowledgeEntry(BaseModel):
    knowledge_id: int
    hotel_slug: str
    category: str
    subcategory: str | None = None
    question: str
    answer: str
    language: str = Field(
        description="Language code or label, such as en, ar, arz, franco_ar"
    )
    status: KnowledgeStatus = KnowledgeStatus.pending
    source_type: str | None = None
    source_name: str | None = None
    priority: KnowledgePriority = KnowledgePriority.medium
    created_at: datetime | None = None
    updated_at: datetime | None = None
    conversation_id: int | None = None


class KnowledgeCreateRequest(BaseModel):
    hotel_slug: str
    question: str
    answer: str
    category: str = "General"
    language: str = "en"


class KnowledgeUpdateRequest(BaseModel):
    question: str
    answer: str
    category: str = "General"
    language: str = "en"


class KnowledgeChunk(BaseModel):
    id: str
    knowledge_id: int
    hotel_slug: str
    text: str
    metadata: dict
