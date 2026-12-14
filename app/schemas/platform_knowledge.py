from datetime import datetime

from pydantic import BaseModel


class PlatformHotel(BaseModel):
    id: int
    name: str
    slug: str


class PlatformKnowledge(BaseModel):
    id: int
    hotel_id: int
    category: str
    title: str
    content: str
    metadata: dict | None = None
    status: str
    priority: int
    qdrant_knowledge_id: int | None = None
    synced_to_ai: bool = False
    created_at: datetime
    updated_at: datetime
    hotel: PlatformHotel