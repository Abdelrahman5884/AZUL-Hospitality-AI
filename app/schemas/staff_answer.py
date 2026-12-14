from pydantic import BaseModel


class StaffAnswer(BaseModel):
    conversation_id: int
    hotel_id: str
    question: str
    answer: str
