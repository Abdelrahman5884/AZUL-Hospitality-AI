from enum import Enum

from pydantic import BaseModel, Field


class LeadClassification(str, Enum):
    COLD = "cold"
    WARM = "warm"
    HOT = "hot"


class LeadSignals(BaseModel):
    booking_intent: bool = False
    availability_intent: bool = False
    pricing_intent: bool = False
    room_intent: bool = False

    dates_provided: bool = False
    guest_count_provided: bool = False
    room_type_provided: bool = False

    offer_intent: bool = False
    booking_requested: bool = False

    def merge(self, other: "LeadSignals") -> "LeadSignals":
        return LeadSignals(
            booking_intent=self.booking_intent or other.booking_intent,
            availability_intent=self.availability_intent or other.availability_intent,
            pricing_intent=self.pricing_intent or other.pricing_intent,
            room_intent=self.room_intent or other.room_intent,
            dates_provided=self.dates_provided or other.dates_provided,
            guest_count_provided=(
                self.guest_count_provided
                or other.guest_count_provided
            ),
            room_type_provided=(
                self.room_type_provided
                or other.room_type_provided
            ),
            offer_intent=self.offer_intent or other.offer_intent,
            booking_requested=(
                self.booking_requested
                or other.booking_requested
            ),
        )


class LeadScore(BaseModel):
    score: int = Field(ge=0, le=100)
    classification: LeadClassification
    signals: LeadSignals
