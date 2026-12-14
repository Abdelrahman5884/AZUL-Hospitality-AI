from typing import Literal

from pydantic import BaseModel, Field
from openai import OpenAI

from app.config import get_settings
from app.schemas.lead import LeadSignals
from app.schemas.room_inquiry import RoomInquiry

class LLMDecision(BaseModel):
    decision: str = Field(
        description=(
            "Decision or intent. Must be one of: answer, booking, booking_help, "
            "hotel_question, room_inquiry, greeting, out_of_scope, handover, or unclear."
        )
    )

    knowledge_id: int | None = Field(
        default=None,
        description="The ID of the selected knowledge entry, if applicable.",
    )

    response: str | None = Field(
        default=None,
        description="The final response to send to the guest when applicable.",
    )

    lead_signals: LeadSignals = Field(
        default_factory=LeadSignals,
        description="Lead signals detected from the user's message.",
    )


class ExtractedBookingField(BaseModel):
    name: str
    value: str


class BookingExtraction(BaseModel):
    fields: list[ExtractedBookingField]


class OpenAIClient:
    def __init__(self):
        settings = get_settings()

        if not settings.openai_api_key:
            raise ValueError(
                "OPENAI_API_KEY is not configured."
            )

        self.client = OpenAI(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url or None,
        )

        self.model = settings.llm_model
        self.reasoning_effort = (settings.openai_reasoning_effort or "").strip() or None
        self._reasoning_supported = self.reasoning_effort is not None

    def _parse(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        text_format,
        max_output_tokens: int = 300,
    ):
        kwargs = {
            "model": self.model,
            "instructions": system_prompt,
            "input": user_prompt,
            "text_format": text_format,
            "max_output_tokens": max_output_tokens,
        }
        if self._reasoning_supported and self.reasoning_effort:
            kwargs["reasoning"] = {"effort": self.reasoning_effort}

        try:
            return self.client.responses.parse(**kwargs)
        except Exception as exc:
            if "reasoning" in kwargs and "reasoning" in str(exc).lower():
                self._reasoning_supported = False
                kwargs.pop("reasoning", None)
                return self.client.responses.parse(**kwargs)
            raise

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        kwargs = {
            "model": self.model,
            "instructions": system_prompt,
            "input": user_prompt,
            "max_output_tokens": 300,
        }
        if self._reasoning_supported and self.reasoning_effort:
            kwargs["reasoning"] = {"effort": self.reasoning_effort}

        try:
            response = self.client.responses.create(**kwargs)
        except Exception as exc:
            if "reasoning" in kwargs and "reasoning" in str(exc).lower():
                self._reasoning_supported = False
                kwargs.pop("reasoning", None)
                response = self.client.responses.create(**kwargs)
            else:
                raise

        return response.output_text

    def decide(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMDecision:
        response = self._parse(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            text_format=LLMDecision,
            max_output_tokens=240,
        )

        if response.output_parsed is None:
            raise ValueError(
                "OpenAI returned no structured decision."
            )

        return response.output_parsed

    def extract_booking_data(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> BookingExtraction:
        response = self._parse(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            text_format=BookingExtraction,
            max_output_tokens=220,
        )

        if response.output_parsed is None:
            raise ValueError(
                "OpenAI returned no structured booking data."
            )

        return response.output_parsed


    def extract_room_inquiry(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> RoomInquiry:
        response = self._parse(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            text_format=RoomInquiry,
            max_output_tokens=220,
        )

        if response.output_parsed is None:
            raise ValueError(
                "OpenAI returned no structured room inquiry."
            )

        return response.output_parsed

    def generate_availability_response(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        return self.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
