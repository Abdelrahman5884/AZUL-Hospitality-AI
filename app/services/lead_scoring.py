from app.schemas.lead import (
    LeadClassification,
    LeadScore,
    LeadSignals,
)


class LeadScorer:
    def score(self, signals: LeadSignals) -> LeadScore:
        score = 0

        if signals.booking_intent:
            score += 30

        if signals.availability_intent:
            score += 15

        if signals.pricing_intent:
            score += 10

        if signals.room_intent:
            score += 10

        if signals.dates_provided:
            score += 15

        if signals.guest_count_provided:
            score += 10

        if signals.room_type_provided:
            score += 5

        if signals.offer_intent:
            score += 5

        if signals.booking_requested:
            score += 30

        score = min(score, 100)

        if score >= 70:
            classification = LeadClassification.HOT
        elif score >= 40:
            classification = LeadClassification.WARM
        else:
            classification = LeadClassification.COLD

        return LeadScore(
            score=score,
            classification=classification,
            signals=signals,
        )
