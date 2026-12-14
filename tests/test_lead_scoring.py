from app.schemas.lead import LeadClassification, LeadSignals
from app.services.lead_scoring import LeadScorer


def test_cold_lead():
    scorer = LeadScorer()

    result = scorer.score(
        LeadSignals()
    )

    assert result.score == 0
    assert result.classification == LeadClassification.COLD


def test_warm_lead():
    scorer = LeadScorer()

    result = scorer.score(
        LeadSignals(
            pricing_intent=True,
            availability_intent=True,
            dates_provided=True,
        )
    )

    assert result.score == 40
    assert result.classification == LeadClassification.WARM


def test_hot_lead():
    scorer = LeadScorer()

    result = scorer.score(
        LeadSignals(
            booking_intent=True,
            booking_requested=True,
            dates_provided=True,
        )
    )

    assert result.score == 75
    assert result.classification == LeadClassification.HOT

def test_lead_signals_accumulate():
        from app.schemas.lead import LeadSignals

        first = LeadSignals(
            booking_intent=True,
        )

        second = LeadSignals(
            dates_provided=True,
        )

        third = LeadSignals(
            guest_count_provided=True,
        )

        accumulated = first.merge(second)
        accumulated = accumulated.merge(third)

        assert accumulated.booking_intent is True
        assert accumulated.dates_provided is True
        assert accumulated.guest_count_provided is True

def test_lead_score_is_capped_at_100():
    scorer = LeadScorer()

    result = scorer.score(
        LeadSignals(
            booking_intent=True,
            availability_intent=True,
            pricing_intent=True,
            room_intent=True,
            dates_provided=True,
            guest_count_provided=True,
            room_type_provided=True,
            offer_intent=True,
            booking_requested=True,
        )
    )

    assert result.score == 100
    assert result.classification == LeadClassification.HOT

def test_lead_score_preserves_signals():
    scorer = LeadScorer()

    signals = LeadSignals(
        booking_intent=True,
        dates_provided=True,
        guest_count_provided=True,
    )

    result = scorer.score(signals)

    assert result.signals.booking_intent is True
    assert result.signals.dates_provided is True
    assert result.signals.guest_count_provided is True