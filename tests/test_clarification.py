from app.schemas.handover import HandoverState
from app.services.clarification import ClarificationService


def test_should_clarify_when_attempts_are_below_limit():
    service = ClarificationService(max_attempts=3)
    state = HandoverState(clarification_attempts=0)

    assert service.should_clarify(state) is True

    state.clarification_attempts = 2

    assert service.should_clarify(state) is True


def test_should_not_clarify_when_attempts_reach_limit():
    service = ClarificationService(max_attempts=3)
    state = HandoverState(clarification_attempts=3)

    assert service.should_clarify(state) is False


def test_record_attempt_increments_attempts():
    service = ClarificationService(max_attempts=3)
    state = HandoverState()

    result = service.record_attempt(state)

    assert result is state
    assert state.clarification_attempts == 1

    service.record_attempt(state)

    assert state.clarification_attempts == 2


def test_has_exceeded_limit():
    service = ClarificationService(max_attempts=3)

    state = HandoverState(clarification_attempts=2)
    assert service.has_exceeded_limit(state) is False

    state.clarification_attempts = 3
    assert service.has_exceeded_limit(state) is True


def test_get_clarification_message_for_first_attempt():
    service = ClarificationService()

    assert (
        service.get_clarification_message(1)
        == "ممكن توضّحلي قصدك أكتر؟"
    )


def test_get_clarification_message_for_second_attempt():
    service = ClarificationService()

    assert (
        service.get_clarification_message(2)
        == (
            "ممكن توضّحلي أكتر بتسأل عن إيه؟ "
            "مثلاً الحجز، الغرف، الأسعار، أو إحدى خدمات الفندق؟"
        )
    )


def test_get_clarification_message_for_final_attempt():
    service = ClarificationService()

    assert (
        service.get_clarification_message(3)
        == "تمام، هخلي حد من فريق الفندق يساعدك في الموضوع ده."
    )