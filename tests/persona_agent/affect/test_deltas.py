"""이벤트 델타표 완전성 테스트."""

from persona_agent.affect.deltas import EVENT_DELTAS, EventType
from persona_agent.state import VADState


def test_every_event_type_has_a_delta_entry():
    """EventType 열거값 전부가 EVENT_DELTAS에 매핑돼 있는지 확인한다."""
    for event_type in EventType:
        assert event_type in EVENT_DELTAS
        assert isinstance(EVENT_DELTAS[event_type], VADState)


def test_neutral_delta_is_zero_vector():
    """NEUTRAL 이벤트는 VAD 변화가 없어야 한다."""
    delta = EVENT_DELTAS[EventType.NEUTRAL]
    assert delta.valence == 0.0
    assert delta.arousal == 0.0
    assert delta.dominance == 0.0


def test_negative_events_have_negative_valence_delta():
    """비판·좌절 이벤트는 valence 델타가 음수여야 한다."""
    assert EVENT_DELTAS[EventType.CRITICISM].valence < 0
    assert EVENT_DELTAS[EventType.FRUSTRATION].valence < 0


def test_positive_events_have_positive_valence_delta():
    """칭찬·감사 이벤트는 valence 델타가 양수여야 한다."""
    assert EVENT_DELTAS[EventType.PRAISE].valence > 0
    assert EVENT_DELTAS[EventType.GRATITUDE].valence > 0
