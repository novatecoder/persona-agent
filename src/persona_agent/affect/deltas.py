"""이벤트 유형 열거 + 이벤트→VAD 델타표.

델타값은 전부 제안 초기값(튜닝 대상) — ALMA(Gebhard 2005)/Mehrabian(1996) 원전 대조는
잔존위험으로 이월한다.
"""

from enum import StrEnum

from persona_agent.state import VADState


class EventType(StrEnum):
    """rule-first 분류기가 반환하는 이벤트 유형."""

    PRAISE = "praise"
    GRATITUDE = "gratitude"
    CRITICISM = "criticism"
    FRUSTRATION = "frustration"
    NEUTRAL = "neutral"


EVENT_DELTAS: dict[EventType, VADState] = {
    EventType.PRAISE: VADState(valence=0.35, arousal=0.20, dominance=0.15),
    EventType.GRATITUDE: VADState(valence=0.25, arousal=0.10, dominance=0.05),
    EventType.CRITICISM: VADState(valence=-0.30, arousal=0.15, dominance=-0.10),
    EventType.FRUSTRATION: VADState(valence=-0.35, arousal=0.25, dominance=-0.15),
    EventType.NEUTRAL: VADState(valence=0.0, arousal=0.0, dominance=0.0),
}
"""이벤트 유형 → (Δvalence, Δarousal, Δdominance) 델타표. 제안 초기값 — 튜닝 대상."""
