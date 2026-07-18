"""rule-first 이벤트 분류기 — 키워드 매칭, 미매칭 시 중립 폴백. LLM 호출 없음."""

from persona_agent.affect.deltas import EventType

_PRIORITY_ORDER: tuple[EventType, ...] = (
    EventType.PRAISE,
    EventType.GRATITUDE,
    EventType.CRITICISM,
    EventType.FRUSTRATION,
)

_KEYWORDS: dict[EventType, tuple[str, ...]] = {
    EventType.PRAISE: ("잘했어", "잘하네", "훌륭", "최고", "대단", "멋지"),
    EventType.GRATITUDE: ("고마워", "감사", "고맙"),
    EventType.CRITICISM: ("별로", "실망", "틀렸", "아니야", "못했"),
    EventType.FRUSTRATION: ("짜증", "화나", "화났", "답답", "싫어", "그만해"),
}


def classify(user_input: str) -> EventType:
    """사용자 입력을 키워드 매칭으로 이벤트 유형에 분류한다.

    `_PRIORITY_ORDER` 순서로 순회해 첫 매칭 유형을 채택하고, 매칭이 하나도 없으면
    `EventType.NEUTRAL`로 폴백한다. 애매한 입력에 추가 LLM 호출을 하지 않는다
    (결정론 사이드카 — 감정용 LLM 호출 0).
    """
    for event_type in _PRIORITY_ORDER:
        if any(keyword in user_input for keyword in _KEYWORDS[event_type]):
            return event_type
    return EventType.NEUTRAL
