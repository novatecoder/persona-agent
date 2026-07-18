"""rule-first 라우터.

코딩/위임 키워드·회상 키워드·task 키워드 신호로 우선 분류하고, 신뢰도가 임계값
미만인 애매한 경우에만 경량 LLM 분류로 폴백한다(rule-first 철학).
"""

import logging
from typing import Literal

from persona_agent.config import Settings
from persona_agent.llm import LlmCallError, chat
from persona_agent.persona.directive import parse as parse_persona_directive
from persona_agent.state import Message
from persona_agent.tasks.intent import TASK_SIGNAL_KEYWORDS

logger = logging.getLogger(__name__)

Route = Literal["chat", "retrieve", "delegate", "task", "persona"]
RouteSource = Literal["rule", "llm"]

# 위임(코딩/구현) 신호 키워드 — 명령형 + 코딩 명사
DELEGATE_KEYWORDS = (
    "코드",
    "짜줘",
    "구현",
    "함수",
    "버그",
    "스크립트",
    "파일 만들",
    "리팩터",
)

# 회상/조회 신호 키워드
RETRIEVE_KEYWORDS = (
    "뭐였지",
    "언제",
    "기억",
    "위키",
    "찾아",
    "저번에",
)

# task(할일/일정) 신호 키워드 — tasks.intent의 add/list/complete 키워드 정본 재사용
TASK_KEYWORDS = TASK_SIGNAL_KEYWORDS

_LABELS: tuple[Route, ...] = ("chat", "retrieve", "delegate", "task", "persona")


def _count_matches(user_input: str, keywords: tuple[str, ...]) -> int:
    """입력 문자열에 포함된 키워드 개수를 센다."""
    return sum(1 for kw in keywords if kw in user_input)


def _rule_classify(user_input: str) -> tuple[Route, float]:
    """키워드 매칭만으로 route·confidence를 산출한다 (LLM 미호출).

    한 분기 신호만 매칭되면 확신 높은 rule 판정, 여러 분기가 동시 매칭되면
    애매하므로 낮은 신뢰도(폴백 유도), 신호가 전혀 없으면 chat 디폴트로 높은
    신뢰도를 준다. 여러 분기 동시 매칭 시 대표 route는 delegate > retrieve > task
    > persona 우선순위로 고른다(기존 delegate 우선 관례를 유지, persona는 최하위
    신규 분기). persona 신호는 자체 키워드 목록 대신 `persona.directive.parse`
    감지 여부를 그대로 쓴다 — 라우팅 신호와 단언 파싱 정본이 어긋나는 버그를 방지한다
    (task의 `TASK_SIGNAL_KEYWORDS` 공유 관례와 동일한 이유).
    """
    hit_counts = {
        "delegate": _count_matches(user_input, DELEGATE_KEYWORDS),
        "retrieve": _count_matches(user_input, RETRIEVE_KEYWORDS),
        "task": _count_matches(user_input, TASK_KEYWORDS),
        "persona": 1 if parse_persona_directive(user_input) is not None else 0,
    }
    active = {route: hits for route, hits in hit_counts.items() if hits > 0}

    if len(active) == 1:
        (route, hits), = active.items()
        return route, min(1.0, 0.5 + 0.25 * hits)  # type: ignore[return-value]
    if len(active) > 1:
        # 여러 분기 신호 동시 매칭 — 애매하므로 낮은 신뢰도로 LLM 폴백 유도
        for candidate in ("delegate", "retrieve", "task", "persona"):
            if candidate in active:
                return candidate, 0.3  # type: ignore[return-value]
    return "chat", 1.0


async def _llm_classify_fallback(user_input: str, settings: Settings) -> Route:
    """경량 LLM 분류 폴백 — 레이블 1개만 반환하는 최소 프롬프트."""
    prompt = (
        "다음 사용자 발화를 chat, retrieve, delegate, task, persona 중 하나의 레이블로만 "
        "분류해서 레이블 단어 하나만 답하세요. 다른 텍스트는 출력하지 마세요.\n"
        f"발화: {user_input}"
    )
    messages = [Message(role="user", content=prompt)]
    try:
        raw = await chat(messages, settings)
    except LlmCallError:
        logger.warning("라우팅 LLM 폴백 실패 — chat으로 디폴트")
        return "chat"

    normalized = raw.strip().lower()
    for label in _LABELS:
        if label in normalized:
            return label
    return "chat"


async def classify(user_input: str, settings: Settings) -> tuple[Route, float, RouteSource]:
    """사용자 입력을 rule-first로 분류하고, 신뢰도 미달 시 LLM 폴백으로 재판정한다.

    반환: (route, confidence, route_source). rule 신뢰도가
    `settings.route_confidence_threshold` 미만이면 LLM 분류 1회로 route를 재판정하고
    route_source를 "llm"으로 기록한다.
    """
    route, confidence = _rule_classify(user_input)
    if confidence < settings.route_confidence_threshold:
        route = await _llm_classify_fallback(user_input, settings)
        return route, confidence, "llm"
    return route, confidence, "rule"
