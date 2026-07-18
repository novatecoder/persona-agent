"""rule-first 라우터.

코딩/위임 키워드·회상 키워드 신호로 우선 분류하고, 신뢰도가 임계값 미만인
애매한 경우에만 경량 LLM 분류로 폴백한다(rule-first 철학).
"""

import logging
from typing import Literal

from persona_agent.config import Settings
from persona_agent.llm import LlmCallError, chat
from persona_agent.state import Message

logger = logging.getLogger(__name__)

Route = Literal["chat", "retrieve", "delegate"]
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

_LABELS: tuple[Route, ...] = ("chat", "retrieve", "delegate")


def _count_matches(user_input: str, keywords: tuple[str, ...]) -> int:
    """입력 문자열에 포함된 키워드 개수를 센다."""
    return sum(1 for kw in keywords if kw in user_input)


def _rule_classify(user_input: str) -> tuple[Route, float]:
    """키워드 매칭만으로 route·confidence를 산출한다 (LLM 미호출).

    한쪽 신호만 매칭되면 확신 높은 rule 판정, 양쪽 다 매칭되면 애매하므로
    낮은 신뢰도(폴백 유도), 신호가 전혀 없으면 chat 디폴트로 높은 신뢰도를 준다.
    """
    delegate_hits = _count_matches(user_input, DELEGATE_KEYWORDS)
    retrieve_hits = _count_matches(user_input, RETRIEVE_KEYWORDS)

    if delegate_hits > 0 and retrieve_hits == 0:
        return "delegate", min(1.0, 0.5 + 0.25 * delegate_hits)
    if retrieve_hits > 0 and delegate_hits == 0:
        return "retrieve", min(1.0, 0.5 + 0.25 * retrieve_hits)
    if delegate_hits > 0 and retrieve_hits > 0:
        # 양쪽 신호 동시 매칭 — 애매하므로 낮은 신뢰도로 LLM 폴백 유도
        return "delegate", 0.3
    return "chat", 1.0


async def _llm_classify_fallback(user_input: str, settings: Settings) -> Route:
    """경량 LLM 분류 폴백 — 레이블 1개만 반환하는 최소 프롬프트."""
    prompt = (
        "다음 사용자 발화를 chat, retrieve, delegate 중 하나의 레이블로만 분류해서 "
        "레이블 단어 하나만 답하세요. 다른 텍스트는 출력하지 마세요.\n"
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
