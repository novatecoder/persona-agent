"""mood-congruent appraisal — 사용자 입력을 현재 감정 상태에 비추어 해석한다.

키워드로 입력을 고정 이벤트 버킷에 분류하지 않는다. 대신 현재 emotion VAD를 자연어
서술로 LLM에 제시하고("지금 너는 valence≈-0.4로 다소 언짢다"), "그 상태의 네가 이
발화를 어떻게 받아들이는지" 감정 반응 변화(VAD delta)를 산출하게 한다. 같은 입력도
현재 감정에 따라 다른 delta가 나온다(mood-congruent) — 감정의 *의미*는 여기서
정해지고, 상태 적분·시간 감쇠·클리핑은 `affect.engine`(결정론)이 담당한다.
"""

import json
import logging
import re
from collections.abc import Awaitable, Callable

from pydantic import BaseModel, Field, ValidationError

from persona_agent.config import Settings
from persona_agent.llm import LlmCallError
from persona_agent.llm import chat as llm_chat
from persona_agent.state import AffectState, Message

logger = logging.getLogger(__name__)

LlmCaller = Callable[[list[Message], Settings], Awaitable[str]]

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


class AppraisalResult(BaseModel):
    """appraisal LLM이 산출하는 이번 턴의 감정 반응 변화(VAD delta)."""

    valence_delta: float = Field(
        default=0.0, ge=-1.0, le=1.0, description="이번 입력에 대한 감정 반응 valence 변화 [-1,1]"
    )
    arousal_delta: float = Field(
        default=0.0, ge=-1.0, le=1.0, description="이번 입력에 대한 감정 반응 arousal 변화 [-1,1]"
    )
    dominance_delta: float = Field(
        default=0.0, ge=-1.0, le=1.0, description="이번 입력에 대한 감정 반응 dominance 변화 [-1,1]"
    )
    reason: str = Field(
        default="", description="짧은 한국어 근거 (로그·디버그용, 응답 프롬프트엔 주입하지 않음)"
    )


_ZERO_DELTA = AppraisalResult()
"""LLM 미호출·실패 시 폴백하는 결정론 zero-delta 스텁."""


def _describe_current_state(affect: AffectState) -> str:
    """현재 emotion VAD를 appraisal 프롬프트용 자연어 문장으로 서술한다.

    (응답 생성측에 노출되는 `affect.describe`와는 별개 — 여기는 appraisal LLM이
    스스로의 상태를 읽고 반응을 판단하기 위한 내부 프롬프트 재료다.)
    """
    vad = affect.emotion.vad
    return f"지금 너는 valence≈{vad.valence:.2f}, arousal≈{vad.arousal:.2f}인 상태다."


def _build_prompt(user_input: str, affect: AffectState) -> str:
    """appraisal LLM에 보낼 프롬프트를 구성한다.

    현재 상태 서술 + 사용자 발화 + JSON 출력 형식 지시로 이루어진다. 폭주 방지를
    위해 변화 폭을 작게 잡도록 권고한다(엔진의 클리핑이 최종 안전망).
    """
    state_desc = _describe_current_state(affect)
    return (
        f"{state_desc}\n\n"
        "그 상태의 네가 다음 사용자 발화를 받아들였을 때, 감정이 얼마나·어떻게 "
        "변하는지 판단해라. 같은 말이라도 지금 기분이 좋으면 가볍게(장난으로), 지금 "
        "기분이 나쁘면 더 예민하게 받아들여라(mood-congruent). 변화 폭은 작게 "
        "잡아라(각 축 절댓값 0.3 이내를 권장) — 극단적인 반응은 피한다.\n\n"
        f"사용자 발화: {user_input}\n\n"
        "다음 JSON 형식으로만 답하라 (다른 텍스트·설명 금지):\n"
        '{"valence_delta": <float>, "arousal_delta": <float>, '
        '"dominance_delta": <float>, "reason": "<한 문장 한국어 근거>"}'
    )


def _parse_response(raw: str) -> AppraisalResult | None:
    """LLM 응답 문자열에서 JSON을 추출해 `AppraisalResult`로 파싱한다.

    코드펜스(```json ... ```)나 잡텍스트가 섞여 있어도 JSON 객체 부분만 추출을
    시도한다. 파싱·검증(범위 초과 포함) 실패 시 None을 반환해 호출측이 zero-delta로
    폴백하게 한다.
    """
    text = raw.strip()
    fence_match = _CODE_FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()
    else:
        brace_start = text.find("{")
        brace_end = text.rfind("}")
        if brace_start != -1 and brace_end != -1 and brace_end > brace_start:
            text = text[brace_start : brace_end + 1]

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None

    try:
        return AppraisalResult(**data)
    except (ValidationError, TypeError):
        return None


async def _default_llm_call(messages: list[Message], settings: Settings) -> str:
    """appraisal 전용 기본 LLM 호출.

    mock 모드면 실제 호출 없이 결정론 zero-delta의 JSON 문자열을 반환하고, real
    모드면 `persona_agent.llm.chat`으로 실제 vLLM을 호출한다.
    """
    if settings.is_mock:
        return _ZERO_DELTA.model_dump_json()
    return await llm_chat(messages, settings)


async def appraise(
    user_input: str,
    affect: AffectState,
    settings: Settings,
    llm: LlmCaller = _default_llm_call,
) -> AppraisalResult:
    """사용자 입력과 현재 감정 상태를 함께 LLM에 제시해 감정 반응 변화를 산출한다.

    `llm`을 주입 가능하게 해 테스트에서 결정론 fake로 대체할 수 있다(디폴트는
    `_default_llm_call` — mock/real 분기 포함). LLM 호출 실패(타임아웃)나 응답
    파싱·검증 실패 시 zero-delta로 폴백하고 경고 로그를 남긴다 — 대화는 중단하지
    않는다(예외를 위로 전파하지 않음).
    """
    prompt = _build_prompt(user_input, affect)
    messages = [Message(role="user", content=prompt)]

    try:
        raw = await llm(messages, settings)
    except LlmCallError as exc:
        logger.warning("appraisal LLM 호출 실패 — zero-delta로 폴백: %s", exc)
        return _ZERO_DELTA

    result = _parse_response(raw)
    if result is None:
        logger.warning("appraisal 응답 파싱 실패 — zero-delta로 폴백: %r", raw)
        return _ZERO_DELTA
    return result
