"""appraisal(LLM) 테스트 — mood-congruent 해석·mock 결정론·실패 폴백.

fake `llm` 콜러를 주입해 실제 네트워크 없이 "같은 입력, 다른 현재 감정 → 다른
delta" 결정론을 검증한다(mood-congruent 회귀 케이스).
"""

import pytest

from persona_agent.affect.appraisal import AppraisalResult, appraise
from persona_agent.config import Settings
from persona_agent.state import AffectState, EmotionState, VADState

_HIGH_VALENCE_AFFECT = AffectState(emotion=EmotionState(vad=VADState(valence=0.6, arousal=0.1)))
_LOW_VALENCE_AFFECT = AffectState(emotion=EmotionState(vad=VADState(valence=-0.6, arousal=0.1)))


async def _mood_congruent_fake_llm(messages, settings) -> str:
    """현재 상태 서술 문구로 mood를 구분해 다른 delta를 반환하는 결정론 fake."""
    prompt = messages[0].content
    if "valence≈0.60" in prompt:
        result = AppraisalResult(valence_delta=-0.05, reason="기분 좋을 때라 장난으로 수용")
    else:
        result = AppraisalResult(valence_delta=-0.4, reason="이미 언짢은데 추가 타격")
    return result.model_dump_json()


@pytest.mark.asyncio
async def test_same_input_yields_different_delta_by_current_mood():
    """`너 바보야`를 고 valence·저 valence 상태에서 각각 평가하면 delta가 다르다."""
    settings = Settings(app_mode="real")

    high_result = await appraise(
        "너 바보야", _HIGH_VALENCE_AFFECT, settings, llm=_mood_congruent_fake_llm
    )
    low_result = await appraise(
        "너 바보야", _LOW_VALENCE_AFFECT, settings, llm=_mood_congruent_fake_llm
    )

    assert high_result.valence_delta != low_result.valence_delta
    assert low_result.valence_delta < high_result.valence_delta
    # 요구 7 구체 예시: 저 valence는 뚜렷한 음성 변화, 고 valence는 크지 않은 변화.
    assert low_result.valence_delta < -0.2
    assert high_result.valence_delta > -0.2


@pytest.mark.asyncio
async def test_appraise_is_deterministic_for_same_inputs():
    """동일 입력·동일 fake llm이면 재실행해도 완전히 동일한 결과가 나온다."""
    settings = Settings(app_mode="real")

    result_1 = await appraise(
        "너 바보야", _LOW_VALENCE_AFFECT, settings, llm=_mood_congruent_fake_llm
    )
    result_2 = await appraise(
        "너 바보야", _LOW_VALENCE_AFFECT, settings, llm=_mood_congruent_fake_llm
    )

    assert result_1 == result_2


@pytest.mark.asyncio
async def test_mock_mode_default_llm_returns_zero_delta_without_network_call():
    """mock 모드는 기본 llm으로 실제 호출 없이 zero-delta를 반환한다(테스트 게이트)."""
    settings = Settings(app_mode="mock")

    result = await appraise("아무 말이나", AffectState(), settings)

    assert result == AppraisalResult()


@pytest.mark.asyncio
async def test_llm_call_error_falls_back_to_zero_delta():
    """appraisal LLM 호출이 실패(타임아웃 등)하면 zero-delta로 폴백하고 예외를 전파하지 않는다."""
    from persona_agent.llm import LlmCallError

    async def _failing_llm(messages, settings):
        raise LlmCallError("timeout")

    settings = Settings(app_mode="real")

    result = await appraise("아무 말이나", AffectState(), settings, llm=_failing_llm)

    assert result == AppraisalResult()


@pytest.mark.asyncio
async def test_malformed_json_response_falls_back_to_zero_delta():
    """JSON 파싱 실패 응답이면 zero-delta로 폴백한다(대화는 중단하지 않는다)."""

    async def _garbage_llm(messages, settings):
        return "이건 JSON이 아니에요"

    settings = Settings(app_mode="real")

    result = await appraise("아무 말이나", AffectState(), settings, llm=_garbage_llm)

    assert result == AppraisalResult()


@pytest.mark.asyncio
async def test_code_fenced_json_response_parses_correctly():
    """코드펜스로 감싼 JSON 응답도 정상 파싱된다."""

    async def _fenced_llm(messages, settings):
        return '```json\n{"valence_delta": 0.2, "arousal_delta": 0.1, ' \
            '"dominance_delta": 0.0, "reason": "칭찬을 받아들임"}\n```'

    settings = Settings(app_mode="real")

    result = await appraise("잘했어", AffectState(), settings, llm=_fenced_llm)

    assert result.valence_delta == pytest.approx(0.2)
    assert result.arousal_delta == pytest.approx(0.1)
