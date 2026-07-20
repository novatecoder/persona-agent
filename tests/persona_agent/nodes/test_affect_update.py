"""affect_update 노드 테스트 — appraisal(LLM)→엔진 갱신 흐름(mock 티어)."""

import pytest

from persona_agent.config import Settings
from persona_agent.nodes.affect_update import affect_update_node
from persona_agent.state import TurnState


@pytest.mark.asyncio
async def test_affect_update_node_mock_mode_applies_zero_delta():
    """mock 모드는 appraisal LLM을 호출하지 않고 zero-delta를 적용한다(결정론)."""
    settings = Settings(app_mode="mock")
    state = TurnState(user_input="정말 잘했어 고마워")

    result = await affect_update_node(state, settings, clock=lambda: 100.0)

    assert result["affect"].emotion.vad.valence == 0.0
    assert result["affect"].last_update_ts == 100.0


@pytest.mark.asyncio
async def test_affect_update_node_first_call_uses_zero_dt():
    """last_update_ts가 없는 최초 호출은 dt=0으로 처리해 감쇠 없이 delta만 반영한다."""
    settings = Settings(app_mode="mock")
    state = TurnState(user_input="정말 잘했어")

    result = await affect_update_node(state, settings, clock=lambda: 100.0)

    # mock 기본 델타는 0 — 최초호출(dt=0)이라 baseline 감쇠도 없어 valence는 초기값 유지.
    assert result["affect"].emotion.vad.valence == 0.0


@pytest.mark.asyncio
async def test_affect_update_node_computes_dt_from_last_update_ts():
    """last_update_ts가 있으면 clock() - last_update_ts로 dt를 계산해 감쇠에 반영한다."""
    settings = Settings(app_mode="mock")
    state = TurnState(user_input="오늘 날씨 어때")
    state.affect.last_update_ts = 0.0

    result = await affect_update_node(state, settings, clock=lambda: 3600.0)

    # dt=3600초(1시간) 경과 — emotion half-life 90초라 baseline(0.15) 근접.
    assert abs(result["affect"].emotion.vad.valence - 0.15) < 1e-3


@pytest.mark.asyncio
async def test_affect_update_node_uses_injected_appraise(monkeypatch):
    """appraise 호출 결과(delta)가 그대로 엔진에 반영되는지 fake appraise로 검증한다."""
    import persona_agent.nodes.affect_update as affect_update_module
    from persona_agent.affect.appraisal import AppraisalResult

    async def _fake_appraise(user_input, affect, settings):
        return AppraisalResult(valence_delta=0.3, arousal_delta=0.1, dominance_delta=0.0)

    monkeypatch.setattr(affect_update_module, "appraise", _fake_appraise)

    settings = Settings(app_mode="mock")
    state = TurnState(user_input="아무 말")

    result = await affect_update_node(state, settings, clock=lambda: 0.0)

    assert result["affect"].emotion.vad.valence == pytest.approx(0.3)
    assert result["affect"].emotion.dominant == "positive"
