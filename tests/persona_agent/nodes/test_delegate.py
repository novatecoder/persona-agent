"""delegate 노드 상태 전이 + 페르소나 톤 보고 가공 테스트 (mock)."""

import pytest

from persona_agent.config import Settings
from persona_agent.nodes.delegate import delegate_node
from persona_agent.state import AffectState, TurnState


@pytest.mark.asyncio
async def test_delegate_node_fills_delegation_result_and_response():
    """delegate 노드가 mock pi 위임 결과로 delegation_result를 채우고, response는
    raw 텍스트 그대로가 아니라 페르소나 톤 리드인이 붙은 가공 텍스트인지 검증한다."""
    settings = Settings(app_mode="mock")
    state = TurnState(user_input="파이썬 함수 하나 짜줘")

    result = await delegate_node(state, settings)

    assert result["delegation_result"]["ok"] is True
    assert "파이썬 함수 하나 짜줘" in result["delegation_result"]["text"]
    assert result["delegation_result"]["text"] in result["response"]
    assert result["response"] != result["delegation_result"]["text"]
    assert len(result["messages"]) == 2
    assert result["messages"][1].role == "assistant"


@pytest.mark.asyncio
async def test_delegate_node_report_reflects_persona_and_affect_tone():
    """persona.tone_directive·affect.tone_hint가 리드인 톤에 반영되는지 검증한다."""
    settings = Settings(app_mode="mock")
    state = TurnState(user_input="코드 짜줘")
    state.affect = AffectState(tone_hint="밝고 활기차게 답한다.")

    result = await delegate_node(state, settings)

    assert state.persona.tone_directive in result["response"]
    assert "밝고 활기차게 답한다." in result["response"]
