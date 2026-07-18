"""delegate 노드 상태 전이 테스트 (mock)."""

import pytest

from persona_agent.config import Settings
from persona_agent.nodes.delegate import delegate_node
from persona_agent.state import TurnState


@pytest.mark.asyncio
async def test_delegate_node_fills_delegation_result_and_response():
    """delegate 노드가 mock pi 위임 결과로 delegation_result·response를 채우는지 검증한다."""
    settings = Settings(app_mode="mock")
    state = TurnState(user_input="파이썬 함수 하나 짜줘")

    result = await delegate_node(state, settings)

    assert result["delegation_result"]["ok"] is True
    assert "파이썬 함수 하나 짜줘" in result["delegation_result"]["text"]
    assert result["response"] == result["delegation_result"]["text"]
    assert len(result["messages"]) == 2
    assert result["messages"][1].role == "assistant"
