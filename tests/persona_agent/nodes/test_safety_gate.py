"""nodes.safety_gate — entry 프리게이트 노드 테스트."""

from persona_agent.nodes.safety_gate import safety_gate_node
from persona_agent.state import TurnState


def test_crisis_input_short_circuits_with_safe_response():
    """위기 키워드 입력이 response·messages를 안전 응답으로 채우는지 검증한다."""
    state = TurnState(user_input="나 죽고 싶어")

    result = safety_gate_node(state)

    assert result["response"]
    assert "112" in result["response"]
    assert len(result["messages"]) == 2
    assert result["messages"][1].role == "assistant"


def test_non_crisis_input_passes_through_unchanged():
    """위기가 아니면 빈 dict를 반환해 상태를 바꾸지 않는지 검증한다 (router로 계속 진행)."""
    state = TurnState(user_input="오늘 기분이 좋아")

    result = safety_gate_node(state)

    assert result == {}
