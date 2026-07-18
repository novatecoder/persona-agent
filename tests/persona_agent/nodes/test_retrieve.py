"""retrieve 노드 스텁 테스트."""

import pytest

from persona_agent.nodes.retrieve import retrieve_node
from persona_agent.state import TurnState


@pytest.mark.asyncio
async def test_retrieve_node_sets_empty_retrieved():
    """retrieve 노드가 빈 retrieved 리스트를 설정하는지 검증한다(P1 스텁)."""
    state = TurnState(user_input="저번에 뭐였지?")

    result = await retrieve_node(state)

    assert result == {"retrieved": []}
