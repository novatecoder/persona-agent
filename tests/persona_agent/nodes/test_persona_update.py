"""nodes.persona_update — 정체성 단언 → 기억 저장 → 확인 응답 테스트 (mock, tmp 위키)."""

import pytest

from persona_agent.config import Settings
from persona_agent.nodes.persona_update import persona_update_node
from persona_agent.persona.store import load
from persona_agent.state import TurnState


def _settings(tmp_path) -> Settings:
    return Settings(app_mode="mock", wiki_dir=str(tmp_path))


@pytest.mark.asyncio
async def test_persona_update_node_persists_display_name(tmp_path):
    """display_name 단언 입력이 persona.md에 반영되고 응답이 확인 문구를 담는지 검증한다."""
    settings = _settings(tmp_path)
    state = TurnState(user_input="너는 나비야")

    result = await persona_update_node(state, settings)

    assert result["persona"].display_name == "나비"
    assert "나비" in result["response"]
    assert load(str(tmp_path)).display_name == "나비"


@pytest.mark.asyncio
async def test_persona_update_node_no_directive_asks_for_clarification(tmp_path):
    """단언이 감지되지 않으면 persona를 바꾸지 않고 되묻는 응답을 반환하는지 검증한다."""
    settings = _settings(tmp_path)
    state = TurnState(user_input="오늘 날씨 어때?")

    result = await persona_update_node(state, settings)

    assert result["persona"] == state.persona
    assert result["response"]
    assert result["persona"].display_name == ""


@pytest.mark.asyncio
async def test_persona_update_node_ocean_directive_confirms_without_numeric_leak(tmp_path):
    """OCEAN 조정 확인 응답이 수치를 노출하지 않는지 검증한다."""
    settings = _settings(tmp_path)
    state = TurnState(user_input="좀 더 활발하게 해줘")

    result = await persona_update_node(state, settings)

    assert result["persona"].ocean.extraversion == 0.7
    assert "0.7" not in result["response"]
    assert "extraversion" not in result["response"]
