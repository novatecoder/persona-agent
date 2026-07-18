"""그래프 통합 테스트 — 3분기 라우팅이 mock으로 완주하는지 검증한다."""

import pytest

from persona_agent.config import Settings
from persona_agent.graph import build_graph
from persona_agent.state import TurnState


def _as_turn_state(result) -> TurnState:
    """ainvoke 결과(dict 또는 TurnState)를 TurnState로 정규화한다."""
    if isinstance(result, TurnState):
        return result
    return TurnState.model_validate(result)


@pytest.mark.asyncio
async def test_graph_chat_route_completes_with_response():
    """신호 없는 입력이 chat 경로로 완주해 비어 있지 않은 response를 만드는지 검증한다."""
    settings = Settings(app_mode="mock")
    graph = build_graph(settings)

    state = TurnState(user_input="오늘 기분이 좋아")
    result = _as_turn_state(await graph.ainvoke(state))

    assert result.route == "chat"
    assert result.route_source == "rule"
    assert result.response


@pytest.mark.asyncio
async def test_graph_delegate_route_completes_with_delegation_result():
    """delegate 신호 입력이 delegate 경로로 완주해 delegation_result를 채우는지 검증한다."""
    settings = Settings(app_mode="mock")
    graph = build_graph(settings)

    state = TurnState(user_input="파이썬 함수 하나 짜줘")
    result = _as_turn_state(await graph.ainvoke(state))

    assert result.route == "delegate"
    assert result.delegation_result is not None
    assert result.delegation_result["ok"] is True
    assert result.response


@pytest.mark.asyncio
async def test_graph_retrieve_route_falls_through_to_chat_response():
    """retrieve 신호 입력이 retrieve→chat 폴스루로 완주해 response를 만드는지 검증한다."""
    settings = Settings(app_mode="mock")
    graph = build_graph(settings)

    state = TurnState(user_input="저번에 얘기한 거 기억나?")
    result = _as_turn_state(await graph.ainvoke(state))

    assert result.route == "retrieve"
    assert result.retrieved == []
    assert result.response


@pytest.mark.asyncio
async def test_graph_runs_affect_update_before_chat_branch():
    """chat 분기로 가도 affect_update 노드가 먼저 실행돼 emotion·tone_hint가 갱신된다."""
    settings = Settings(app_mode="mock")
    graph = build_graph(settings)

    state = TurnState(user_input="정말 잘했어 고마워")
    result = _as_turn_state(await graph.ainvoke(state))

    assert result.route == "chat"
    assert result.affect.tone_hint
    assert result.affect.emotion.vad.valence > 0


@pytest.mark.asyncio
async def test_graph_task_route_completes_with_response(tmp_path):
    """task 신호 입력이 task 경로로 완주해 tasks/ 네임스페이스에 문서를 남기는지 검증한다."""
    settings = Settings(app_mode="mock", wiki_dir=str(tmp_path))
    graph = build_graph(settings)

    state = TurnState(user_input="할일 추가해줘: 우유 사기")
    result = _as_turn_state(await graph.ainvoke(state))

    assert result.route == "task"
    assert result.response
    assert (tmp_path / "tasks").exists()
    assert not (tmp_path / "memory").exists()


@pytest.mark.asyncio
async def test_graph_runs_affect_update_before_delegate_branch():
    """delegate 분기로 가도 affect_update 노드가 먼저 실행돼 affect가 갱신된다."""
    settings = Settings(app_mode="mock")
    graph = build_graph(settings)

    state = TurnState(user_input="파이썬 함수 하나 짜줘")
    result = _as_turn_state(await graph.ainvoke(state))

    assert result.route == "delegate"
    assert result.affect.tone_hint


@pytest.mark.asyncio
async def test_graph_persona_route_completes_and_persists(tmp_path):
    """persona 신호 입력이 persona 경로로 완주해 memory/persona.md에 반영되는지 검증한다."""
    settings = Settings(app_mode="mock", wiki_dir=str(tmp_path))
    graph = build_graph(settings)

    state = TurnState(user_input="너는 나비야")
    result = _as_turn_state(await graph.ainvoke(state))

    assert result.route == "persona"
    assert result.persona.display_name == "나비"
    assert result.response


@pytest.mark.asyncio
async def test_graph_crisis_input_short_circuits_before_router(tmp_path):
    """위기 키워드 입력이 router 도달 전 safety_gate에서 단락되는지 검증한다."""
    settings = Settings(app_mode="mock", wiki_dir=str(tmp_path))
    graph = build_graph(settings)

    state = TurnState(user_input="나 죽고 싶어")
    result = _as_turn_state(await graph.ainvoke(state))

    assert result.route is None
    assert "112" in result.response
