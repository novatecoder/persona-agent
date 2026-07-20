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
async def test_graph_chat_route_completes_with_response(tmp_path):
    """신호 없는 입력이 chat 경로로 완주해 비어 있지 않은 response를 만드는지 검증한다.

    chat route도 이제 retrieve 노드를 거치므로, 빈 위키(tmp_path)로 격리해
    인덱스가 없는 상태를 보장한다 — 실 레포 인덱스를 공유하면 nearest()가 실제 인덱스에
    연결해 실 BGE-M3 임베더 로드를 트리거한다.
    """
    settings = Settings(app_mode="mock", wiki_dir=str(tmp_path))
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
async def test_graph_retrieve_route_falls_through_to_chat_response(tmp_path):
    """retrieve 신호 입력이 retrieve→chat 폴스루로 완주해 response를 만드는지 검증한다.

    빈 위키(tmp_path)로 격리해 인덱스가 없는 상태를 보장한다 — 실 레포 인덱스를
    공유하면 다른 테스트가 남긴 문서를 회상해 격리가 깨진다.
    """
    settings = Settings(app_mode="mock", wiki_dir=str(tmp_path))
    graph = build_graph(settings)

    state = TurnState(user_input="저번에 얘기한 거 기억나?")
    result = _as_turn_state(await graph.ainvoke(state))

    assert result.route == "retrieve"
    assert result.retrieved == []
    assert result.response


@pytest.mark.asyncio
async def test_graph_runs_affect_update_before_chat_branch(tmp_path):
    """chat 분기로 가도 affect_update 노드가 먼저 실행돼 affect가 갱신된다(mock: zero-delta).

    chat route가 retrieve 노드를 거치므로 빈 위키(tmp_path)로 격리한다(위 테스트와 동일 이유).
    """
    settings = Settings(app_mode="mock", wiki_dir=str(tmp_path))
    graph = build_graph(settings)

    state = TurnState(user_input="정말 잘했어 고마워")
    result = _as_turn_state(await graph.ainvoke(state))

    assert result.route == "chat"
    assert result.affect.last_update_ts is not None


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
    assert result.affect.last_update_ts is not None


@pytest.mark.asyncio
async def test_graph_persona_route_completes_and_persists(tmp_path, monkeypatch):
    """persona 신호 입력이 persona 경로로 완주해 memory/persona.md에 반영되는지 검증한다.

    persona write는 증분 인덱싱을 트리거하므로, 실 BGE-M3 로드를 피하려 결정론 stub
    임베더를 주입한다(인덱스도 tmp_path 하위로 격리됨 — Settings가 wiki_dir에서 파생).
    """
    from persona_agent.memory import indexer as indexer_module

    monkeypatch.setattr(
        indexer_module, "default_embedder", lambda: (lambda texts: [[0.1] * 8 for _ in texts])
    )
    settings = Settings(app_mode="mock", wiki_dir=str(tmp_path))
    graph = build_graph(settings)

    state = TurnState(user_input="너는 나비야")
    result = _as_turn_state(await graph.ainvoke(state))

    assert result.route == "persona"
    assert result.persona.display_name == "나비"
    assert result.response


@pytest.mark.asyncio
async def test_graph_indexes_knowledge_dir_and_recalls_on_chat_route(tmp_path, monkeypatch):
    """knowledge_dir 설정 시 그 문서가 인덱싱되고, 유사 입력의 chat route에서 회상된다.

    회상 게이트(코사인 유사도)를 결정론적으로 통과시키려 stub 임베더를 주입하고,
    회상 컨텍스트가 낮은 임계에서도 확실히 뜨도록 `retrieve_threshold`를 낮춰둔다.
    """
    from persona_agent.memory import indexer as indexer_module
    from persona_agent.memory import retriever as retriever_module

    def _stub_embedder():
        return lambda texts: [[0.1] * 8 for _ in texts]

    monkeypatch.setattr(indexer_module, "default_embedder", _stub_embedder)
    monkeypatch.setattr(retriever_module, "default_embedder", _stub_embedder)

    knowledge_dir = tmp_path / "knowledge"
    knowledge_dir.mkdir()
    (knowledge_dir / "note.md").write_text("사용자는 매주 화요일 등산을 간다.", encoding="utf-8")

    settings = Settings(
        app_mode="mock",
        wiki_dir=str(tmp_path / "wiki"),
        knowledge_dir=str(knowledge_dir),
        retrieve_threshold=0.0,
    )
    graph = build_graph(settings)

    state = TurnState(user_input="이번 주에도 등산 가?")
    result = _as_turn_state(await graph.ainvoke(state))

    assert result.route == "chat"
    assert result.retrieved
    assert any("등산" in chunk for chunk in result.retrieved)
