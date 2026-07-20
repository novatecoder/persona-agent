"""retrieve 노드 실전화 테스트 — retriever 연동."""

import pytest

from persona_agent.config import Settings
from persona_agent.memory.indexer import Indexer
from persona_agent.memory.wiki_store import WikiDocument, write_document
from persona_agent.nodes.retrieve import retrieve_node
from persona_agent.state import TurnState


def _stub_embed_fn(dim: int = 4):
    """질의·문서에 결정론적 임베딩을 부여하는 소형 stub — 실 BGE-M3 로드 없이 회상 경로만 검증."""

    def _embed(texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            if "일정" in text:
                vectors.append([1.0, 0.0, 0.0, 0.0])
            else:
                vectors.append([0.0, 1.0, 0.0, 0.0])
        return vectors

    return _embed


@pytest.mark.asyncio
async def test_retrieve_node_returns_empty_when_no_index(tmp_path):
    """인덱스가 아직 없는 온보딩 초기 상태에서는 빈 retrieved를 반환한다."""
    settings = Settings(
        app_mode="mock",
        wiki_dir=str(tmp_path / "wiki"),
        index_db=str(tmp_path / "wiki" / ".index" / "wiki.db"),
    )
    state = TurnState(user_input="저번에 뭐였지?")

    result = await retrieve_node(state, settings)

    assert result == {"retrieved": []}


@pytest.mark.asyncio
async def test_retrieve_node_fills_retrieved_from_indexed_wiki(tmp_path, monkeypatch):
    """위키에 문서를 기록하고 인덱싱한 뒤 회상하면 해당 청크 텍스트가 채워진다."""
    wiki_dir = tmp_path / "wiki"
    index_db = tmp_path / "wiki" / ".index" / "wiki.db"
    doc = WikiDocument(
        id="meeting-note",
        namespace="memory",
        created="2026-07-18T00:00:00+00:00",
        updated="2026-07-18T00:00:00+00:00",
        lifecycle="persistent",
        sensitivity="normal",
        source_turn="turn-1",
        body="오늘 회의에서 새 프로젝트 일정이 확정되었다.",
    )
    write_document(wiki_dir, doc)

    indexer = Indexer(wiki_dir, index_db, embed_fn=_stub_embed_fn())
    indexer.rebuild()

    # retrieve_node 내부에서 Retriever(settings.index_db)로 새로 생성되므로,
    # 동일 stub 임베딩 로직을 patch로 주입해 실 BGE-M3 로드를 회피한다.
    import persona_agent.memory.retriever as retriever_module

    monkeypatch.setattr(retriever_module, "default_embedder", _stub_embed_fn)

    settings = Settings(app_mode="mock", wiki_dir=str(wiki_dir), index_db=str(index_db))
    state = TurnState(user_input="오늘 회의 일정이 뭐였지?")

    result = await retrieve_node(state, settings)

    assert result["retrieved"]
    assert any("일정" in chunk for chunk in result["retrieved"])


@pytest.mark.asyncio
async def test_retrieve_node_gates_out_below_similarity_threshold(tmp_path, monkeypatch):
    """최상위 코사인 유사도가 임계 미만이면 인덱스가 있어도 빈 retrieved를 반환한다."""
    wiki_dir = tmp_path / "wiki"
    index_db = tmp_path / "wiki" / ".index" / "wiki.db"
    doc = WikiDocument(
        id="meeting-note",
        namespace="memory",
        created="2026-07-18T00:00:00+00:00",
        updated="2026-07-18T00:00:00+00:00",
        lifecycle="persistent",
        sensitivity="normal",
        source_turn="turn-1",
        body="오늘 회의에서 새 프로젝트 일정이 확정되었다.",
    )
    write_document(wiki_dir, doc)

    indexer = Indexer(wiki_dir, index_db, embed_fn=_stub_embed_fn())
    indexer.rebuild()

    import persona_agent.memory.retriever as retriever_module

    monkeypatch.setattr(retriever_module, "default_embedder", _stub_embed_fn)

    # 질의에 "일정"이 없으므로 stub이 문서(일정 벡터)와 직교하는 벡터를 부여한다
    # (코사인 유사도 0) — 디폴트 임계(0.35)보다 낮아 게이트가 막아야 한다.
    settings = Settings(app_mode="mock", wiki_dir=str(wiki_dir), index_db=str(index_db))
    state = TurnState(user_input="오늘 저녁 뭐 먹지?")

    result = await retrieve_node(state, settings)

    assert result == {"retrieved": []}


@pytest.mark.asyncio
async def test_retrieve_node_respects_custom_high_threshold(tmp_path, monkeypatch):
    """유사도가 1.0(동일 벡터)이어도 임계를 그보다 높게 두면 게이트가 막는다.

    임계값이 실제로 설정 가능함(하드코딩이 아님)을 검증한다.
    """
    wiki_dir = tmp_path / "wiki"
    index_db = tmp_path / "wiki" / ".index" / "wiki.db"
    doc = WikiDocument(
        id="meeting-note",
        namespace="memory",
        created="2026-07-18T00:00:00+00:00",
        updated="2026-07-18T00:00:00+00:00",
        lifecycle="persistent",
        sensitivity="normal",
        source_turn="turn-1",
        body="오늘 회의에서 새 프로젝트 일정이 확정되었다.",
    )
    write_document(wiki_dir, doc)

    indexer = Indexer(wiki_dir, index_db, embed_fn=_stub_embed_fn())
    indexer.rebuild()

    import persona_agent.memory.retriever as retriever_module

    monkeypatch.setattr(retriever_module, "default_embedder", _stub_embed_fn)

    settings = Settings(
        app_mode="mock",
        wiki_dir=str(wiki_dir),
        index_db=str(index_db),
        retrieve_threshold=1.5,
    )
    state = TurnState(user_input="오늘 회의 일정이 뭐였지?")

    result = await retrieve_node(state, settings)

    assert result == {"retrieved": []}


@pytest.mark.asyncio
async def test_retrieve_node_defaults_settings_when_not_provided():
    """settings 미전달 시 load_settings()로 폴백해도 예외 없이 동작한다(그래프 호환)."""
    state = TurnState(user_input="저번에 뭐였지?")

    result = await retrieve_node(state)

    assert result == {"retrieved": []}
