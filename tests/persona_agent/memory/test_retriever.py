"""retriever — 하이브리드 검색(RRF)·최근접 조회·저장→회상 왕복 테스트(결정론 stub 임베딩)."""

from persona_agent.memory.indexer import Indexer
from persona_agent.memory.memory_writer import write
from persona_agent.memory.proposal import MemoryProposal
from persona_agent.memory.retriever import Retriever
from persona_agent.memory.wiki_store import WikiDocument, write_document

_CAT_VEC = [1.0, 0.0, 0.0, 0.0]
_K8S_VEC = [0.0, 1.0, 0.0, 0.0]
_MEETING_VEC = [0.0, 0.0, 1.0, 0.0]
_OTHER_VEC = [0.0, 0.0, 0.0, 1.0]


def _keyword_embed_fn(texts: list[str]) -> list[list[float]]:
    """텍스트 키워드에 따라 고정 벡터를 배정하는 결정론 stub — 실 BGE-M3 로드를 회피한다."""
    vectors = []
    for text in texts:
        if "고양이" in text:
            vectors.append(_CAT_VEC)
        elif "쿠버네티스" in text:
            vectors.append(_K8S_VEC)
        elif "회의" in text or "일정" in text:
            vectors.append(_MEETING_VEC)
        else:
            vectors.append(_OTHER_VEC)
    return vectors


def _seed_wiki(wiki_dir) -> None:
    """검색 대상 문서 3건을 위키에 기록한다."""
    docs = [
        ("cat-doc", "고양이는 하루의 대부분을 잠으로 보낸다."),
        ("k8s-doc", "쿠버네티스 파드가 재시작을 반복하면 리소스 한도를 확인한다."),
        ("meeting-doc", "오늘 회의에서 새 프로젝트 일정이 확정되었다."),
    ]
    for doc_id, body in docs:
        write_document(
            wiki_dir,
            WikiDocument(
                id=doc_id,
                namespace="memory",
                created="2026-07-18T00:00:00+00:00",
                updated="2026-07-18T00:00:00+00:00",
                lifecycle="persistent",
                sensitivity="normal",
                source_turn="turn-1",
                body=body,
            ),
        )


def test_search_returns_empty_when_index_missing(tmp_path):
    """인덱스 DB가 아직 없으면 회상 실패가 아니라 빈 리스트를 반환한다(온보딩 초기)."""
    retriever = Retriever(tmp_path / "missing.db", embed_fn=_keyword_embed_fn)

    chunks = retriever.search("아무 질의")

    assert chunks == []


def test_search_ranks_semantically_relevant_chunk_first(tmp_path):
    """의미상 가장 가까운 문서(고양이)가 상위로 RRF 융합된다."""
    wiki_dir = tmp_path / "wiki"
    _seed_wiki(wiki_dir)
    index_db = tmp_path / "index" / "wiki.db"
    Indexer(wiki_dir, index_db, embed_fn=_keyword_embed_fn).rebuild()

    retriever = Retriever(index_db, embed_fn=_keyword_embed_fn)
    chunks = retriever.search("고양이 수면 습관", k=3)

    assert chunks
    assert chunks[0].source_id == "cat-doc"


def test_search_returns_between_one_and_k_chunks(tmp_path):
    """검색 결과는 최대 k건을 넘지 않는다."""
    wiki_dir = tmp_path / "wiki"
    _seed_wiki(wiki_dir)
    index_db = tmp_path / "index" / "wiki.db"
    Indexer(wiki_dir, index_db, embed_fn=_keyword_embed_fn).rebuild()

    retriever = Retriever(index_db, embed_fn=_keyword_embed_fn)
    chunks = retriever.search("쿠버네티스 파드 재시작", k=2)

    assert 1 <= len(chunks) <= 2


def test_nearest_returns_high_similarity_for_matching_vector(tmp_path):
    """벡터가 완전히 일치하는 청크는 코사인 유사도가 1에 근접한다(중복 검사 경로)."""
    wiki_dir = tmp_path / "wiki"
    _seed_wiki(wiki_dir)
    index_db = tmp_path / "index" / "wiki.db"
    Indexer(wiki_dir, index_db, embed_fn=_keyword_embed_fn).rebuild()

    retriever = Retriever(index_db, embed_fn=_keyword_embed_fn)
    match = retriever.nearest("고양이는 잠을 많이 잔다")

    assert match is not None
    assert match.source_id == "cat-doc"
    assert match.score > 0.99


def test_nearest_returns_none_when_index_missing(tmp_path):
    """인덱스가 없으면 nearest도 None을 반환한다."""
    retriever = Retriever(tmp_path / "missing.db", embed_fn=_keyword_embed_fn)

    assert retriever.nearest("아무 텍스트") is None


def test_store_rebuild_search_roundtrip(tmp_path):
    """기억을 write()로 저장 → 인덱스 rebuild() → 새 Retriever 인스턴스로 회상하면
    저장된 기억이 검색 결과로 반환된다 (P2 최종 DoD: 저장→재기동→회상 왕복).
    """
    wiki_dir = tmp_path / "wiki"
    index_db = tmp_path / "index" / "wiki.db"

    proposal = MemoryProposal(
        namespace="memory",
        title="사용자 반려동물",
        body="사용자는 고양이를 키우며 이름은 나비다.",
        source_turn="turn-99",
    )
    result = write(proposal, wiki_dir=str(wiki_dir))
    assert result.ok is True

    Indexer(wiki_dir, index_db, embed_fn=_keyword_embed_fn).rebuild()

    # "재기동"을 흉내내기 위해 완전히 새로운 Retriever 인스턴스로 조회한다.
    fresh_retriever = Retriever(index_db, embed_fn=_keyword_embed_fn)
    chunks = fresh_retriever.search("고양이 이름이 뭐였지")

    assert chunks
    assert any("나비" in chunk.text for chunk in chunks)
