"""indexer — 청킹·인덱싱·재생성 결정성 테스트(stub 임베딩, 실 BGE-M3 로드 없음)."""

from persona_agent.memory.indexer import Indexer, connect
from persona_agent.memory.wiki_store import WikiDocument, write_document


def _stub_embed_fn(texts: list[str]) -> list[list[float]]:
    """청크 텍스트 길이를 성분에 반영하는 결정론 stub — 무거운 실 임베딩 로드를 회피한다."""
    return [[float(len(text)), 0.0, 0.0, 0.0] for text in texts]


def _write_sample_doc(wiki_dir, doc_id: str, body: str) -> None:
    """샘플 위키 문서를 기록하는 헬퍼."""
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


def test_rebuild_indexes_all_wiki_documents(tmp_path):
    """위키 문서 전체가 청킹되어 vec_chunks·fts_chunks·chunk_meta에 반영된다."""
    wiki_dir = tmp_path / "wiki"
    _write_sample_doc(wiki_dir, "doc-1", "짧은 본문 하나.")
    _write_sample_doc(wiki_dir, "doc-2", "또 다른 짧은 본문.")
    index_db = tmp_path / "index" / "wiki.db"

    indexer = Indexer(wiki_dir, index_db, embed_fn=_stub_embed_fn)
    chunk_count = indexer.rebuild()

    assert chunk_count == 2
    db = connect(index_db)
    try:
        meta_rows = db.execute("SELECT COUNT(*) FROM chunk_meta").fetchone()[0]
        vec_rows = db.execute("SELECT COUNT(*) FROM vec_chunks").fetchone()[0]
        fts_rows = db.execute("SELECT COUNT(*) FROM fts_chunks").fetchone()[0]
    finally:
        db.close()
    assert meta_rows == 2
    assert vec_rows == 2
    assert fts_rows == 2


def test_rebuild_chunks_long_body_with_overlap(tmp_path):
    """청크 크기보다 긴 본문은 오버랩 슬라이딩 윈도우로 여러 청크로 나뉜다."""
    wiki_dir = tmp_path / "wiki"
    long_body = "가" * 1200  # chunk_size=100 기준 여러 청크 생성 확인용
    _write_sample_doc(wiki_dir, "doc-long", long_body)
    index_db = tmp_path / "index" / "wiki.db"

    indexer = Indexer(
        wiki_dir, index_db, embed_fn=_stub_embed_fn, chunk_size=100, chunk_overlap=20
    )
    chunk_count = indexer.rebuild()

    assert chunk_count > 1


def test_rebuild_is_deterministic_on_repeated_runs(tmp_path):
    """동일 위키 상태에서 인덱스를 드롭 후 재실행해도 동일한 청크 수를 산출한다."""
    wiki_dir = tmp_path / "wiki"
    _write_sample_doc(wiki_dir, "doc-1", "재생성 결정성 확인용 본문.")
    index_db = tmp_path / "index" / "wiki.db"
    indexer = Indexer(wiki_dir, index_db, embed_fn=_stub_embed_fn)

    first_count = indexer.rebuild()
    second_count = indexer.rebuild()

    assert first_count == second_count == 1


def test_rebuild_with_empty_wiki_returns_zero(tmp_path):
    """위키에 문서가 없으면 인덱싱된 청크 수는 0이다."""
    wiki_dir = tmp_path / "wiki"
    wiki_dir.mkdir(parents=True)
    index_db = tmp_path / "index" / "wiki.db"

    indexer = Indexer(wiki_dir, index_db, embed_fn=_stub_embed_fn)
    chunk_count = indexer.rebuild()

    assert chunk_count == 0
