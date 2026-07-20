"""indexer — 청킹·인덱싱·재생성 결정성 테스트(stub 임베딩, 실 BGE-M3 로드 없음)."""

import sys

import persona_agent.memory.indexer as indexer_module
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


def test_index_document_inserts_chunks_without_rebuild(tmp_path):
    """`index_document`는 rebuild 없이도 단일 문서 청크를 인덱스 테이블에 반영한다."""
    wiki_dir = tmp_path / "wiki"
    index_db = tmp_path / "index" / "wiki.db"
    indexer = Indexer(wiki_dir, index_db, embed_fn=_stub_embed_fn)

    doc = WikiDocument(
        id="doc-1",
        namespace="memory",
        created="2026-07-18T00:00:00+00:00",
        updated="2026-07-18T00:00:00+00:00",
        lifecycle="persistent",
        sensitivity="normal",
        source_turn="turn-1",
        body="증분 인덱싱 확인용 본문.",
    )
    chunk_count = indexer.index_document(doc)

    assert chunk_count == 1
    db = connect(index_db)
    try:
        meta_rows = db.execute(
            "SELECT source_id, text FROM chunk_meta WHERE source_id = 'doc-1'"
        ).fetchall()
        vec_rows = db.execute("SELECT COUNT(*) FROM vec_chunks").fetchone()[0]
        fts_rows = db.execute("SELECT COUNT(*) FROM fts_chunks").fetchone()[0]
    finally:
        db.close()
    assert len(meta_rows) == 1
    assert meta_rows[0][1] == "증분 인덱싱 확인용 본문."
    assert vec_rows == 1
    assert fts_rows == 1


def test_index_document_upsert_replaces_previous_chunks_without_duplication(tmp_path):
    """동일 문서를 갱신된 본문으로 재인덱싱하면 이전 청크가 남지 않고 새 청크로 교체된다."""
    wiki_dir = tmp_path / "wiki"
    index_db = tmp_path / "index" / "wiki.db"
    indexer = Indexer(wiki_dir, index_db, embed_fn=_stub_embed_fn)

    original = WikiDocument(
        id="doc-1",
        namespace="memory",
        created="2026-07-18T00:00:00+00:00",
        updated="2026-07-18T00:00:00+00:00",
        lifecycle="persistent",
        sensitivity="normal",
        source_turn="turn-1",
        body="원본 본문.",
    )
    indexer.index_document(original)

    updated = original.model_copy(update={"body": "갱신된 본문 내용."})
    chunk_count = indexer.index_document(updated)

    assert chunk_count == 1
    db = connect(index_db)
    try:
        meta_rows = db.execute(
            "SELECT text FROM chunk_meta WHERE source_id = 'doc-1'"
        ).fetchall()
        vec_rows = db.execute("SELECT COUNT(*) FROM vec_chunks").fetchone()[0]
        fts_rows = db.execute("SELECT COUNT(*) FROM fts_chunks").fetchone()[0]
    finally:
        db.close()
    assert len(meta_rows) == 1
    assert meta_rows[0][0] == "갱신된 본문 내용."
    assert vec_rows == 1
    assert fts_rows == 1


def test_index_document_preserves_other_documents_chunks(tmp_path):
    """한 문서를 재인덱싱해도 다른 문서의 청크는 그대로 남는다(rowid 충돌 없음)."""
    wiki_dir = tmp_path / "wiki"
    index_db = tmp_path / "index" / "wiki.db"
    indexer = Indexer(wiki_dir, index_db, embed_fn=_stub_embed_fn)

    doc_a = WikiDocument(
        id="doc-a",
        namespace="memory",
        created="2026-07-18T00:00:00+00:00",
        updated="2026-07-18T00:00:00+00:00",
        lifecycle="persistent",
        sensitivity="normal",
        source_turn="turn-1",
        body="문서 A 본문.",
    )
    doc_b = WikiDocument(
        id="doc-b",
        namespace="memory",
        created="2026-07-18T00:00:00+00:00",
        updated="2026-07-18T00:00:00+00:00",
        lifecycle="persistent",
        sensitivity="normal",
        source_turn="turn-1",
        body="문서 B 본문.",
    )
    indexer.index_document(doc_a)
    indexer.index_document(doc_b)

    indexer.index_document(doc_a.model_copy(update={"body": "문서 A 갱신 본문."}))

    db = connect(index_db)
    try:
        meta_rows = db.execute(
            "SELECT source_id, text FROM chunk_meta ORDER BY source_id"
        ).fetchall()
    finally:
        db.close()
    assert meta_rows == [
        ("doc-a", "문서 A 갱신 본문."),
        ("doc-b", "문서 B 본문."),
    ]


def test_default_embedder_loads_model_only_once(monkeypatch):
    """`default_embedder()`를 두 번 호출해도 모델 로더는 1회만 실행된다(프로세스당 캐시)."""
    monkeypatch.setattr(indexer_module, "_default_embedder_cache", None)
    load_count = {"n": 0}

    class _FakeModel:
        def encode(self, texts):
            return {"dense_vecs": [[0.0] for _ in texts]}

    def _fake_bgem3_flag_model(*args, **kwargs):
        load_count["n"] += 1
        return _FakeModel()

    fake_module = type("FakeFlagEmbedding", (), {"BGEM3FlagModel": _fake_bgem3_flag_model})
    monkeypatch.setitem(sys.modules, "FlagEmbedding", fake_module)

    first = indexer_module.default_embedder()
    second = indexer_module.default_embedder()

    assert first is second
    assert load_count["n"] == 1
