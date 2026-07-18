"""FTS5(BM25) + sqlite-vec(kNN) 하이브리드 검색 — RRF 융합.

인덱스 DB(파생물)가 없거나 필요 테이블이 없으면 빈 결과를 반환한다 — 초기 위키
온보딩 상태이며 회상 "실패"가 아니다.
"""

import sqlite3
from pathlib import Path

from pydantic import BaseModel, Field

from persona_agent.memory.indexer import EmbedFn, connect, default_embedder, to_blob

DEFAULT_K = 6
DEFAULT_K_RRF = 60
_REQUIRED_TABLES = ("vec_chunks", "fts_chunks", "chunk_meta")


class Chunk(BaseModel):
    """검색·중복검사에서 반환하는 청크 1건."""

    text: str = Field(description="청크 본문 텍스트")
    source_id: str = Field(description="원본 위키 문서 id")
    namespace: str = Field(description="원본 문서 네임스페이스")
    score: float = Field(description="`search()`는 RRF 융합 점수, `nearest()`는 코사인 유사도")


def _connect_if_ready(index_db_path: Path) -> sqlite3.Connection | None:
    """인덱스 DB가 없거나 필요 테이블이 없으면 None을 반환한다."""
    if not index_db_path.exists():
        return None
    db = connect(index_db_path)
    existing = {
        row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    if not set(_REQUIRED_TABLES).issubset(existing):
        db.close()
        return None
    return db


def _fetch_meta(db: sqlite3.Connection, rowid: int) -> tuple[str, str, str] | None:
    """`chunk_meta`에서 rowid에 해당하는 (source_id, namespace, text)를 조회한다."""
    row = db.execute(
        "SELECT source_id, namespace, text FROM chunk_meta WHERE rowid = ?", (rowid,)
    ).fetchone()
    return (row[0], row[1], row[2]) if row else None


def _fts_search(db: sqlite3.Connection, query: str, k: int) -> list[tuple[int]]:
    """FTS5 BM25 검색을 실행한다. 질의 구문 오류(특수문자 등)는 빈 결과로 완화한다."""
    try:
        return db.execute(
            "SELECT rowid FROM fts_chunks WHERE fts_chunks MATCH ? "
            "ORDER BY bm25(fts_chunks) LIMIT ?",
            (query, k),
        ).fetchall()
    except sqlite3.OperationalError:
        return []


class Retriever:
    """인덱스 DB를 대상으로 하이브리드 검색(RRF)·최근접 조회(중복 검사용)를 수행한다."""

    def __init__(self, index_db_path: str | Path, embed_fn: EmbedFn | None = None) -> None:
        """검색기를 구성한다. `embed_fn` 미주입 시 실 BGE-M3 CPU 임베더를 지연 사용한다."""
        self.index_db_path = Path(index_db_path)
        self._embed_fn = embed_fn

    def _embed_one(self, text: str) -> list[float]:
        """질의 텍스트 1건을 임베딩한다(지연 초기화)."""
        if self._embed_fn is None:
            self._embed_fn = default_embedder()
        return self._embed_fn([text])[0]

    def search(self, query: str, k: int = DEFAULT_K, k_rrf: int = DEFAULT_K_RRF) -> list[Chunk]:
        """FTS5·sqlite-vec 각 top-k 결과를 RRF(`1/(k_rrf+rank)`)로 융합해 반환한다.

        인덱스가 준비되지 않았으면 빈 리스트를 반환한다.
        """
        db = _connect_if_ready(self.index_db_path)
        if db is None:
            return []
        try:
            rrf_scores: dict[int, float] = {}

            fts_rows = _fts_search(db, query, k)
            for rank, (rowid,) in enumerate(fts_rows, start=1):
                rrf_scores[rowid] = rrf_scores.get(rowid, 0.0) + 1.0 / (k_rrf + rank)

            query_embedding = self._embed_one(query)
            vec_rows = db.execute(
                "SELECT rowid FROM vec_chunks WHERE embedding MATCH ? ORDER BY distance LIMIT ?",
                (to_blob(query_embedding), k),
            ).fetchall()
            for rank, (rowid,) in enumerate(vec_rows, start=1):
                rrf_scores[rowid] = rrf_scores.get(rowid, 0.0) + 1.0 / (k_rrf + rank)

            ranked = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)[:k]

            chunks: list[Chunk] = []
            for rowid, score in ranked:
                meta = _fetch_meta(db, rowid)
                if meta is None:
                    continue
                source_id, namespace, text = meta
                chunks.append(
                    Chunk(text=text, source_id=source_id, namespace=namespace, score=score)
                )
            return chunks
        finally:
            db.close()

    def nearest(self, text: str) -> Chunk | None:
        """단일 텍스트의 최근접 청크 1건을 코사인 유사도(`score`)와 함께 반환한다.

        validator의 중복 검사가 이 메서드를 사용한다. 인덱스가 없으면 None.
        """
        db = _connect_if_ready(self.index_db_path)
        if db is None:
            return None
        try:
            embedding = self._embed_one(text)
            row = db.execute(
                "SELECT rowid, distance FROM vec_chunks WHERE embedding MATCH ? "
                "ORDER BY distance LIMIT 1",
                (to_blob(embedding),),
            ).fetchone()
            if row is None:
                return None
            rowid, distance = row
            meta = _fetch_meta(db, rowid)
            if meta is None:
                return None
            source_id, namespace, chunk_text = meta
            similarity = 1.0 - distance
            return Chunk(
                text=chunk_text, source_id=source_id, namespace=namespace, score=similarity
            )
        finally:
            db.close()
