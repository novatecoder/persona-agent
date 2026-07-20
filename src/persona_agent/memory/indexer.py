"""위키 md → 청킹 → BGE-M3(CPU) dense 임베딩 + FTS5 인덱스 적재.

인덱스는 **파생물** — 위키 md가 정본이며 `Indexer.rebuild()`로 언제든 전체
재생성할 수 있다. 임베딩은 CPU 전담이다: vLLM이 GPU를 상시 점유하므로 동시 적재 시
CUDA OOM이 발생한다(P0 실측). 그래서 `BGEM3FlagModel(use_fp16=False, devices="cpu")`로
고정한다.
"""

import sqlite3
import struct
from collections.abc import Callable
from pathlib import Path

import sqlite_vec

from persona_agent.memory import wiki_store

EMBED_DIM = 1024
DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 100

# 텍스트 리스트 → dense 임베딩 리스트(각 EMBED_DIM 차원)를 반환하는 콜백.
# 실 모드는 `default_embedder()`, 테스트는 결정론 stub을 주입한다.
EmbedFn = Callable[[list[str]], list[list[float]]]

_MODEL_NAME = "BAAI/bge-m3"

# 프로세스당 1회만 BGE-M3를 로드하기 위한 모듈 레벨 캐시.
# retrieve/write 등 호출 시마다 재로드되면 턴마다 수 초 지연이 발생하므로(직전 관찰된
# perf 이슈), 최초 호출 시에만 모델을 적재하고 이후는 캐시된 임베더를 재사용한다.
_default_embedder_cache: EmbedFn | None = None


def default_embedder() -> EmbedFn:
    """실 BGE-M3 CPU 임베더를 지연 로드해 반환한다(프로세스당 1회 캐시).

    `FlagEmbedding` import를 호출 시점까지 지연시켜, 테스트에서 stub을 주입하는 한
    무거운 모델 로드가 발생하지 않게 한다. 두 번째 호출부터는 캐시된 임베더 함수를
    바로 반환해 모델 재적재를 피한다.
    """
    global _default_embedder_cache
    if _default_embedder_cache is not None:
        return _default_embedder_cache

    from FlagEmbedding import BGEM3FlagModel

    model = BGEM3FlagModel(_MODEL_NAME, use_fp16=False, devices="cpu")

    def _embed(texts: list[str]) -> list[list[float]]:
        """문장 리스트를 dense 임베딩 리스트로 변환한다."""
        vecs = model.encode(texts)["dense_vecs"]
        return [vec.tolist() for vec in vecs]

    _default_embedder_cache = _embed
    return _default_embedder_cache


def _chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """본문을 오버랩 슬라이딩 윈도우로 청킹한다.

    빈 본문은 빈 리스트를 반환하고, 청크 크기 이하 본문은 그대로 청크 1건이 된다.
    """
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]
    step = max(chunk_size - chunk_overlap, 1)
    chunks: list[str] = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + chunk_size])
        if start + chunk_size >= len(text):
            break
        start += step
    return chunks


def to_blob(embedding: list[float]) -> bytes:
    """임베딩 벡터를 sqlite-vec가 요구하는 float32 바이너리로 변환한다."""
    return struct.pack(f"{len(embedding)}f", *embedding)


def connect(index_db_path: Path) -> sqlite3.Connection:
    """sqlite-vec 확장을 로드한 커넥션을 생성한다. 부모 디렉토리를 자동 생성한다."""
    index_db_path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(index_db_path))
    db.enable_load_extension(True)
    sqlite_vec.load(db)
    db.enable_load_extension(False)
    return db


class Indexer:
    """위키 md 전체를 인덱스 DB(sqlite-vec + FTS5)로 파생시킨다."""

    def __init__(
        self,
        wiki_dir: str | Path,
        index_db_path: str | Path,
        embed_fn: EmbedFn | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> None:
        """인덱서를 구성한다.

        `embed_fn` 미주입 시 실 BGE-M3 CPU 임베더를 최초 `rebuild()` 호출 시점에
        지연 로드한다(테스트에서는 결정론 stub 주입으로 무거운 로드를 회피한다).
        """
        self.wiki_dir = Path(wiki_dir)
        self.index_db_path = Path(index_db_path)
        self._embed_fn = embed_fn
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _embed(self, texts: list[str]) -> list[list[float]]:
        """임베딩 함수를 지연 초기화 후 호출한다."""
        if self._embed_fn is None:
            self._embed_fn = default_embedder()
        return self._embed_fn(texts)

    def rebuild(self) -> int:
        """인덱스를 드롭하고 위키 md 전체로 재생성한다.

        동일 위키 상태에서 반복 호출해도 동일 청크 집합·동일 결과를 산출한다
        (파생물의 재생성 결정성). 반환값은 인덱싱된 청크 수.
        """
        entries: list[tuple[str, str, str]] = []
        for doc in wiki_store.list_documents(self.wiki_dir):
            for chunk in _chunk_text(doc.body, self.chunk_size, self.chunk_overlap):
                entries.append((doc.id, doc.namespace, chunk))

        embeddings = self._embed([text for _, _, text in entries]) if entries else []
        # 임베딩 실제 차원으로 테이블을 만든다 — 실 BGE-M3(1024)뿐 아니라 테스트 stub
        # 임베딩(소형 차원)도 동일 경로로 동작하게 하기 위함(EMBED_DIM은 빈 위키 시 폴백값).
        dim = len(embeddings[0]) if embeddings else EMBED_DIM

        db = connect(self.index_db_path)
        try:
            db.execute("DROP TABLE IF EXISTS vec_chunks")
            db.execute("DROP TABLE IF EXISTS fts_chunks")
            db.execute("DROP TABLE IF EXISTS chunk_meta")
            db.execute(
                f"CREATE VIRTUAL TABLE vec_chunks USING "
                f"vec0(embedding float[{dim}] distance_metric=cosine)"
            )
            db.execute("CREATE VIRTUAL TABLE fts_chunks USING fts5(content)")
            db.execute(
                "CREATE TABLE chunk_meta ("
                "rowid INTEGER PRIMARY KEY, source_id TEXT, namespace TEXT, text TEXT)"
            )

            if entries:
                for rowid, ((source_id, namespace, text), embedding) in enumerate(
                    zip(entries, embeddings, strict=True)
                ):
                    db.execute(
                        "INSERT INTO vec_chunks(rowid, embedding) VALUES (?, ?)",
                        (rowid, to_blob(embedding)),
                    )
                    db.execute(
                        "INSERT INTO fts_chunks(rowid, content) VALUES (?, ?)", (rowid, text)
                    )
                    db.execute(
                        "INSERT INTO chunk_meta(rowid, source_id, namespace, text) "
                        "VALUES (?, ?, ?, ?)",
                        (rowid, source_id, namespace, text),
                    )
            db.commit()
            return len(entries)
        finally:
            db.close()

    def _ensure_tables(self, db: sqlite3.Connection, dim: int) -> None:
        """인덱스 테이블이 없으면 생성한다. 증분 경로라 기존 테이블은 DROP하지 않는다."""
        exists = db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='chunk_meta'"
        ).fetchone()
        if exists:
            return
        db.execute(
            f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING "
            f"vec0(embedding float[{dim}] distance_metric=cosine)"
        )
        db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS fts_chunks USING fts5(content)")
        db.execute(
            "CREATE TABLE IF NOT EXISTS chunk_meta ("
            "rowid INTEGER PRIMARY KEY, source_id TEXT, namespace TEXT, text TEXT)"
        )

    def index_document(self, doc: wiki_store.WikiDocument) -> int:
        """단일 문서만 증분 인덱싱한다(upsert) — 전체 `rebuild()` 없이 write 경로에서 호출된다.

        해당 문서(`doc.id` == source_id)의 기존 청크 행을 vec_chunks·fts_chunks·
        chunk_meta에서 모두 지운 뒤 최신 본문으로 재청킹해 새로 삽입한다(문서 갱신
        대응 — 같은 문서를 재write해도 청크가 중복 누적되지 않는다). rowid는 기존
        최대값+1부터 할당해 다른 문서 청크와 충돌하지 않게 한다. 반환값은 새로
        삽입한 청크 수.
        """
        chunks = _chunk_text(doc.body, self.chunk_size, self.chunk_overlap)
        embeddings = self._embed(chunks) if chunks else []
        dim = len(embeddings[0]) if embeddings else EMBED_DIM

        db = connect(self.index_db_path)
        try:
            self._ensure_tables(db, dim)

            existing_rowids = [
                row[0]
                for row in db.execute(
                    "SELECT rowid FROM chunk_meta WHERE source_id = ?", (doc.id,)
                ).fetchall()
            ]
            for rowid in existing_rowids:
                db.execute("DELETE FROM vec_chunks WHERE rowid = ?", (rowid,))
                db.execute("DELETE FROM fts_chunks WHERE rowid = ?", (rowid,))
                db.execute("DELETE FROM chunk_meta WHERE rowid = ?", (rowid,))

            next_rowid = db.execute("SELECT COALESCE(MAX(rowid), -1) FROM chunk_meta").fetchone()[
                0
            ] + 1

            for offset, (text, embedding) in enumerate(zip(chunks, embeddings, strict=True)):
                rowid = next_rowid + offset
                db.execute(
                    "INSERT INTO vec_chunks(rowid, embedding) VALUES (?, ?)",
                    (rowid, to_blob(embedding)),
                )
                db.execute(
                    "INSERT INTO fts_chunks(rowid, content) VALUES (?, ?)", (rowid, text)
                )
                db.execute(
                    "INSERT INTO chunk_meta(rowid, source_id, namespace, text) "
                    "VALUES (?, ?, ?, ?)",
                    (rowid, doc.id, doc.namespace, text),
                )
            db.commit()
            return len(chunks)
        finally:
            db.close()
