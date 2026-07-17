"""지식 회상 스모크 — sqlite-vec kNN + SQLite FTS5 BM25.

BGE-M3(dense 1024차원)로 문장 3건을 임베딩해 sqlite-vec에 삽입하고,
의미 질의 top-1이 기대 문장과 일치하는지 + FTS5 키워드 질의가 1건 이상
반환하는지 확인한다. RRF 융합은 기억 단계에서 정식 구현 — 여기서는 각 경로 동작만.
"""

import sqlite3
import sys

import sqlite_vec
from FlagEmbedding import BGEM3FlagModel

SENTENCES = [
    "오늘 회의에서 새 프로젝트 일정이 확정되었다.",
    "고양이는 하루의 대부분을 잠으로 보낸다.",
    "쿠버네티스 파드가 재시작을 반복하면 리소스 한도를 확인한다.",
]
SEMANTIC_QUERY = "반려동물의 수면 습관"       # 기대 top-1: 고양이 문장 (인덱스 1)
KEYWORD_QUERY = "쿠버네티스"                   # 기대: 파드 문장 1건 이상


def main() -> int:
    """임베딩→삽입→질의 왕복을 실행하고 성공 시 0을 반환한다."""
    # CPU 고정: vLLM이 GPU를 상시 점유(util 0.80 = ~9.6GB/12GB)하므로 임베더는 CPU 전담
    # (실측 2026-07-18: GPU 동시 적재 시 CUDA OOM — 단일 GPU 상시 서빙 전제의 파생 결정)
    model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=False, devices="cpu")
    embeddings = model.encode(SENTENCES)["dense_vecs"]

    db = sqlite3.connect(":memory:")
    db.enable_load_extension(True)
    sqlite_vec.load(db)
    db.enable_load_extension(False)

    # 벡터 경로: sqlite-vec kNN
    dim = len(embeddings[0])
    db.execute(f"CREATE VIRTUAL TABLE vec_chunks USING vec0(embedding float[{dim}])")
    for i, emb in enumerate(embeddings):
        db.execute(
            "INSERT INTO vec_chunks(rowid, embedding) VALUES (?, ?)",
            (i, emb.astype("float32").tobytes()),
        )
    query_emb = model.encode([SEMANTIC_QUERY])["dense_vecs"][0]
    row = db.execute(
        "SELECT rowid, distance FROM vec_chunks WHERE embedding MATCH ? ORDER BY distance LIMIT 1",
        (query_emb.astype("float32").tobytes(),),
    ).fetchone()
    vec_pass = row is not None and row[0] == 1
    print(f"[vec] top-1 rowid={row[0] if row else None} (기대 1) distance={row[1]:.4f} → {'PASS' if vec_pass else 'FAIL'}")

    # 키워드 경로: FTS5 BM25
    db.execute("CREATE VIRTUAL TABLE fts_chunks USING fts5(content)")
    db.executemany("INSERT INTO fts_chunks(content) VALUES (?)", [(s,) for s in SENTENCES])
    hits = db.execute(
        "SELECT rowid, bm25(fts_chunks) FROM fts_chunks WHERE fts_chunks MATCH ? ORDER BY bm25(fts_chunks) LIMIT 3",
        (KEYWORD_QUERY,),
    ).fetchall()
    fts_pass = len(hits) >= 1
    print(f"[fts5] hits={len(hits)} (기대 >=1) → {'PASS' if fts_pass else 'FAIL'}")

    return 0 if (vec_pass and fts_pass) else 1


if __name__ == "__main__":
    sys.exit(main())
