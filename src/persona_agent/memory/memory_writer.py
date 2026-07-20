"""기억 write 파이프라인 — proposal → validator 4검사 → 통과 시 위키 md 기록 + git 커밋.

LLM이 위키 파일에 직접 쓰는 경로는 존재하지 않는다. 모든 기억 쓰기는 반드시 이
파이프라인(`write()`)을 거친다 — 기억 오염(hallucinated write) 방지.
"""

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field

from persona_agent.memory import wiki_store
from persona_agent.memory.indexer import EmbedFn, Indexer
from persona_agent.memory.proposal import MemoryProposal
from persona_agent.memory.validator import NearestLookup, validate

WriteAction = Literal["created", "updated", "skipped", "rejected"]


class WriteResult(BaseModel):
    """`write()` 1회 호출의 결과."""

    ok: bool = Field(description="파이프라인 성공 여부 (rejected가 아니면 True)")
    action: WriteAction = Field(description="최종 처리 액션")
    doc_id: str | None = Field(default=None, description="기록·매칭된 문서 id")
    reason: str = Field(description="판단 사유")
    commit_hash: str | None = Field(default=None, description="git 커밋 해시 (신규/갱신 시)")


def write(
    proposal: MemoryProposal,
    wiki_dir: str,
    nearest_lookup: NearestLookup | None = None,
    *,
    index_db: str | None = None,
    embed_fn: EmbedFn | None = None,
) -> WriteResult:
    """proposal을 검증하고 통과 시 위키에 기록한 뒤 위키 로컬 git에 커밋한다.

    `nearest_lookup`은 validator의 중복 검사에 주입되는 콜백(`retriever.Retriever.nearest`
    와 호환)이다. 인덱스가 아직 없으면 `None`으로 두어 중복 검사를 우아하게 스킵한다.

    `index_db`를 지정하면(created/updated 처리 시에만) 방금 기록한 문서를
    `Indexer.index_document()`로 증분 인덱싱해, 재생성(`rebuild()`) 없이도 바로 다음
    질의부터 회상 가능하게 한다. `index_db`가 `None`(디폴트)이면 인덱싱을 생략한다
    (하위호환 — 기존 mock 테스트·인덱스 미사용 호출부는 그대로 동작).
    """
    validation = validate(proposal, nearest_lookup=nearest_lookup)

    if validation.action == "reject":
        return WriteResult(ok=False, action="rejected", reason=validation.reason)

    if validation.action == "skip":
        return WriteResult(
            ok=True,
            action="skipped",
            doc_id=validation.duplicate_of,
            reason=validation.reason,
        )

    slug = wiki_store.slugify(proposal.title)
    now = datetime.now(tz=UTC).isoformat()
    existing = wiki_store.read_document(wiki_dir, proposal.namespace, slug)

    doc = wiki_store.WikiDocument(
        id=slug,
        namespace=proposal.namespace,
        created=existing.created if existing else now,
        updated=now,
        lifecycle=proposal.lifecycle,
        sensitivity=validation.sensitivity,
        source_turn=proposal.source_turn,
        body=proposal.body,
    )

    wiki_store.ensure_repo(wiki_dir)
    wiki_store.write_document(wiki_dir, doc)

    action: WriteAction = "updated" if existing else "created"
    commit_hash = wiki_store.commit(wiki_dir, f"memory: {action} {slug}")

    if index_db is not None:
        Indexer(wiki_dir, index_db, embed_fn=embed_fn).index_document(doc)

    return WriteResult(
        ok=True, action=action, doc_id=slug, reason="기록 완료", commit_hash=commit_hash
    )
