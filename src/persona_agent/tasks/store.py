"""task 저장소 — `tasks/` 네임스페이스 md CRUD + `task:` 커밋.

기억(memory/) 위키와 완전히 분리된 자체 frontmatter 스키마(status·due·created·completed)를
쓴다. 위키 디렉토리 초기화(`ensure_repo`)·slug 생성(`slugify`)·로컬 git 커밋(`commit`)은
`memory.wiki_store`의 범용 헬퍼를 그대로 재사용하고, 문서 직렬화/파싱만 task 전용
스키마를 위해 자체 구현한다 — `memory.wiki_store.WikiDocument`는 lifecycle·sensitivity 등
task와 무관한 필드를 갖고 있어 재사용하지 않는다.
"""

import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from persona_agent.memory import wiki_store

TASKS_NAMESPACE = "tasks"

TaskStatus = Literal["open", "done"]


class TaskDocument(BaseModel):
    """task md 문서 1건 (frontmatter + 본문=할일 내용)."""

    id: str = Field(description="task slug (파일명 stem)")
    status: TaskStatus = Field(description="task 상태")
    due: str | None = Field(default=None, description="기한 ISO 8601 날짜, 없으면 None")
    created: str = Field(description="생성 시각 ISO 8601")
    completed: str | None = Field(default=None, description="완료 시각 ISO 8601, 미완료면 None")
    title: str = Field(description="할일 내용 (본문)")


def _doc_path(wiki_dir: str | Path, slug: str) -> Path:
    """네임스페이스 하위 task md 파일 경로를 계산한다."""
    return Path(wiki_dir) / TASKS_NAMESPACE / f"{slug}.md"


def _serialize(doc: TaskDocument) -> str:
    """`TaskDocument`를 frontmatter+본문 md 텍스트로 직렬화한다."""

    def _fmt(value: str | None) -> str:
        return "null" if value is None else value

    lines = [
        "---",
        f"status: {doc.status}",
        f"due: {_fmt(doc.due)}",
        f"created: {doc.created}",
        f"completed: {_fmt(doc.completed)}",
        "---",
        doc.title,
    ]
    return "\n".join(lines)


def _parse(slug: str, text: str) -> TaskDocument:
    """frontmatter+본문 md 텍스트를 `TaskDocument`로 파싱한다.

    `wiki_store._parse`와 동형의 평면 `key: value` 최소 파서 — task 스키마 전용.
    """
    parts = text.split("---", 2)
    if len(parts) < 3:
        raise ValueError("frontmatter 형식이 아닌 task 문서")
    _, frontmatter_raw, body = parts
    fields: dict[str, str | None] = {}
    for line in frontmatter_raw.strip("\n").splitlines():
        if not line.strip():
            continue
        key, _, value = line.partition(":")
        value = value.strip()
        fields[key.strip()] = None if value == "null" else value
    return TaskDocument(
        id=slug,
        status=fields.get("status") or "open",  # type: ignore[arg-type]
        due=fields.get("due"),
        created=fields.get("created") or "",
        completed=fields.get("completed"),
        title=body.lstrip("\n").rstrip("\n"),
    )


def create_task(wiki_dir: str | Path, title: str, due: str | None = None) -> TaskDocument:
    """새 task를 `open` 상태로 생성해 md로 기록하고 위키 로컬 git에 `task:` 커밋한다.

    slug는 제목 slug + 짧은 uuid 접미어로 만든다 — 같은 제목의 task가 여러 건
    생성될 수 있어(예: "우유 사기"를 두 번 추가) 결정론 해시 단독으로는 충돌하기
    때문에(기억 문서와 달리 task는 "같은 제목=같은 문서"가 아니라 매번 새 항목이다).
    """
    wiki_store.ensure_repo(wiki_dir)
    base_slug = wiki_store.slugify(title)
    slug = f"{base_slug}-{uuid.uuid4().hex[:6]}"
    now = datetime.now(tz=UTC).isoformat()
    doc = TaskDocument(id=slug, status="open", due=due, created=now, completed=None, title=title)

    path = _doc_path(wiki_dir, slug)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_serialize(doc), encoding="utf-8")

    wiki_store.commit(wiki_dir, f"task: created {slug}")
    return doc


def list_open(wiki_dir: str | Path) -> list[TaskDocument]:
    """`tasks/` 네임스페이스에서 `status=open`인 task 전체를 반환한다."""
    root = Path(wiki_dir) / TASKS_NAMESPACE
    if not root.exists():
        return []
    docs: list[TaskDocument] = []
    for md_path in sorted(root.glob("*.md")):
        doc = _parse(md_path.stem, md_path.read_text(encoding="utf-8"))
        if doc.status == "open":
            docs.append(doc)
    return docs


def find_by_title(wiki_dir: str | Path, target: str) -> list[TaskDocument]:
    """제목에 `target` 문자열이 포함된 open task를 검색한다 (완료 대상 식별용)."""
    return [doc for doc in list_open(wiki_dir) if target in doc.title]


def complete_task(wiki_dir: str | Path, slug: str) -> TaskDocument | None:
    """slug에 해당하는 task를 `done`으로 갱신하고 위키 로컬 git에 커밋한다.

    문서가 없으면 None을 반환한다. 이미 `done`이면 갱신·커밋 없이 그대로 반환한다
    (멱등 — 중복 완료 요청이 새 커밋을 만들지 않게).
    """
    path = _doc_path(wiki_dir, slug)
    if not path.exists():
        return None
    doc = _parse(slug, path.read_text(encoding="utf-8"))
    if doc.status == "done":
        return doc

    now = datetime.now(tz=UTC).isoformat()
    updated = doc.model_copy(update={"status": "done", "completed": now})
    path.write_text(_serialize(updated), encoding="utf-8")
    wiki_store.commit(wiki_dir, f"task: completed {slug}")
    return updated
