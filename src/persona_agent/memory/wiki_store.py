"""위키 저장소 — md 파일 CRUD(frontmatter) + 로컬 git 커밋 래퍼.

기억·지식 위키는 코드 레포와 분리된 **자체 로컬 git 저장소**를 가진다(감사 추적용).
원격 push는 절대 수행하지 않는다 — 이 모듈은 로컬 커밋만 만든다.
"""

import hashlib
import re
import subprocess
import unicodedata
from pathlib import Path

from pydantic import BaseModel, Field


class WikiDocument(BaseModel):
    """위키 md 페이지 1건 (frontmatter + 본문)."""

    id: str = Field(description="문서 slug (파일명 stem)")
    namespace: str = Field(description="위키 네임스페이스 디렉토리명")
    created: str = Field(description="생성 시각 ISO 8601")
    updated: str = Field(description="최종 갱신 시각 ISO 8601")
    lifecycle: str = Field(description="persistent|transient")
    sensitivity: str = Field(description="normal|sensitive")
    source_turn: str | None = Field(default=None, description="사실성 근거 대화 턴 참조")
    body: str = Field(description="본문 (사람이 읽는 정본 텍스트)")


_SLUG_INVALID = re.compile(r"[^a-z0-9\-]+")


def slugify(title: str) -> str:
    """제목을 파일명으로 쓸 수 있는 slug로 변환한다.

    한글 등 비ASCII 문자는 NFKD 정규화 후 제거하고, 남은 문자를 소문자·하이픈으로
    정리한다. 변환 결과가 완전히 비면(예: 제목이 한글뿐 — 본 프로젝트의 주 사용 언어)
    제목의 결정론적 해시 기반 slug로 폴백한다. 타임스탬프가 아닌 해시를 쓰는 이유는
    동일 제목이 항상 동일 slug로 매핑돼야 memory_writer의 기존 문서 갱신 감지가
    동작하기 때문이다.
    """
    normalized = unicodedata.normalize("NFKD", title)
    ascii_only = normalized.encode("ascii", "ignore").decode("ascii")
    slug = _SLUG_INVALID.sub("-", ascii_only.lower()).strip("-")
    if not slug:
        digest = hashlib.sha1(title.encode("utf-8")).hexdigest()[:12]
        slug = f"doc-{digest}"
    return slug


def _doc_path(wiki_dir: str | Path, namespace: str, doc_id: str) -> Path:
    """네임스페이스 하위 md 파일 경로를 계산한다."""
    return Path(wiki_dir) / namespace / f"{doc_id}.md"


def _serialize(doc: WikiDocument) -> str:
    """`WikiDocument`를 frontmatter+본문 md 텍스트로 직렬화한다."""

    def _fmt(value: str | None) -> str:
        return "null" if value is None else value

    lines = [
        "---",
        f"id: {doc.id}",
        f"namespace: {doc.namespace}",
        f"created: {doc.created}",
        f"updated: {doc.updated}",
        f"lifecycle: {doc.lifecycle}",
        f"sensitivity: {doc.sensitivity}",
        f"source_turn: {_fmt(doc.source_turn)}",
        "---",
        doc.body,
    ]
    return "\n".join(lines)


def _parse(text: str) -> WikiDocument:
    """frontmatter+본문 md 텍스트를 `WikiDocument`로 파싱한다.

    중첩 없는 평면 `key: value` 스칼라만 지원하는 최소 frontmatter 파서다 — 본
    프로젝트 스키마가 딱 그 형태라서 외부 yaml 의존성을 추가하지 않고 자체 구현했다.
    """
    parts = text.split("---", 2)
    if len(parts) < 3:
        raise ValueError("frontmatter 형식이 아닌 위키 문서")
    _, frontmatter_raw, body = parts
    fields: dict[str, str | None] = {}
    for line in frontmatter_raw.strip("\n").splitlines():
        if not line.strip():
            continue
        key, _, value = line.partition(":")
        value = value.strip()
        fields[key.strip()] = None if value == "null" else value
    return WikiDocument(
        id=fields.get("id") or "",
        namespace=fields.get("namespace") or "",
        created=fields.get("created") or "",
        updated=fields.get("updated") or "",
        lifecycle=fields.get("lifecycle") or "persistent",
        sensitivity=fields.get("sensitivity") or "normal",
        source_turn=fields.get("source_turn"),
        body=body.lstrip("\n"),
    )


def ensure_repo(wiki_dir: str | Path) -> None:
    """위키 디렉토리와 로컬 git 저장소가 없으면 생성한다. 원격은 추가하지 않는다."""
    path = Path(wiki_dir)
    path.mkdir(parents=True, exist_ok=True)
    if not (path / ".git").exists():
        subprocess.run(["git", "init"], cwd=path, capture_output=True, check=True)
        subprocess.run(
            ["git", "config", "user.email", "persona-agent@local"],
            cwd=path,
            capture_output=True,
            check=True,
        )
        subprocess.run(
            ["git", "config", "user.name", "persona-agent"],
            cwd=path,
            capture_output=True,
            check=True,
        )


def write_document(wiki_dir: str | Path, doc: WikiDocument) -> Path:
    """문서를 네임스페이스 디렉토리에 md 파일로 기록한다. 반환: 기록된 파일 경로."""
    path = _doc_path(wiki_dir, doc.namespace, doc.id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_serialize(doc), encoding="utf-8")
    return path


def read_document(wiki_dir: str | Path, namespace: str, doc_id: str) -> WikiDocument | None:
    """문서 1건을 읽는다. 파일이 없으면 None."""
    path = _doc_path(wiki_dir, namespace, doc_id)
    if not path.exists():
        return None
    return _parse(path.read_text(encoding="utf-8"))


def list_documents(wiki_dir: str | Path, namespace: str | None = None) -> list[WikiDocument]:
    """위키 전체(또는 특정 네임스페이스) 문서를 순회해 반환한다."""
    root = Path(wiki_dir)
    if not root.exists():
        return []
    if namespace:
        namespaces = [namespace]
    else:
        namespaces = sorted(p.name for p in root.iterdir() if p.is_dir() and p.name != ".git")

    docs: list[WikiDocument] = []
    for ns in namespaces:
        ns_dir = root / ns
        if not ns_dir.exists():
            continue
        for md_path in sorted(ns_dir.glob("*.md")):
            docs.append(_parse(md_path.read_text(encoding="utf-8")))
    return docs


def commit(wiki_dir: str | Path, message: str) -> str | None:
    """변경분을 위키 로컬 git에 커밋한다. 변경 없으면 커밋하지 않고 None을 반환한다."""
    path = Path(wiki_dir)
    subprocess.run(["git", "add", "-A"], cwd=path, capture_output=True, check=True)
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=path,
        capture_output=True,
        text=True,
        check=True,
    )
    if not status.stdout.strip():
        return None
    subprocess.run(
        ["git", "commit", "-m", message], cwd=path, capture_output=True, check=True
    )
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True, check=True
    )
    return result.stdout.strip()
