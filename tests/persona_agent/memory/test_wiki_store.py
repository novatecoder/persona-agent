"""wiki_store — frontmatter 왕복·git 커밋 테스트."""

import subprocess

from persona_agent.memory.wiki_store import (
    WikiDocument,
    commit,
    ensure_repo,
    list_documents,
    read_document,
    slugify,
    write_document,
)


def _make_doc(doc_id: str = "test-doc", namespace: str = "memory") -> WikiDocument:
    """테스트용 WikiDocument를 생성한다."""
    return WikiDocument(
        id=doc_id,
        namespace=namespace,
        created="2026-07-18T00:00:00+00:00",
        updated="2026-07-18T00:00:00+00:00",
        lifecycle="persistent",
        sensitivity="normal",
        source_turn="turn-1",
        body="사용자는 강아지를 키운다.",
    )


def test_slugify_transliterates_korean_title():
    """한글 제목도 slug 생성 시 예외 없이 폴백 slug를 생성한다."""
    slug = slugify("강아지 이름은 초코")

    assert slug
    assert slug.startswith("doc-")


def test_slugify_ascii_title_lowercased_and_hyphenated():
    """ASCII 제목은 소문자·하이픈으로 정규화된다."""
    slug = slugify("User Favorite Color")

    assert slug == "user-favorite-color"


def test_write_and_read_document_roundtrip(tmp_path):
    """frontmatter 포함 md 파일로 기록한 문서를 그대로 읽어올 수 있다."""
    doc = _make_doc()

    write_document(tmp_path, doc)
    loaded = read_document(tmp_path, "memory", "test-doc")

    assert loaded is not None
    assert loaded.id == doc.id
    assert loaded.namespace == doc.namespace
    assert loaded.lifecycle == doc.lifecycle
    assert loaded.sensitivity == doc.sensitivity
    assert loaded.source_turn == doc.source_turn
    assert loaded.body == doc.body


def test_read_document_returns_none_when_missing(tmp_path):
    """존재하지 않는 문서는 None을 반환한다."""
    assert read_document(tmp_path, "memory", "nope") is None


def test_write_document_with_null_source_turn_roundtrips_as_none(tmp_path):
    """source_turn이 None인 문서도 `null` 직렬화·역직렬화가 왕복된다."""
    doc = _make_doc(doc_id="no-source")
    doc = doc.model_copy(update={"source_turn": None})

    write_document(tmp_path, doc)
    loaded = read_document(tmp_path, "memory", "no-source")

    assert loaded is not None
    assert loaded.source_turn is None


def test_list_documents_returns_all_namespaces(tmp_path):
    """네임스페이스 미지정 시 모든 네임스페이스 문서를 반환한다."""
    write_document(tmp_path, _make_doc(doc_id="mem-1", namespace="memory"))
    write_document(tmp_path, _make_doc(doc_id="know-1", namespace="knowledge"))

    docs = list_documents(tmp_path)

    assert {d.id for d in docs} == {"mem-1", "know-1"}


def test_list_documents_filters_by_namespace(tmp_path):
    """네임스페이스를 지정하면 해당 네임스페이스만 반환한다."""
    write_document(tmp_path, _make_doc(doc_id="mem-1", namespace="memory"))
    write_document(tmp_path, _make_doc(doc_id="know-1", namespace="knowledge"))

    docs = list_documents(tmp_path, namespace="memory")

    assert [d.id for d in docs] == ["mem-1"]


def test_list_documents_empty_wiki_returns_empty_list(tmp_path):
    """위키 디렉토리가 없으면 빈 리스트를 반환한다(온보딩 초기 상태)."""
    docs = list_documents(tmp_path / "does-not-exist")

    assert docs == []


def test_ensure_repo_initializes_local_git_without_remote(tmp_path):
    """위키 디렉토리가 없으면 로컬 git 저장소를 생성하고 원격은 추가하지 않는다."""
    wiki_dir = tmp_path / "wiki"

    ensure_repo(wiki_dir)

    assert (wiki_dir / ".git").exists()
    remotes = subprocess.run(
        ["git", "remote"], cwd=wiki_dir, capture_output=True, text=True, check=True
    )
    assert remotes.stdout.strip() == ""


def test_ensure_repo_is_idempotent(tmp_path):
    """이미 git 저장소가 있으면 재초기화하지 않는다(예외 없이 반환)."""
    wiki_dir = tmp_path / "wiki"
    ensure_repo(wiki_dir)

    ensure_repo(wiki_dir)  # 두 번째 호출도 예외 없이 통과해야 한다

    assert (wiki_dir / ".git").exists()


def test_commit_creates_memory_prefixed_commit(tmp_path):
    """변경분이 있으면 `memory:` prefix 커밋을 남기고 커밋 해시를 반환한다."""
    wiki_dir = tmp_path / "wiki"
    ensure_repo(wiki_dir)
    write_document(wiki_dir, _make_doc())

    commit_hash = commit(wiki_dir, "memory: create test-doc")

    assert commit_hash
    log = subprocess.run(
        ["git", "log", "-1", "--pretty=%s"],
        cwd=wiki_dir,
        capture_output=True,
        text=True,
        check=True,
    )
    assert log.stdout.strip() == "memory: create test-doc"


def test_commit_returns_none_when_no_changes(tmp_path):
    """변경분이 없으면 커밋하지 않고 None을 반환한다."""
    wiki_dir = tmp_path / "wiki"
    ensure_repo(wiki_dir)
    write_document(wiki_dir, _make_doc())
    commit(wiki_dir, "memory: create test-doc")

    second = commit(wiki_dir, "memory: no-op")

    assert second is None
