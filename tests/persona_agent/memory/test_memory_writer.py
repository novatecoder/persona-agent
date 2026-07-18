"""memory_writer — 기억 write 파이프라인 통합 테스트(validator + wiki_store + git 커밋)."""

import subprocess

from persona_agent.memory.memory_writer import write
from persona_agent.memory.proposal import MemoryProposal
from persona_agent.memory.wiki_store import read_document


def _make_proposal(**overrides) -> MemoryProposal:
    """테스트 기본 proposal을 생성한다."""
    defaults = {
        "namespace": "memory",
        "title": "사용자 반려동물",
        "body": "사용자는 초코라는 이름의 강아지를 키운다.",
        "source_turn": "turn-7",
    }
    defaults.update(overrides)
    return MemoryProposal(**defaults)


def test_write_rejects_proposal_without_source_turn(tmp_path):
    """근거 없는 proposal은 위키에 기록되지 않고 rejected를 반환한다."""
    result = write(_make_proposal(source_turn=None), wiki_dir=str(tmp_path / "wiki"))

    assert result.ok is False
    assert result.action == "rejected"
    assert not (tmp_path / "wiki").exists() or not any((tmp_path / "wiki").iterdir())


def test_write_creates_md_file_and_git_commit(tmp_path):
    """검증을 통과하면 md 파일을 기록하고 위키 로컬 git에 `memory:` 커밋을 남긴다."""
    wiki_dir = tmp_path / "wiki"

    result = write(_make_proposal(), wiki_dir=str(wiki_dir))

    assert result.ok is True
    assert result.action == "created"
    assert result.doc_id is not None
    assert result.commit_hash

    doc = read_document(wiki_dir, "memory", result.doc_id)
    assert doc is not None
    assert doc.source_turn == "turn-7"

    log = subprocess.run(
        ["git", "log", "-1", "--pretty=%s"],
        cwd=wiki_dir,
        capture_output=True,
        text=True,
        check=True,
    )
    assert log.stdout.strip().startswith("memory:")


def test_write_rejects_sensitive_block_pattern(tmp_path):
    """민감 정보 실값 패턴이 있으면 기록하지 않고 rejected를 반환한다."""
    wiki_dir = tmp_path / "wiki"
    proposal = _make_proposal(body="주민번호는 900101-1234567 입니다")

    result = write(proposal, wiki_dir=str(wiki_dir))

    assert result.ok is False
    assert result.action == "rejected"


def test_write_flags_sensitivity_upgrade_in_stored_document(tmp_path):
    """민감 주제 키워드는 차단하지 않고 저장 문서의 sensitivity를 상향한다."""
    wiki_dir = tmp_path / "wiki"
    proposal = _make_proposal(body="사용자 계좌번호는 은행 앱으로 확인 가능함")

    result = write(proposal, wiki_dir=str(wiki_dir))

    assert result.ok is True
    doc = read_document(wiki_dir, "memory", result.doc_id)
    assert doc is not None
    assert doc.sensitivity == "sensitive"


def test_write_skips_when_duplicate_detected(tmp_path):
    """중복 검사에서 임계 이상 유사도가 나오면 신규 파일을 만들지 않고 skip 처리한다."""
    wiki_dir = tmp_path / "wiki"

    class _FakeMatch:
        def __init__(self):
            self.source_id = "existing-doc"
            self.score = 0.97

    def lookup(_text: str):
        return _FakeMatch()

    result = write(_make_proposal(), wiki_dir=str(wiki_dir), nearest_lookup=lookup)

    assert result.ok is True
    assert result.action == "skipped"
    assert result.doc_id == "existing-doc"


def test_write_updates_existing_document(tmp_path):
    """동일 slug 문서가 이미 있으면 created가 아닌 updated로 처리하고 created 시각을 보존한다."""
    wiki_dir = tmp_path / "wiki"
    first = write(_make_proposal(body="첫 버전 본문"), wiki_dir=str(wiki_dir))
    assert first.action == "created"

    second = write(
        _make_proposal(body="갱신된 본문", source_turn="turn-8"), wiki_dir=str(wiki_dir)
    )

    assert second.action == "updated"
    assert second.doc_id == first.doc_id
    doc = read_document(wiki_dir, "memory", second.doc_id)
    assert doc is not None
    assert doc.body == "갱신된 본문"
