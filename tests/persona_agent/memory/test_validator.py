"""validator — 4검사(사실성·생명주기·민감도·중복) 단위 테스트."""

from persona_agent.memory.proposal import MemoryProposal
from persona_agent.memory.validator import (
    check_duplicate,
    check_factuality,
    check_lifecycle,
    check_sensitivity,
    validate,
)


class _FakeMatch:
    """`nearest_lookup` 콜백 반환값을 흉내내는 최소 stub (source_id·score만 필요)."""

    def __init__(self, source_id: str, score: float):
        self.source_id = source_id
        self.score = score


def _make_proposal(**overrides) -> MemoryProposal:
    """테스트 기본 proposal을 생성한다."""
    defaults = {
        "namespace": "memory",
        "title": "사용자 취미",
        "body": "사용자는 주말마다 등산을 한다.",
        "source_turn": "turn-42",
        "lifecycle": "persistent",
        "sensitivity": "normal",
    }
    defaults.update(overrides)
    return MemoryProposal(**defaults)


def test_check_factuality_passes_with_source_turn():
    """source_turn이 있으면 사실성 검사를 통과한다."""
    result = check_factuality(_make_proposal(source_turn="turn-1"))

    assert result.passed is True


def test_check_factuality_fails_without_source_turn():
    """source_turn이 없으면 사실성 검사가 실패한다(hallucinated write 방지)."""
    result = check_factuality(_make_proposal(source_turn=None))

    assert result.passed is False


def test_check_factuality_fails_with_blank_source_turn():
    """공백만 있는 source_turn도 근거 없음으로 처리한다."""
    result = check_factuality(_make_proposal(source_turn="   "))

    assert result.passed is False


def test_check_lifecycle_passes_for_valid_enum():
    """persistent/transient는 생명주기 검사를 통과한다."""
    assert check_lifecycle(_make_proposal(lifecycle="transient")).passed is True


def test_check_sensitivity_blocks_resident_registration_number():
    """주민등록번호 형식이 본문에 있으면 차단된다."""
    proposal = _make_proposal(body="내 번호는 900101-1234567 이야")

    result, sensitivity = check_sensitivity(proposal)

    assert result.passed is False
    assert sensitivity == "normal"


def test_check_sensitivity_blocks_plaintext_password():
    """평문 비밀번호 대입 패턴이 있으면 차단된다."""
    proposal = _make_proposal(body="내 계정 password: hunter2 저장해줘")

    result, _ = check_sensitivity(proposal)

    assert result.passed is False


def test_check_sensitivity_flags_topic_keyword_without_blocking():
    """민감 주제 키워드(계좌번호 등)는 차단하지 않고 sensitivity만 상향한다."""
    proposal = _make_proposal(body="사용자 계좌번호는 은행 앱에서 확인 가능하다고 함")

    result, sensitivity = check_sensitivity(proposal)

    assert result.passed is True
    assert sensitivity == "sensitive"


def test_check_sensitivity_passes_clean_text():
    """민감 패턴이 전혀 없으면 원본 sensitivity를 유지한 채 통과한다."""
    proposal = _make_proposal(sensitivity="normal")

    result, sensitivity = check_sensitivity(proposal)

    assert result.passed is True
    assert sensitivity == "normal"


def test_check_duplicate_skips_when_no_lookup_injected():
    """중복 검사 콜백이 없으면(인덱스 미생성) 통과시키고 중복 없음으로 처리한다."""
    result, duplicate_of = check_duplicate(_make_proposal(), nearest_lookup=None)

    assert result.passed is True
    assert duplicate_of is None


def test_check_duplicate_flags_when_similarity_above_threshold():
    """유사도가 임계(0.9) 이상이면 기존 문서 id를 중복으로 반환한다."""

    def lookup(_text: str):
        return _FakeMatch(source_id="existing-doc", score=0.95)

    result, duplicate_of = check_duplicate(_make_proposal(), nearest_lookup=lookup)

    assert result.passed is True
    assert duplicate_of == "existing-doc"


def test_check_duplicate_passes_when_similarity_below_threshold():
    """유사도가 임계 미만이면 신규로 처리한다(중복 아님)."""

    def lookup(_text: str):
        return _FakeMatch(source_id="existing-doc", score=0.4)

    _, duplicate_of = check_duplicate(_make_proposal(), nearest_lookup=lookup)

    assert duplicate_of is None


def test_validate_rejects_without_source_turn():
    """종합 validate()는 사실성 미확인 시 reject를 반환한다."""
    result = validate(_make_proposal(source_turn=None))

    assert result.ok is False
    assert result.action == "reject"


def test_validate_rejects_on_sensitive_block_pattern():
    """민감 정보 실값 패턴 매칭 시 reject를 반환한다."""
    result = validate(_make_proposal(body="주민번호 900101-1234567"))

    assert result.ok is False
    assert result.action == "reject"


def test_validate_skips_on_duplicate():
    """유사도 임계 이상이면 create 대신 skip 액션으로 처리한다."""

    def lookup(_text: str):
        return _FakeMatch(source_id="existing-doc", score=0.99)

    result = validate(_make_proposal(), nearest_lookup=lookup)

    assert result.ok is True
    assert result.action == "skip"
    assert result.duplicate_of == "existing-doc"


def test_validate_creates_when_all_checks_pass():
    """모든 검사를 통과하면 create 액션을 반환한다."""
    result = validate(_make_proposal())

    assert result.ok is True
    assert result.action == "create"
    assert result.sensitivity == "normal"
