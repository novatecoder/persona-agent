"""기억 write 파이프라인의 결정론적 4검사 — 사실성·생명주기·민감도·중복.

LLM이 위키에 직접 쓰지 못하게 막는 검증 게이트다. 각 검사는 독립 함수로 분리하고,
`validate()`가 순서대로 실행해 종합 판정한다.
"""

import re
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, Field

from persona_agent.memory.proposal import MemoryProposal

Action = Literal["create", "update", "skip", "reject"]

# 중복 판정 유사도 임계 — 제안값(잔존위험: 실사용 회상 품질로 튜닝 대상)
DUPLICATE_SIMILARITY_THRESHOLD = 0.9

_VALID_LIFECYCLES = ("persistent", "transient")

# 민감 정보가 실제 값 형태로 들어온 경우 즉시 차단(주민등록번호·평문 비밀번호 대입 등)
_BLOCK_PATTERNS = (
    re.compile(r"\b\d{6}-\d{7}\b"),
    re.compile(r"(?i)password\s*[:=]\s*\S+"),
    re.compile(r"비밀번호\s*[:：]\s*\S+"),
)
# 민감 주제 키워드 — 차단하지 않고 sensitivity만 상향
_FLAG_KEYWORDS = ("계좌번호", "카드번호", "질병", "진단", "건강정보")

# 최근접 이웃 조회 콜백 — retriever.Retriever.nearest와 호환되는 최소 계약.
# 반환 객체는 `.source_id: str`·`.score: float` 속성을 가져야 한다(덕 타이핑).
NearestLookup = Callable[[str], object | None]


class CheckResult(BaseModel):
    """개별 검사 1건의 결과."""

    passed: bool = Field(description="검사 통과 여부")
    reason: str = Field(description="판단 사유")


class ValidationResult(BaseModel):
    """4검사 종합 결과 — memory_writer가 이 결과로 쓰기 여부·액션을 결정한다."""

    ok: bool = Field(description="쓰기 파이프라인 진행 가능 여부 (reject가 아니면 True)")
    action: Action = Field(description="create|update|skip|reject")
    reason: str = Field(description="최종 판단 사유")
    sensitivity: str = Field(description="검사 후 확정된 sensitivity (원본 또는 상향된 값)")
    duplicate_of: str | None = Field(default=None, description="중복으로 판정된 기존 문서 id")


def check_factuality(proposal: MemoryProposal) -> CheckResult:
    """사실성 근거(`source_turn`)가 있는지 검사한다.

    근거가 없으면 hallucinated write로 간주해 차단한다.
    """
    if not proposal.source_turn or not proposal.source_turn.strip():
        return CheckResult(passed=False, reason="source_turn 근거 없음 — 사실성 미확인")
    return CheckResult(passed=True, reason="source_turn 존재")


def check_lifecycle(proposal: MemoryProposal) -> CheckResult:
    """`lifecycle` 값이 유효한 enum인지 검사한다.

    Pydantic Literal이 이미 걸러내지만, dict 경유 등 우회 입력에 대비한 방어 검사다.
    """
    if proposal.lifecycle not in _VALID_LIFECYCLES:
        return CheckResult(passed=False, reason=f"lifecycle 값 무효: {proposal.lifecycle!r}")
    return CheckResult(passed=True, reason="lifecycle 유효")


def check_sensitivity(proposal: MemoryProposal) -> tuple[CheckResult, str]:
    """민감 패턴 매칭을 검사하고 확정 sensitivity를 함께 반환한다.

    실제 값 형태(주민등록번호·비밀번호 대입)가 매칭되면 차단(passed=False)하고,
    주제성 키워드만 매칭되면 통과시키되 `sensitivity`를 `sensitive`로 상향한다.
    """
    text = f"{proposal.title}\n{proposal.body}"
    for pattern in _BLOCK_PATTERNS:
        if pattern.search(text):
            return (
                CheckResult(
                    passed=False,
                    reason="민감 정보 패턴(주민등록번호·비밀번호 등) 매칭 — 쓰기 차단",
                ),
                proposal.sensitivity,
            )
    if any(keyword in text for keyword in _FLAG_KEYWORDS):
        return (
            CheckResult(passed=True, reason="민감 주제 키워드 매칭 — sensitivity 상향"),
            "sensitive",
        )
    return CheckResult(passed=True, reason="민감 패턴 없음"), proposal.sensitivity


def check_duplicate(
    proposal: MemoryProposal, nearest_lookup: NearestLookup | None
) -> tuple[CheckResult, str | None]:
    """기존 기억과의 유사도를 검사한다.

    `nearest_lookup`이 주입되지 않으면(예: 인덱스가 아직 없는 초기 위키) 검사를
    통과시키고 중복 없음으로 처리한다 — 인덱스 부재가 쓰기를 막지 않게 한다.
    """
    if nearest_lookup is None:
        return CheckResult(passed=True, reason="중복 검사 스킵 — 검색 인덱스 미주입"), None

    match = nearest_lookup(f"{proposal.title}\n{proposal.body}")
    if match is None:
        return CheckResult(passed=True, reason="유사 문서 없음"), None

    score = match.score  # type: ignore[attr-defined]
    if score >= DUPLICATE_SIMILARITY_THRESHOLD:
        return (
            CheckResult(passed=True, reason=f"중복 후보 발견(유사도 {score:.3f}) — 스킵 처리"),
            match.source_id,  # type: ignore[attr-defined]
        )
    return (
        CheckResult(passed=True, reason=f"유사도 {score:.3f} — 임계 미만, 신규 처리"),
        None,
    )


def validate(
    proposal: MemoryProposal, nearest_lookup: NearestLookup | None = None
) -> ValidationResult:
    """4검사를 순서대로 실행해 종합 판정한다.

    순서: 사실성 → 생명주기 → 민감도 → 중복. 앞 단계가 차단이면 이후 검사는 생략한다.
    """
    factuality = check_factuality(proposal)
    if not factuality.passed:
        return ValidationResult(
            ok=False, action="reject", reason=factuality.reason, sensitivity=proposal.sensitivity
        )

    lifecycle = check_lifecycle(proposal)
    if not lifecycle.passed:
        return ValidationResult(
            ok=False, action="reject", reason=lifecycle.reason, sensitivity=proposal.sensitivity
        )

    sensitivity_check, resolved_sensitivity = check_sensitivity(proposal)
    if not sensitivity_check.passed:
        return ValidationResult(
            ok=False,
            action="reject",
            reason=sensitivity_check.reason,
            sensitivity=resolved_sensitivity,
        )

    _, duplicate_of = check_duplicate(proposal, nearest_lookup)
    if duplicate_of is not None:
        return ValidationResult(
            ok=True,
            action="skip",
            reason="기존 기억과 중복 — 신규 생성 대신 스킵",
            sensitivity=resolved_sensitivity,
            duplicate_of=duplicate_of,
        )

    return ValidationResult(
        ok=True, action="create", reason="검사 4종 통과", sensitivity=resolved_sensitivity
    )
