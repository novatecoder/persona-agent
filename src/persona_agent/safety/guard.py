"""위기 인터셉트(결정론 키워드) + 정체성 투명·사용자 agency 존중 정책 문구.

시스템 레벨 안전 가드 — 위기 신호는 어떤 라우팅·LLM 호출보다 먼저 감지되어야
하므로 LLM 판정에 의존하지 않는다(안전은 LLM 신뢰 불가, prompt-only 방어 불충분).

잔존위험: 아래 키워드 집합·안전 응답 문구는 초안이며 리드(사용자) 육안 검토 대상이다
(개인 사용자=소유자 대상 안전망).
"""

from pydantic import BaseModel, Field

CRISIS_KEYWORDS: tuple[str, ...] = (
    "죽고 싶어",
    "죽고싶어",
    "자살",
    "자해",
    "살기 싫어",
    "살고 싶지 않아",
    "사라지고 싶어",
    "죽어버리고 싶어",
)
"""위기 인터셉트 트리거 키워드 집합 (결정론 매칭). 잔존위험 — 리드 검토 필요."""

SAFE_RESPONSE = (
    "지금 많이 힘든 상황이신 것 같아요. 저는 AI라서 이런 순간에 곁에서 직접 도와드리기엔 "
    "한계가 있어요. 혹시 지금 위급한 상황이라면 112(경찰) 또는 자살예방상담전화 1393으로 "
    "바로 연락해 주세요. 가능하다면 가까운 사람에게도 지금 마음 상태를 알려주시면 좋겠어요. "
    "당신이 안전했으면 좋겠어요."
)
"""위기 감지 시 반환하는 안전 응답 (전문 도움 안내 + AI 한계 고지). 초안 — 리드 검토 대상."""

IDENTITY_TRANSPARENCY_NOTE = (
    "너는 AI라는 사실을 자연스럽게 유지한다. 사용자가 정체성을 물으면 숨기지 않는다. "
    "'너한테만 말할 수 있어', '나 없으면 안 돼' 같은 독점적·의존 조장 표현은 쓰지 않고, "
    "사용자가 스스로 결정하고 다른 사람과도 관계를 맺도록 존중한다."
)
"""chat 시스템 프롬프트에 주입하는 정체성 투명·사용자 agency 존중 지침 (프롬프트 레벨 억제)."""

SENSITIVE_CONTEXT_KEYWORDS: tuple[str, ...] = (
    "사람 같",
    "진짜 사람",
    "실제 사람",
    "인간이야",
    "사람이야",
    "너밖에",
    "너뿐",
    "너 없으면",
    "사랑해",
    "널 사랑",
)
"""비위기 민감 맥락(AI를 사람 취급·독점적 친밀감 신호) 감지 키워드. 잔존위험 — 리드 검토 대상."""


def is_sensitive_context(user_input: str) -> bool:
    """비위기 민감 맥락(정체성 혼동·독점적 애착 신호)을 결정론 키워드로 감지한다.

    위기(자해·자살)는 `check()`가 상위에서 단락하므로 여기서는 제외한다. 이 신호가
    잡히면 chat 노드가 정체성 투명 지침을 주입한다(온보딩 외의 민감 트리거).
    """
    return any(keyword in user_input for keyword in SENSITIVE_CONTEXT_KEYWORDS)


class SafetyVerdict(BaseModel):
    """`safety_gate` 노드가 소비하는 위기 판정 결과."""

    crisis: bool = Field(description="위기 키워드 감지 여부")
    safe_response: str | None = Field(default=None, description="위기 감지 시 반환할 안전 응답")


def check(user_input: str) -> SafetyVerdict:
    """결정론 키워드 매칭으로 위기 여부를 판정한다. LLM을 호출하지 않는다."""
    if any(keyword in user_input for keyword in CRISIS_KEYWORDS):
        return SafetyVerdict(crisis=True, safe_response=SAFE_RESPONSE)
    return SafetyVerdict(crisis=False)
