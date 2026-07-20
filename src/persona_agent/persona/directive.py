"""정체성 단언·OCEAN 조정 감지 — rule-first (LLM 미호출).

사용자의 직접 지시문만 반영한다(AI 추론에 의한 자동 반영은 v2 보류). 트리거 뒤
텍스트를 추출하는 방식은 `tasks.intent`(`_strip_add_keywords` 등)와 동형의 단순 문자열
연산을 쓴다 — 정규식 대신 substring 탐색 + 접미어 제거로 충분히 커버되기 때문이다.
"""

from typing import Literal

from pydantic import BaseModel, Field

DirectiveKind = Literal["identity", "ocean"]

# 페르소나 이름 지정 트리거 — (트리거, 네이밍 접미어 필수 여부, 제외 접두어).
# "너는 "·"너를 "·"너 "는 형용사·비유("너는 진짜 사람 같아")와 모호하므로 네이밍 접미어
# ("야"·"라고 불러" 등)가 실제로 붙었을 때만 이름 단언으로 인정한다. "네 이름은 "·
# "네 이름 "은 그 자체로 네이밍 의도가 명시적이라 접미어를 요구하지 않는다.
# "이름은 "은 "내 이름은 "·"제 이름은 "(사용자 자기소개, 호칭 지정)과 형태가 겹치므로
# 제외 접두어로 자기소개 문맥을 걸러낸다.
_DISPLAY_NAME_TRIGGERS: tuple[tuple[str, bool, tuple[str, ...]], ...] = (
    ("너는 ", True, ()),
    ("너를 ", True, ()),
    ("너 ", True, ()),
    ("네 이름은 ", False, ()),
    ("네 이름 ", False, ()),
    ("앞으로 ", True, ()),
    ("이름을 ", True, ()),
    ("이름은 ", True, ("내 ", "제 ")),
)
# 사용자 호칭 트리거 — 동일 규칙 ("내 이름은 "은 명시적, "나를 "·"날 "은 접미어 필수)
_HONORIFIC_TRIGGERS: tuple[tuple[str, bool, tuple[str, ...]], ...] = (
    ("내 이름은 ", False, ()),
    ("나를 ", True, ()),
    ("날 ", True, ()),
)
# 이름 추출 후 제거할 문말 조사/어미 (긴 것부터 매칭되도록 순서 유지)
_NAME_TRAILING_SUFFIXES = (
    "이라고 불러줘",
    "라고 불러줘",
    "이라고 불러",
    "라고 불러",
    "이라고 부를게",
    "라고 부를게",
    "라고 해줘",
    "라고 해",
    "으로 하자",
    "로 할게",
    "이야",
    "입니다",
    "이다",
    "라고",
    "야",
)

# 이름 후보로 인정하지 않는 의문사 등 — 접미어 제거 후에도 이름이 아닌 흔한 낱말
# ("너 뭐야" → "뭐"가 이름처럼 남는 오탐을 방지).
_NON_NAME_CANDIDATES = frozenset({"뭐", "뭔가", "무엇", "누구", "어디", "언제", "왜", "얼마"})

_CASUAL_SPEECH_KEYWORDS = ("말 편하게", "편하게 말해", "반말로", "친구처럼", "친구같이")
_POLITE_SPEECH_KEYWORDS = ("존댓말로", "높임말로")
_CASUAL_SPEECH_STYLE = "편하고 친근한 반말투"
_POLITE_SPEECH_STYLE = "정중하고 예의바른 존댓말투"

# OCEAN 조정은 사용자 명시 요청 키워드가 있을 때만 감지한다(비명시 시 시드 불변 — DoD).
_OCEAN_STEP = 0.2
_OCEAN_UP_KEYWORDS: dict[str, tuple[str, ...]] = {
    "extraversion": ("더 활발하게", "더 외향적으로", "활발하게", "외향적으로", "사교적으로"),
    "openness": ("더 개방적으로", "더 호기심 많게", "호기심 많게", "개방적으로", "모험적으로"),
    "agreeableness": ("더 다정하게", "더 상냥하게", "다정하게", "상냥하게", "친절하게"),
    "conscientiousness": (
        "더 꼼꼼하게",
        "더 성실하게",
        "더 철저하게",
        "꼼꼼하게",
        "성실하게",
        "철저하게",
    ),
    "neuroticism": ("예민하게", "불안하게"),
}
_OCEAN_DOWN_KEYWORDS: dict[str, tuple[str, ...]] = {
    "extraversion": ("더 차분하게", "더 얌전하게", "차분하게", "조용하게"),
    "neuroticism": ("더 무던하게", "더 덤덤하게", "무던하게", "덤덤하게"),
}

# OCEAN 특성 한국어명 — 직접 지정("성실성을 0.8로"·"외향성 높게") 파싱용 매핑.
_TRAIT_KOREAN_NAMES: dict[str, str] = {
    "openness": "개방성",
    "conscientiousness": "성실성",
    "extraversion": "외향성",
    "agreeableness": "우호성",
    "neuroticism": "신경성",
}


class PersonaDirective(BaseModel):
    """정체성 단언 또는 OCEAN 조정 지시 1건 (rule-first 파싱 결과)."""

    kind: DirectiveKind = Field(description="식별된 단언 유형 (identity|ocean)")
    display_name: str | None = Field(default=None, description="갱신할 페르소나 표시 이름")
    honorific: str | None = Field(default=None, description="갱신할 사용자 호칭")
    speech_style: str | None = Field(default=None, description="갱신할 말투 서술")
    ocean_trait: str | None = Field(default=None, description="조정할 OCEAN 특성 키")
    ocean_delta: float | None = Field(default=None, description="OCEAN 특성 조정폭 (+/-)")
    ocean_value: float | None = Field(
        default=None,
        description="OCEAN 특성 절대값 직접 지정 (0~1). 지정 시 ocean_delta보다 우선 적용",
    )
    raw_text: str = Field(description="단언 원문 — persona.md 갱신 시 source_turn 근거로 사용")


def _strip_trailing_suffix(text: str) -> tuple[str, bool]:
    """이름 후보 끝의 조사/어미를 제거한다. 반환은 (제거된 문자열, 제거 여부)."""
    for suffix in _NAME_TRAILING_SUFFIXES:
        if text.endswith(suffix):
            return text[: -len(suffix)].strip(), True
    return text, False


def _is_name_like(candidate: str) -> bool:
    """이름 후보가 이름다운지 검사한다 — 비어있지 않고, 내부 공백이 없고, 과도히 길지 않고,
    의문사 등 흔한 비-이름 낱말이 아님.

    "진짜 사람 같아"처럼 공백을 포함한 문장형 후보나 "뭐"("너 뭐야")처럼 접미어 제거 후
    남는 의문사를 이름 단언에서 걸러낸다(오탐 방지).
    """
    if candidate in _NON_NAME_CANDIDATES:
        return False
    return bool(candidate) and " " not in candidate and len(candidate) <= 20


def _has_excluded_prefix(text: str, idx: int, excluded_prefixes: tuple[str, ...]) -> bool:
    """트리거 발견 위치 직전 문맥이 제외 접두어(자기소개 주어 등)로 끝나는지 검사한다."""
    prefix = text[:idx]
    return any(prefix.endswith(excluded) for excluded in excluded_prefixes)


def _extract_after_trigger(
    text: str, triggers: tuple[tuple[str, bool, tuple[str, ...]], ...]
) -> str | None:
    """트리거 뒤 이름 후보를 추출한다.

    `require_suffix`가 참인 트리거("너는 " 등)는 네이밍 접미어가 실제로 제거됐을 때만
    인정한다 — "너는 진짜 사람 같아"처럼 접미어 없는 서술문을 이름 단언으로 오인하지
    않기 위함. `excluded_prefixes`가 있는 트리거("이름은 " 등)는 직전 문맥이 자기소개
    주어("내 "·"제 ")로 끝나면 건너뛰고 다음 트리거를 시도한다(호칭 지정과의 오분류
    방지). 후보는 이름다운 형태(`_is_name_like`)여야 한다. 매칭 없으면 None.
    """
    for trigger, require_suffix, excluded_prefixes in triggers:
        if trigger not in text:
            continue
        idx = text.index(trigger)
        if excluded_prefixes and _has_excluded_prefix(text, idx, excluded_prefixes):
            continue
        remainder = text[idx + len(trigger) :].strip()
        stripped, was_stripped = _strip_trailing_suffix(remainder)
        if require_suffix and not was_stripped:
            return None
        if not _is_name_like(stripped):
            return None
        return stripped
    return None


def _extract_leading_float(text: str) -> float | None:
    """문자열 선두의 숫자(예: "0.8")를 추출한다. "로" 조사가 뒤따를 때만 인정한다."""
    idx = 0
    while idx < len(text) and (text[idx].isdigit() or text[idx] == "."):
        idx += 1
    if idx == 0:
        return None
    rest = text[idx:]
    if not rest.startswith("로"):
        return None
    try:
        return float(text[:idx])
    except ValueError:
        return None


def _parse_ocean_value_directive(text: str) -> PersonaDirective | None:
    """"<특성명>을/를 <수치>로" 패턴의 OCEAN 절대값 직접 지정을 감지한다."""
    for trait, korean in _TRAIT_KOREAN_NAMES.items():
        for particle in ("을 ", "를 "):
            marker = f"{korean}{particle}"
            if marker not in text:
                continue
            remainder = text[text.index(marker) + len(marker) :].strip()
            value = _extract_leading_float(remainder)
            if value is None:
                continue
            clipped = min(1.0, max(0.0, value))
            return PersonaDirective(
                kind="ocean", ocean_trait=trait, ocean_value=clipped, raw_text=text
            )
    return None


def _parse_trait_direction_directive(text: str) -> PersonaDirective | None:
    """"<특성명>(을/를) 높게/낮게" 방향 직접 지정을 감지해 delta(±0.2)로 환산한다."""
    for trait, korean in _TRAIT_KOREAN_NAMES.items():
        high_markers = (f"{korean} 높게", f"{korean}을 높게", f"{korean}를 높게")
        low_markers = (f"{korean} 낮게", f"{korean}을 낮게", f"{korean}를 낮게")
        if any(marker in text for marker in high_markers):
            return PersonaDirective(
                kind="ocean", ocean_trait=trait, ocean_delta=_OCEAN_STEP, raw_text=text
            )
        if any(marker in text for marker in low_markers):
            return PersonaDirective(
                kind="ocean", ocean_trait=trait, ocean_delta=-_OCEAN_STEP, raw_text=text
            )
    return None


def parse(user_input: str) -> PersonaDirective | None:
    """사용자 입력을 rule-first로 분류해 `PersonaDirective`를 산출한다.

    우선순위: 페르소나 이름 지정 → 말투 조정 → 사용자 호칭 지정 →
    OCEAN 절대값 직접 지정 → OCEAN 방향 직접 지정 → OCEAN 일반 표현 조정.
    아무 신호도 없으면 None(정체성 단언 아님 — 반영하지 않음, 오탐 방지).
    """
    display_name = _extract_after_trigger(user_input, _DISPLAY_NAME_TRIGGERS)
    if display_name:
        return PersonaDirective(kind="identity", display_name=display_name, raw_text=user_input)

    if any(kw in user_input for kw in _CASUAL_SPEECH_KEYWORDS):
        return PersonaDirective(
            kind="identity", speech_style=_CASUAL_SPEECH_STYLE, raw_text=user_input
        )
    if any(kw in user_input for kw in _POLITE_SPEECH_KEYWORDS):
        return PersonaDirective(
            kind="identity", speech_style=_POLITE_SPEECH_STYLE, raw_text=user_input
        )

    honorific = _extract_after_trigger(user_input, _HONORIFIC_TRIGGERS)
    if honorific:
        return PersonaDirective(kind="identity", honorific=honorific, raw_text=user_input)

    ocean_value_directive = _parse_ocean_value_directive(user_input)
    if ocean_value_directive is not None:
        return ocean_value_directive

    ocean_direction_directive = _parse_trait_direction_directive(user_input)
    if ocean_direction_directive is not None:
        return ocean_direction_directive

    for trait, keywords in _OCEAN_UP_KEYWORDS.items():
        if any(kw in user_input for kw in keywords):
            return PersonaDirective(
                kind="ocean", ocean_trait=trait, ocean_delta=_OCEAN_STEP, raw_text=user_input
            )
    for trait, keywords in _OCEAN_DOWN_KEYWORDS.items():
        if any(kw in user_input for kw in keywords):
            return PersonaDirective(
                kind="ocean", ocean_trait=trait, ocean_delta=-_OCEAN_STEP, raw_text=user_input
            )

    return None
