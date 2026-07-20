"""task 의도 파서 — rule-first 키워드 분류(add|list|complete) + 인자(제목·기한·대상) 추출.

EXAONE 7.8B가 tool calling을 지원하지 않아(실측 확인됨) LLM 함수호출 대신 rule 기반으로
의도를 분류한다. 라우터(`router.py`)가 route=`task`로 보낼지 판정하는 신호 키워드도
여기서 노출(`TASK_SIGNAL_KEYWORDS`)해 라우터·파서가 같은 키워드 정본을 공유한다.
"""

import re
from datetime import UTC, datetime, timedelta
from typing import Literal

from pydantic import BaseModel, Field

Action = Literal["add", "list", "complete"]

# 완료 신호는 "할일 추가해줘" 류와 동시 매칭될 일이 거의 없어 최우선 판정
COMPLETE_KEYWORDS = ("끝냈어", "끝남", "완료했어", "완료해줘", "마쳤어", "다했어")
LIST_KEYWORDS = (
    "목록",
    "뭐 있어",
    "뭐있어",
    "리스트",
    "뭐야",
    "뭐니",
    "알려줘",
    "보여줘",
    "확인",
)
ADD_KEYWORDS = ("추가해줘", "추가해", "추가할", "등록해줘", "등록해")
_ADD_NOUN_KEYWORDS = ("할일", "일정")

# router.py가 재사용하는 task 라우팅 신호 키워드 정본
TASK_SIGNAL_KEYWORDS = COMPLETE_KEYWORDS + LIST_KEYWORDS + ADD_KEYWORDS + _ADD_NOUN_KEYWORDS

_EXPLICIT_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_RELATIVE_DAY_OFFSETS: dict[str, int] = {"오늘": 0, "내일": 1, "모레": 2}


class TaskIntent(BaseModel):
    """task 노드가 소비하는 파싱된 의도."""

    action: Action = Field(description="add|list|complete 중 판정된 액션")
    title: str | None = Field(default=None, description="add 액션의 할일 제목")
    due: str | None = Field(
        default=None, description="add 액션의 기한 (ISO 8601 날짜, 인식 실패 시 None)"
    )
    target: str | None = Field(default=None, description="complete 액션의 완료 대상 텍스트")


def _classify_action(text: str) -> Action | None:
    """키워드 매칭으로 add|list|complete 액션을 판정한다. 신호가 전혀 없으면 None.

    우선순위는 complete > list > add.
    - "할일 다했어"처럼 완료 신호와 add 명사("할일")가 함께 등장할 수 있어 완료
      판정을 우선한다.
    - add는 실제 추가 동사(`ADD_KEYWORDS` — "추가해줘"·"등록해" 등)가 있을 때만
      판정한다. "할일"·"일정" 같은 명사가 단독으로 있는 것만으로는 add로 보지
      않는다 — "할일이 뭐야?"·"오늘 일정 확인해줘" 같은 질의를 신규 등록으로
      오판하는 것을 막기 위함. 질의형 키워드(`LIST_KEYWORDS`)가 add 명사보다
      먼저 매칭되므로 list가 우선 판정되고, 질의형도 추가 동사도 없이 명사만
      있으면 이 함수는 None을 반환해 호출부(`parse`)의 list 폴백으로 이어진다.
    """
    if any(kw in text for kw in COMPLETE_KEYWORDS):
        return "complete"
    if any(kw in text for kw in LIST_KEYWORDS):
        return "list"
    if any(kw in text for kw in ADD_KEYWORDS):
        return "add"
    return None


def _extract_due(text: str, now: datetime) -> tuple[str, str | None]:
    """텍스트에서 명시(YYYY-MM-DD)/상대(오늘·내일·모레) 날짜를 찾아 제거된 텍스트와
    ISO 날짜(또는 인식 실패 시 None)를 반환한다. 명시 날짜를 상대 표현보다 우선한다.
    """
    explicit = _EXPLICIT_DATE_RE.search(text)
    if explicit:
        due = explicit.group(0)
        remaining = (text[: explicit.start()] + text[explicit.end() :]).strip()
        return remaining, due
    for word, offset in _RELATIVE_DAY_OFFSETS.items():
        if word in text:
            due_date = (now + timedelta(days=offset)).date().isoformat()
            remaining = text.replace(word, "").strip()
            return remaining, due_date
    return text, None


def _strip_add_keywords(text: str) -> str:
    """add 판정에 쓰인 키워드·명사를 제거해 제목 후보 텍스트를 만든다."""
    stripped = text
    for kw in ADD_KEYWORDS + _ADD_NOUN_KEYWORDS:
        stripped = stripped.replace(kw, "")
    return stripped.strip(" :,")


def _parse_add(text: str, now: datetime) -> tuple[str | None, str | None]:
    """add 액션의 제목·기한을 추출한다.

    ":" 구분자가 있으면("할일 추가해줘: 우유 사기") 뒤쪽을 제목으로 우선 채택하고,
    없으면 add 키워드를 제거한 나머지를 제목으로 쓴다.
    """
    remaining, due = _extract_due(text, now)
    if ":" in remaining:
        _, _, after_colon = remaining.partition(":")
        title = after_colon.strip()
    else:
        title = _strip_add_keywords(remaining)
    return (title or None), due


def _parse_complete(text: str) -> str | None:
    """complete 액션의 대상 텍스트를 완료 키워드 제거로 추출한다. 남는 게 없으면 None."""
    stripped = text
    for kw in COMPLETE_KEYWORDS:
        stripped = stripped.replace(kw, "")
    stripped = stripped.strip(" :,")
    return stripped or None


def parse(user_input: str, now: datetime | None = None) -> TaskIntent:
    """사용자 입력을 rule-first로 분류해 `TaskIntent`를 산출한다.

    액션 신호가 전혀 없으면(라우터가 오판해 task로 보낸 방어적 경우) 안전하게
    `list`로 폴백한다. `now`는 상대 날짜 해석용 시계 주입 포인트(테스트 결정성).
    """
    resolved_now = now or datetime.now(tz=UTC)
    action = _classify_action(user_input) or "list"

    if action == "add":
        title, due = _parse_add(user_input, resolved_now)
        return TaskIntent(action="add", title=title, due=due)
    if action == "complete":
        target = _parse_complete(user_input)
        return TaskIntent(action="complete", target=target)
    return TaskIntent(action="list")
