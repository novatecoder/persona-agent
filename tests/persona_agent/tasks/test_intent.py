"""tasks.intent — rule-first 의도 파싱(add|list|complete) + 인자 추출 테스트."""

from datetime import UTC, datetime

from persona_agent.tasks.intent import parse

_FIXED_NOW = datetime(2026, 7, 18, tzinfo=UTC)


def test_parse_add_with_colon_separator_extracts_title():
    """":" 구분자가 있으면 뒤쪽 텍스트를 제목으로 추출한다."""
    intent = parse("할일 추가해줘: 우유 사기")

    assert intent.action == "add"
    assert intent.title == "우유 사기"
    assert intent.due is None


def test_parse_add_without_colon_strips_keywords_for_title():
    """":" 없이도 add 키워드를 제거한 나머지를 제목으로 추출한다."""
    intent = parse("우유 사기 할일 추가해줘")

    assert intent.action == "add"
    assert intent.title == "우유 사기"


def test_parse_add_with_explicit_date_extracts_due():
    """명시 날짜(YYYY-MM-DD)가 있으면 due에 그대로 반영한다."""
    intent = parse("할일 추가해줘: 보고서 제출 2026-08-01")

    assert intent.action == "add"
    assert intent.due == "2026-08-01"
    assert "2026-08-01" not in (intent.title or "")


def test_parse_add_with_relative_date_resolves_using_injected_clock():
    """상대 날짜("내일")는 주입된 시계 기준으로 ISO 날짜로 해석된다."""
    intent = parse("할일 추가해줘: 병원 예약 내일", now=_FIXED_NOW)

    assert intent.action == "add"
    assert intent.due == "2026-07-19"


def test_parse_list_signal_returns_list_action():
    """목록 신호 키워드가 있으면 action=list로 판정한다."""
    intent = parse("할일 목록 보여줘")

    assert intent.action == "list"
    assert intent.title is None


def test_parse_complete_signal_extracts_target():
    """완료 신호가 있으면 나머지 텍스트를 target으로 추출한다."""
    intent = parse("우유 사기 끝냈어")

    assert intent.action == "complete"
    assert intent.target == "우유 사기"


def test_parse_complete_priority_over_add_noun_overlap():
    """완료 신호가 add 명사("할일")와 함께 있어도 complete를 우선 판정한다."""
    intent = parse("할일 다했어")

    assert intent.action == "complete"


def test_parse_no_signal_defaults_to_list():
    """의도 신호가 전혀 없으면 안전하게 list로 폴백한다."""
    intent = parse("그냥 아무 말이나 해봄")

    assert intent.action == "list"


def test_parse_query_form_with_noun_returns_list_not_add():
    """"할일이 뭐야?"처럼 질의형 발화는 add 명사가 있어도 list로 판정한다."""
    intent = parse("할일이 뭐야?")

    assert intent.action == "list"


def test_parse_query_form_tell_me_with_schedule_noun_returns_list():
    """"오늘 일정 알려줘"도 add 명사("일정")가 있지만 질의형이라 list로 판정한다."""
    intent = parse("오늘 일정 알려줘")

    assert intent.action == "list"


def test_parse_add_noun_only_without_verb_or_query_falls_back_to_list():
    """추가 동사도 질의어도 없이 add 명사만 있으면 신규 등록하지 않고 list로 폴백한다."""
    intent = parse("이번주 할일")

    assert intent.action == "list"


def test_parse_add_verb_with_schedule_noun_still_classifies_as_add():
    """추가 동사("추가해줘")가 있으면 add 명사("일정")와 함께 있어도 add로 판정한다(회귀 방지)."""
    intent = parse("일정 추가해줘: 팀 회의")

    assert intent.action == "add"
    assert intent.title == "팀 회의"
