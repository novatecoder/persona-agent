"""persona.directive rule-first 파서 테스트."""

from persona_agent.persona.directive import parse


def test_display_name_directive_detected():
    """"너는 X야" 패턴이 display_name 단언으로 감지되는지 검증한다."""
    directive = parse("너는 나비야")

    assert directive is not None
    assert directive.kind == "identity"
    assert directive.display_name == "나비"


def test_explicit_name_trigger_without_suffix_detected():
    """"네 이름은 X"(접미어 없음)도 이름 단언으로 감지되는지 검증한다."""
    directive = parse("네 이름은 나비")

    assert directive is not None
    assert directive.display_name == "나비"


def test_sensitive_comparison_not_parsed_as_name():
    """"너는 진짜 사람 같아"(민감 신호·비유)는 이름 단언으로 오인하지 않는지 검증한다."""
    assert parse("너는 진짜 사람 같아") is None


def test_non_naming_statement_after_trigger_not_parsed_as_name():
    """네이밍 접미어 없는 "너는 ..." 서술문은 이름 단언이 아닌지 검증한다."""
    assert parse("너는 오늘 왜 이렇게 느려") is None


def test_honorific_directive_detected():
    """"내 이름은 X" 패턴이 사용자 호칭 단언으로 감지되는지 검증한다."""
    directive = parse("내 이름은 철수야")

    assert directive is not None
    assert directive.kind == "identity"
    assert directive.honorific == "철수"


def test_casual_speech_style_directive_detected():
    """"말 편하게" 패턴이 speech_style 단언으로 감지되는지 검증한다."""
    directive = parse("말 편하게 해줘")

    assert directive is not None
    assert directive.kind == "identity"
    assert directive.speech_style is not None
    assert directive.display_name is None


def test_casual_speech_style_directive_detected_for_friend_like_phrase():
    """"친구처럼" 패턴도 speech_style 단언(반말투)으로 감지되는지 검증한다(요구 7)."""
    directive = parse("이제부터 친구처럼 편하게 지내자")

    assert directive is not None
    assert directive.kind == "identity"
    assert directive.speech_style is not None
    assert directive.display_name is None


def test_ocean_directive_detected_only_on_explicit_request():
    """"좀 더 활발하게" 명시 요청만 OCEAN 조정 지시로 감지되는지 검증한다."""
    directive = parse("좀 더 활발하게 해줘")

    assert directive is not None
    assert directive.kind == "ocean"
    assert directive.ocean_trait == "extraversion"
    assert directive.ocean_delta == 0.2


def test_ocean_down_directive_detected():
    """하향 조정 키워드("더 차분하게")도 OCEAN 조정 지시로 감지되는지 검증한다."""
    directive = parse("더 차분하게 해줘")

    assert directive is not None
    assert directive.kind == "ocean"
    assert directive.ocean_trait == "extraversion"
    assert directive.ocean_delta == -0.2


def test_no_signal_returns_none():
    """단언 신호가 전혀 없으면 None을 반환해 오탐을 방지하는지 검증한다."""
    directive = parse("오늘 날씨 어때?")

    assert directive is None


def test_raw_text_preserved_for_source_turn():
    """감지된 directive가 원문을 raw_text로 보존하는지 검증한다 (source_turn 근거용)."""
    directive = parse("너는 나비야")

    assert directive is not None
    assert directive.raw_text == "너는 나비야"
