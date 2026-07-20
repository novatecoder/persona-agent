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


def test_terse_name_trigger_detected():
    """"너 X야"(축약형) 패턴이 display_name 단언으로 감지되는지 검증한다."""
    directive = parse("너 나비야")

    assert directive is not None
    assert directive.kind == "identity"
    assert directive.display_name == "나비"


def test_terse_name_trigger_question_not_parsed_as_name():
    """"너 뭐야"(의문문)가 접미어 제거 후 남는 의문사를 이름으로 오인하지 않는지 검증한다."""
    assert parse("너 뭐야") is None


def test_bare_name_is_directive_detected():
    """"이름은 X야"(주어 생략, 자기소개 아님)가 display_name 단언으로 감지되는지 검증한다."""
    directive = parse("이름은 나비야")

    assert directive is not None
    assert directive.kind == "identity"
    assert directive.display_name == "나비"


def test_bare_name_is_directive_excludes_self_introduction():
    """"내 이름은 X야"(자기소개)는 여전히 호칭 단언으로만 처리되는지 검증한다 (회귀)."""
    directive = parse("내 이름은 철수야")

    assert directive is not None
    assert directive.kind == "identity"
    assert directive.display_name is None
    assert directive.honorific == "철수"


def test_name_assignment_with_to_suffix_detected():
    """"이름을 X로 할게" 패턴이 display_name 단언으로 감지되는지 검증한다."""
    directive = parse("이름을 나비로 할게")

    assert directive is not None
    assert directive.display_name == "나비"


def test_name_assignment_with_rago_suffix_detected():
    """"이름을 X라고" 패턴이 display_name 단언으로 감지되는지 검증한다."""
    directive = parse("이름을 나비라고")

    assert directive is not None
    assert directive.display_name == "나비"


def test_from_now_on_naming_with_call_suffix_detected():
    """"앞으로 X라고 부를게" 패턴이 display_name 단언으로 감지되는지 검증한다."""
    directive = parse("앞으로 나비라고 부를게")

    assert directive is not None
    assert directive.display_name == "나비"


def test_from_now_on_naming_terse_detected():
    """"앞으로 X야" 패턴이 display_name 단언으로 감지되는지 검증한다."""
    directive = parse("앞으로 나비야")

    assert directive is not None
    assert directive.display_name == "나비"


def test_your_name_without_particle_detected():
    """"네 이름 X야"(조사 "은" 없음) 패턴이 display_name 단언으로 감지되는지 검증한다."""
    directive = parse("네 이름 나비야")

    assert directive is not None
    assert directive.display_name == "나비"


def test_ocean_general_expression_conscientiousness_detected():
    """"철저하게" 같은 일반 표현도 성실성 상향 조정으로 감지되는지 검증한다."""
    directive = parse("이제부터 좀 더 철저하게 해줘")

    assert directive is not None
    assert directive.kind == "ocean"
    assert directive.ocean_trait == "conscientiousness"
    assert directive.ocean_delta == 0.2


def test_ocean_general_expression_neuroticism_up_detected():
    """"예민하게" 표현이 신경성 상향 조정으로 감지되는지 검증한다."""
    directive = parse("좀 더 예민하게 반응해줘")

    assert directive is not None
    assert directive.ocean_trait == "neuroticism"
    assert directive.ocean_delta == 0.2


def test_ocean_direct_value_directive_detected():
    """"<특성명>을 <수치>로" 패턴이 OCEAN 절대값 직접 지정으로 감지되는지 검증한다."""
    directive = parse("성실성을 0.8로 해줘")

    assert directive is not None
    assert directive.kind == "ocean"
    assert directive.ocean_trait == "conscientiousness"
    assert directive.ocean_value == 0.8
    assert directive.ocean_delta is None


def test_ocean_direct_value_directive_clips_to_upper_bound():
    """OCEAN 절대값 직접 지정이 1.0을 넘으면 클리핑되는지 검증한다."""
    directive = parse("외향성을 1.5로 맞춰줘")

    assert directive is not None
    assert directive.ocean_value == 1.0


def test_ocean_direction_high_directive_detected():
    """"<특성명> 높게" 방향 직접 지정이 상향 delta로 환산되는지 검증한다."""
    directive = parse("외향성 높게 해줘")

    assert directive is not None
    assert directive.kind == "ocean"
    assert directive.ocean_trait == "extraversion"
    assert directive.ocean_delta == 0.2
    assert directive.ocean_value is None


def test_second_person_full_name_trigger_detected():
    """"너 이름은 X야" 패턴이 display_name 단언으로 감지되는지 검증한다 (P8-A1 정교화)."""
    directive = parse("너 이름은 지아야")

    assert directive is not None
    assert directive.kind == "identity"
    assert directive.display_name == "지아"


def test_polite_second_person_name_trigger_detected():
    """"당신 이름은 X야" 패턴이 display_name 단언으로 감지되는지 검증한다."""
    directive = parse("당신 이름은 나비야")

    assert directive is not None
    assert directive.kind == "identity"
    assert directive.display_name == "나비"


def test_casual_second_person_name_trigger_still_detected():
    """"네 이름은 X야"(축약 2인칭) 패턴이 여전히 display_name 단언으로 감지되는지 검증한다."""
    directive = parse("네 이름은 루나야")

    assert directive is not None
    assert directive.kind == "identity"
    assert directive.display_name == "루나"


def test_sibling_name_mention_not_parsed_as_directive():
    """"내 동생 이름은 X야"(제3자 지칭)가 directive로 오인되지 않는지 검증한다."""
    assert parse("내 동생 이름은 민수야") is None


def test_friend_name_mention_not_parsed_as_directive():
    """"내 친구 이름은 X야"(제3자 지칭)가 directive로 오인되지 않는지 검증한다."""
    assert parse("내 친구 이름은 철수야") is None


def test_bare_third_party_name_mention_not_parsed_as_directive():
    """"동생 이름은 X야"(주어 있는 제3자 지칭)가 directive로 오인되지 않는지 검증한다."""
    assert parse("동생 이름은 민수야") is None


def test_ocean_direction_low_directive_detected():
    """"<특성명> 낮게" 방향 직접 지정이 하향 delta로 환산되는지 검증한다."""
    directive = parse("외향성 낮게 해줘")

    assert directive is not None
    assert directive.ocean_trait == "extraversion"
    assert directive.ocean_delta == -0.2
