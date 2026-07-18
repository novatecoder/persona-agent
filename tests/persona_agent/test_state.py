"""상태 스키마 기본값·검증 테스트."""

from persona_agent.state import AffectState, Message, PersonaState, TurnState


def test_persona_state_default_values():
    """PersonaState 기본값이 명세대로 무명·중립 톤인지 검증한다."""
    persona = PersonaState()
    assert persona.display_name == ""
    assert persona.tone_directive == "중립적이고 담백한 말투로 답한다."


def test_persona_state_default_identity_fields_are_empty():
    """P5 확장 필드(occupation·honorific)가 온보딩 전 빈 값 디폴트인지 검증한다."""
    persona = PersonaState()
    assert persona.occupation == ""
    assert persona.honorific == ""
    assert persona.speech_style == "중립적이고 담백한 말투"


def test_persona_state_ocean_default_is_seed_neutral():
    """PersonaState.ocean 디폴트가 전부 시드 중립값 0.5인지 검증한다."""
    persona = PersonaState()
    assert persona.ocean.openness == 0.5
    assert persona.ocean.conscientiousness == 0.5
    assert persona.ocean.extraversion == 0.5
    assert persona.ocean.agreeableness == 0.5
    assert persona.ocean.neuroticism == 0.5


def test_affect_state_default_tone_hint_is_empty():
    """AffectState 기본 tone_hint가 빈 문자열인지 검증한다."""
    affect = AffectState()
    assert affect.tone_hint == ""


def test_turn_state_defaults():
    """TurnState 기본값 — route 미판정, 빈 messages/retrieved, response 빈 문자열."""
    state = TurnState(user_input="안녕")
    assert state.user_input == "안녕"
    assert state.messages == []
    assert state.route is None
    assert state.route_confidence == 0.0
    assert state.route_source is None
    assert isinstance(state.persona, PersonaState)
    assert isinstance(state.affect, AffectState)
    assert state.retrieved == []
    assert state.delegation_result is None
    assert state.response == ""


def test_turn_state_accepts_route_literal_values():
    """route 필드가 chat/retrieve/delegate/task/persona 다섯 리터럴을 허용하는지 확인한다."""
    for route in ("chat", "retrieve", "delegate", "task", "persona"):
        state = TurnState(user_input="x", route=route)
        assert state.route == route


def test_message_roles():
    """Message role이 user/assistant/system 세 값을 허용하는지 확인한다."""
    for role in ("user", "assistant", "system"):
        msg = Message(role=role, content="hello")
        assert msg.role == role
        assert msg.content == "hello"
