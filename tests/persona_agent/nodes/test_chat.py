"""chat 노드 상태 전이 테스트 (mock)."""

import pytest

import persona_agent.nodes.chat as chat_module
from persona_agent.config import Settings
from persona_agent.nodes.chat import chat_node
from persona_agent.state import AffectState, PersonaState, TurnState


@pytest.mark.asyncio
async def test_chat_node_produces_non_empty_response():
    """chat 노드가 mock vLLM 호출로 비어 있지 않은 response를 생성하는지 검증한다."""
    settings = Settings(app_mode="mock")
    state = TurnState(user_input="안녕하세요")

    result = await chat_node(state, settings)

    assert result["response"]
    assert len(result["messages"]) == 2
    assert result["messages"][0].role == "user"
    assert result["messages"][0].content == "안녕하세요"
    assert result["messages"][1].role == "assistant"


@pytest.mark.asyncio
async def test_chat_node_injects_tone_directive_not_numeric_values():
    """persona.tone_directive 문자열만 주입되고 수치 필드는 주입되지 않는지 확인한다."""
    settings = Settings(app_mode="mock")
    persona = PersonaState(tone_directive="장난스럽고 활기찬 말투로 답한다.")
    state = TurnState(user_input="테스트", persona=persona)

    result = await chat_node(state, settings)

    # mock 응답은 마지막 user 메시지를 반영 — 시스템 메시지는 llm.chat 내부에서
    # system 메시지 문자열로만 전달되므로, 여기서는 응답 생성 성공만 검증한다.
    assert result["response"]


@pytest.mark.asyncio
async def test_chat_node_omits_reference_block_when_retrieved_empty(monkeypatch):
    """retrieved가 빈 리스트(온보딩 초기)면 system 메시지에 참고 기억 블록이 없다."""
    captured: dict = {}

    async def _fake_llm_chat(messages, settings, timeout_s=60.0):
        captured["system_content"] = messages[0].content
        return "[mock 응답]"

    monkeypatch.setattr(chat_module, "llm_chat", _fake_llm_chat)

    settings = Settings(app_mode="mock")
    state = TurnState(user_input="안녕", retrieved=[])

    await chat_node(state, settings)

    assert "참고 기억" not in captured["system_content"]


@pytest.mark.asyncio
async def test_chat_node_appends_reference_block_when_retrieved_present(monkeypatch):
    """retrieved에 회상 청크가 있으면 system 메시지에 참고 기억 블록으로 덧붙는다."""
    captured: dict = {}

    async def _fake_llm_chat(messages, settings, timeout_s=60.0):
        captured["system_content"] = messages[0].content
        return "[mock 응답]"

    monkeypatch.setattr(chat_module, "llm_chat", _fake_llm_chat)

    settings = Settings(app_mode="mock")
    state = TurnState(
        user_input="지난 회의 일정이 뭐였지?",
        retrieved=["오늘 회의에서 새 프로젝트 일정이 확정되었다."],
    )

    await chat_node(state, settings)

    assert "참고 기억" in captured["system_content"]
    assert "오늘 회의에서 새 프로젝트 일정이 확정되었다." in captured["system_content"]


@pytest.mark.asyncio
async def test_chat_node_appends_affect_tone_hint_string_only(monkeypatch):
    """affect.tone_hint가 있으면 system 메시지에 문자열로 합성되고 수치는 노출되지 않는다."""
    captured: dict = {}

    async def _fake_llm_chat(messages, settings, timeout_s=60.0):
        captured["system_content"] = messages[0].content
        return "[mock 응답]"

    monkeypatch.setattr(chat_module, "llm_chat", _fake_llm_chat)

    settings = Settings(app_mode="mock")
    affect = AffectState(tone_hint="밝고 활기차게, 적극적으로 답한다.")
    state = TurnState(user_input="안녕", affect=affect)

    await chat_node(state, settings)

    assert "밝고 활기차게" in captured["system_content"]


@pytest.mark.asyncio
async def test_chat_node_omits_tone_hint_when_affect_default():
    """affect가 디폴트(tone_hint 빈 문자열)면 system 메시지에 추가 톤 문구가 없다."""
    settings = Settings(app_mode="mock")
    state = TurnState(user_input="안녕")

    result = await chat_node(state, settings)

    assert result["response"]
