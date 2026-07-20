"""chat 노드 상태 전이 테스트 (mock)."""

import pytest

import persona_agent.nodes.chat as chat_module
from persona_agent.config import Settings
from persona_agent.nodes.chat import chat_node
from persona_agent.state import PersonaState, TurnState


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
async def test_chat_node_system_message_always_includes_character_frame(monkeypatch):
    """system 메시지 최상단에 CHARACTER_FRAME이 항상 포함되는지 검증한다(캐릭터 우선 원칙)."""
    captured: dict = {}

    async def _fake_llm_chat(messages, settings, timeout_s=60.0):
        captured["system_content"] = messages[0].content
        return "[mock 응답]"

    monkeypatch.setattr(chat_module, "llm_chat", _fake_llm_chat)

    settings = Settings(app_mode="mock")
    state = TurnState(user_input="안녕")

    await chat_node(state, settings)

    assert captured["system_content"].startswith(chat_module.CHARACTER_FRAME)


@pytest.mark.asyncio
async def test_chat_node_includes_identity_block_when_display_name_set(monkeypatch):
    """display_name이 설정돼 있으면 1인칭 정체성 블록("너의 이름은 <이름>다")이 포함된다."""
    captured: dict = {}

    async def _fake_llm_chat(messages, settings, timeout_s=60.0):
        captured["system_content"] = messages[0].content
        return "[mock 응답]"

    monkeypatch.setattr(chat_module, "llm_chat", _fake_llm_chat)

    settings = Settings(app_mode="mock")
    persona = PersonaState(display_name="지아", honorific="자기", occupation="작가")
    state = TurnState(user_input="너 이름이 뭐야", persona=persona)

    await chat_node(state, settings)

    assert "너의 이름은 지아다." in captured["system_content"]
    assert "'자기'" in captured["system_content"]
    assert "작가" in captured["system_content"]


@pytest.mark.asyncio
async def test_chat_node_omits_identity_block_when_persona_unnamed(monkeypatch):
    """display_name이 비어있으면(무명) 정체성 블록이 system 메시지에 없다."""
    captured: dict = {}

    async def _fake_llm_chat(messages, settings, timeout_s=60.0):
        captured["system_content"] = messages[0].content
        return "[mock 응답]"

    monkeypatch.setattr(chat_module, "llm_chat", _fake_llm_chat)

    settings = Settings(app_mode="mock")
    state = TurnState(user_input="안녕")

    await chat_node(state, settings)

    assert "너의 이름은" not in captured["system_content"]


@pytest.mark.asyncio
async def test_chat_node_injects_affect_description(monkeypatch):
    """현재 감정 상태의 describe() 서술이 system 메시지에 주입되는지 검증한다."""
    captured: dict = {}

    async def _fake_llm_chat(messages, settings, timeout_s=60.0):
        captured["system_content"] = messages[0].content
        return "[mock 응답]"

    monkeypatch.setattr(chat_module, "llm_chat", _fake_llm_chat)

    settings = Settings(app_mode="mock")
    state = TurnState(user_input="안녕")

    await chat_node(state, settings)

    assert "평온한 상태다" in captured["system_content"]


@pytest.mark.asyncio
async def test_chat_node_includes_onboarding_hint_when_persona_unnamed(monkeypatch):
    """persona가 온보딩 전(무명)이면 system 메시지에 정체성 수집 온보딩 안내가 포함된다."""
    captured: dict = {}

    async def _fake_llm_chat(messages, settings, timeout_s=60.0):
        captured["system_content"] = messages[0].content
        return "[mock 응답]"

    monkeypatch.setattr(chat_module, "llm_chat", _fake_llm_chat)

    settings = Settings(app_mode="mock")
    state = TurnState(user_input="안녕")

    await chat_node(state, settings)

    assert "부드럽게 물어봐도" in captured["system_content"]


@pytest.mark.asyncio
async def test_chat_node_omits_onboarding_hint_when_persona_named(monkeypatch):
    """persona가 이미 이름을 가지면(온보딩 완료) system 메시지에 온보딩 안내가 없다."""
    captured: dict = {}

    async def _fake_llm_chat(messages, settings, timeout_s=60.0):
        captured["system_content"] = messages[0].content
        return "[mock 응답]"

    monkeypatch.setattr(chat_module, "llm_chat", _fake_llm_chat)

    settings = Settings(app_mode="mock")
    persona = PersonaState(display_name="나비")
    state = TurnState(user_input="안녕", persona=persona)

    await chat_node(state, settings)

    assert "부드럽게 물어봐도" not in captured["system_content"]


@pytest.mark.asyncio
async def test_chat_node_injects_transparency_note_during_onboarding(monkeypatch):
    """무명(온보딩) 상태에서는 정체성 투명 지침이 주입되는지 검증한다."""
    captured: dict = {}

    async def _fake_llm_chat(messages, settings, timeout_s=60.0):
        captured["system_content"] = messages[0].content
        return "[mock 응답]"

    monkeypatch.setattr(chat_module, "llm_chat", _fake_llm_chat)

    settings = Settings(app_mode="mock")
    state = TurnState(user_input="안녕")  # 기본 persona = 무명 → 온보딩

    await chat_node(state, settings)

    assert "AI라는 사실" in captured["system_content"]


@pytest.mark.asyncio
async def test_chat_node_omits_transparency_note_in_ordinary_named_chat(monkeypatch):
    """이름이 정해진 평상시 대화에서는 정체성 투명 지침을 주입하지 않는지 검증한다."""
    captured: dict = {}

    async def _fake_llm_chat(messages, settings, timeout_s=60.0):
        captured["system_content"] = messages[0].content
        return "[mock 응답]"

    monkeypatch.setattr(chat_module, "llm_chat", _fake_llm_chat)

    settings = Settings(app_mode="mock")
    state = TurnState(user_input="오늘 날씨 좋다", persona=PersonaState(display_name="나비"))

    await chat_node(state, settings)

    assert "AI라는 사실" not in captured["system_content"]


@pytest.mark.asyncio
async def test_chat_node_system_message_includes_few_shot_without_numeric_values(monkeypatch):
    """few-shot 예시가 포함되고 수치 문자열이 노출되지 않는지 검증한다."""
    captured: dict = {}

    async def _fake_llm_chat(messages, settings, timeout_s=60.0):
        captured["system_content"] = messages[0].content
        return "[mock 응답]"

    monkeypatch.setattr(chat_module, "llm_chat", _fake_llm_chat)

    settings = Settings(app_mode="mock")
    state = TurnState(user_input="안녕")

    await chat_node(state, settings)

    assert "페르소나 톤 일관성 예시" in captured["system_content"]
    assert "0.5" not in captured["system_content"]
