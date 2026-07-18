"""llm.py mock 경로 테스트."""

import pytest

from persona_agent.config import Settings
from persona_agent.llm import chat
from persona_agent.state import Message


@pytest.mark.asyncio
async def test_mock_chat_returns_deterministic_response():
    """mock 모드에서 동일 입력이면 동일 출력을 반환하는지 검증한다(결정성 게이트)."""
    settings = Settings(app_mode="mock")
    messages = [Message(role="user", content="안녕하세요")]

    first = await chat(messages, settings)
    second = await chat(messages, settings)

    assert first == second
    assert "안녕하세요" in first


@pytest.mark.asyncio
async def test_mock_chat_reflects_last_user_message():
    """mock 응답이 마지막 사용자 메시지를 반영하는지 확인한다."""
    settings = Settings(app_mode="mock")
    messages = [
        Message(role="system", content="시스템 지시"),
        Message(role="user", content="첫 질문"),
        Message(role="assistant", content="첫 답변"),
        Message(role="user", content="두번째 질문"),
    ]

    response = await chat(messages, settings)

    assert "두번째 질문" in response
    assert "첫 질문" not in response
