"""task 노드 — 의도→CRUD→페르소나 톤 응답 테스트 (mock, tmp 위키)."""

import pytest

from persona_agent.config import Settings
from persona_agent.nodes.task import task_node
from persona_agent.state import TurnState
from persona_agent.tasks.store import create_task, list_open


def _settings(tmp_path) -> Settings:
    return Settings(app_mode="mock", wiki_dir=str(tmp_path))


@pytest.mark.asyncio
async def test_task_node_add_creates_open_task(tmp_path):
    """add 의도 입력이 tasks/에 open 문서를 생성하고 응답을 채운다."""
    settings = _settings(tmp_path)
    state = TurnState(user_input="할일 추가해줘: 우유 사기")

    result = await task_node(state, settings)

    open_tasks = list_open(tmp_path)
    assert len(open_tasks) == 1
    assert open_tasks[0].title == "우유 사기"
    assert result["response"]
    assert len(result["messages"]) == 2


@pytest.mark.asyncio
async def test_task_node_list_reports_open_tasks(tmp_path):
    """list 의도 입력이 현재 open task를 응답 본문에 포함한다."""
    settings = _settings(tmp_path)
    create_task(tmp_path, "우유 사기")

    state = TurnState(user_input="할일 목록 보여줘")
    result = await task_node(state, settings)

    assert "우유 사기" in result["response"]


@pytest.mark.asyncio
async def test_task_node_list_reports_no_open_tasks_when_empty(tmp_path):
    """open task가 없으면 목록 응답이 빈 상태 안내를 담는다."""
    settings = _settings(tmp_path)

    state = TurnState(user_input="할일 목록 보여줘")
    result = await task_node(state, settings)

    assert "없어요" in result["response"]


@pytest.mark.asyncio
async def test_task_node_complete_updates_status(tmp_path):
    """complete 의도 입력이 대상을 유일하게 특정하면 done으로 갱신한다."""
    settings = _settings(tmp_path)
    create_task(tmp_path, "우유 사기")

    state = TurnState(user_input="우유 사기 끝냈어")
    result = await task_node(state, settings)

    assert list_open(tmp_path) == []
    assert "완료" in result["response"]


@pytest.mark.asyncio
async def test_task_node_complete_ambiguous_target_asks_list(tmp_path):
    """완료 대상을 여러 건 매칭하면 목록을 되묻는 응답으로 처리한다(에러 아님)."""
    settings = _settings(tmp_path)
    create_task(tmp_path, "우유 사기")
    create_task(tmp_path, "우유 버리기")

    state = TurnState(user_input="우유 끝냈어")
    result = await task_node(state, settings)

    assert len(list_open(tmp_path)) == 2
    assert "헷갈려요" in result["response"]


@pytest.mark.asyncio
async def test_task_node_response_reflects_persona_tone_directive(tmp_path):
    """응답 텍스트가 persona.tone_directive를 반영하는지 확인한다."""
    settings = _settings(tmp_path)
    state = TurnState(user_input="할일 목록 보여줘")

    result = await task_node(state, settings)

    assert state.persona.tone_directive in result["response"]
