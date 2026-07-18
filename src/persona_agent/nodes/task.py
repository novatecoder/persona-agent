"""task 노드 — 의도 파싱 → task CRUD → 페르소나·감정 리드인 응답 구성.

파일·로컬 git만 다루고 LLM·pi를 호출하지 않으므로 APP_MODE 무관하게 항상
결정론적으로 완주한다. 기억(memory/) 네임스페이스는 건드리지 않는다(네임스페이스 격리).
"""

from persona_agent.config import Settings
from persona_agent.state import Message, TurnState
from persona_agent.tasks import intent as task_intent
from persona_agent.tasks import store as task_store

# VA(valence-arousal) 사분면 → 짧은 페르소나 리드인 구절. chat 노드의 system 프롬프트
# 톤 지시문("...답한다.")과 달리, 사용자에게 그대로 노출되는 짧은 구절만 쓴다(P4에서
# 발견된 톤 누수 수정 — 지시문 원문 문장이 응답에 섞이지 않게 한다).
_QUADRANT_LEAD_IN: dict[tuple[bool, bool], str] = {
    (True, True): "신난 마음으로 알려드릴게요,",
    (True, False): "차분히 다정하게 말씀드릴게요,",
    (False, True): "조심스럽지만 솔직하게 말씀드릴게요,",
    (False, False): "담담히 전해드릴게요,",
}


def _lead_in(state: TurnState) -> str:
    """`affect.emotion.vad`의 VA 사분면에 대응하는 짧은 리드인 구절을 반환한다."""
    valence_positive = state.affect.emotion.vad.valence >= 0
    arousal_positive = state.affect.emotion.vad.arousal >= 0
    return _QUADRANT_LEAD_IN[(valence_positive, arousal_positive)]


def _format_task_line(doc: task_store.TaskDocument) -> str:
    """task 1건을 목록 표시용 한 줄로 포맷한다."""
    due_part = f" (기한: {doc.due})" if doc.due else ""
    return f"- {doc.title}{due_part}"


def _handle_add(state: TurnState, settings: Settings, parsed: task_intent.TaskIntent) -> str:
    """add 의도를 처리해 task를 생성하고 응답 본문을 만든다."""
    title = parsed.title or state.user_input
    doc = task_store.create_task(settings.wiki_dir, title, due=parsed.due)
    due_part = f" (기한: {doc.due})" if doc.due else ""
    return f"'{doc.title}' 할일을 추가했어요{due_part}."


def _handle_list(settings: Settings) -> str:
    """list 의도를 처리해 open task 목록 응답 본문을 만든다."""
    open_tasks = task_store.list_open(settings.wiki_dir)
    if not open_tasks:
        return "현재 남은 할일이 없어요."
    lines = "\n".join(_format_task_line(doc) for doc in open_tasks)
    return f"현재 할일 목록이에요.\n{lines}"


def _handle_complete(settings: Settings, parsed: task_intent.TaskIntent) -> str:
    """complete 의도를 처리한다. 대상이 모호하면(0건·2건 이상) 목록으로 되묻는다."""
    target = parsed.target
    matches = task_store.find_by_title(settings.wiki_dir, target) if target else []

    if target and len(matches) == 1:
        doc = task_store.complete_task(settings.wiki_dir, matches[0].id)
        return f"'{doc.title}' 할일을 완료 처리했어요."

    if target and len(matches) > 1:
        lines = "\n".join(_format_task_line(doc) for doc in matches)
        return f"어떤 할일인지 헷갈려요. 아래 중에서 골라 다시 말씀해 주세요.\n{lines}"

    open_tasks = task_store.list_open(settings.wiki_dir)
    if not open_tasks:
        return "완료할 할일을 찾지 못했어요. 현재 남은 할일이 없어요."
    lines = "\n".join(_format_task_line(doc) for doc in open_tasks)
    return f"완료할 할일을 특정하지 못했어요. 아래 목록에서 골라 다시 말씀해 주세요.\n{lines}"


async def task_node(state: TurnState, settings: Settings) -> dict:
    """task 의도를 파싱해 CRUD를 수행하고 페르소나·감정 톤 응답으로 구성한다."""
    parsed = task_intent.parse(state.user_input)

    if parsed.action == "add":
        body = _handle_add(state, settings, parsed)
    elif parsed.action == "complete":
        body = _handle_complete(settings, parsed)
    else:
        body = _handle_list(settings)

    lead_in = _lead_in(state)
    response = f"{lead_in} {body}".strip() if lead_in else body

    user_message = Message(role="user", content=state.user_input)
    assistant_message = Message(role="assistant", content=response)
    updated_messages = [*state.messages, user_message, assistant_message]

    return {"response": response, "messages": updated_messages}
