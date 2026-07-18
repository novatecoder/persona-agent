"""대화 노드 — vLLM EXAONE 호출 + persona 톤 스텁 주입."""

from persona_agent.config import Settings
from persona_agent.llm import chat as llm_chat
from persona_agent.state import Message, TurnState


async def chat_node(state: TurnState, settings: Settings) -> dict:
    """persona 톤 지시문 + affect 톤 힌트를 system 메시지로 주입해 vLLM을 호출한다.

    수치·벡터는 주입하지 않고 `persona.tone_directive`와 `affect.tone_hint` 문자열만
    합성해 system 메시지에 담는다. `affect.tone_hint`가 빈 문자열이면(감정 엔진
    미실행 등) 톤 지시문만 사용한다. 회상 노드가 `retrieved`를 채운 경우(회상 경로),
    해당 청크를 참고 컨텍스트로 같은 system 메시지에 덧붙인다 — 없으면 톤 지시문만
    담는다(온보딩 초기 정상 상태). 반환은 갱신된 `messages`(사용자 입력 + 어시스턴트
    응답 누적)와 `response`.
    """
    system_content = state.persona.tone_directive
    if state.affect.tone_hint:
        system_content = f"{system_content} {state.affect.tone_hint}"
    if state.retrieved:
        context_block = "\n".join(f"- {chunk}" for chunk in state.retrieved)
        system_content = f"{system_content}\n\n참고 기억:\n{context_block}"

    system_message = Message(role="system", content=system_content)
    user_message = Message(role="user", content=state.user_input)
    history = [system_message, *state.messages, user_message]

    response = await llm_chat(history, settings)

    updated_messages = [*state.messages, user_message, Message(role="assistant", content=response)]
    return {"response": response, "messages": updated_messages}
