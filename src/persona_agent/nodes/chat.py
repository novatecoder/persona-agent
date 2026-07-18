"""대화 노드 — vLLM EXAONE 호출 + persona 톤 스텁 주입."""

from persona_agent.config import Settings
from persona_agent.llm import chat as llm_chat
from persona_agent.state import Message, TurnState


async def chat_node(state: TurnState, settings: Settings) -> dict:
    """persona 톤 지시문을 system 메시지로 주입해 vLLM을 호출하고 응답을 생성한다.

    수치·벡터는 주입하지 않고 `persona.tone_directive` 문자열만 system 메시지에 담는다.
    반환은 갱신된 `messages`(사용자 입력 + 어시스턴트 응답 누적)와 `response`.
    """
    system_message = Message(role="system", content=state.persona.tone_directive)
    user_message = Message(role="user", content=state.user_input)
    history = [system_message, *state.messages, user_message]

    response = await llm_chat(history, settings)

    updated_messages = [*state.messages, user_message, Message(role="assistant", content=response)]
    return {"response": response, "messages": updated_messages}
