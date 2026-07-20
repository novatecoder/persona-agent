"""persona 노드 — 정체성 단언 감지 → 기억 파이프라인 갱신 → 확인 응답.

LLM을 호출하지 않는다 — 결정론 rule 파싱(`persona.directive`) + 파일 쓰기만으로
완주하므로 `APP_MODE` 무관하게 항상 동작한다.
"""

from persona_agent.config import Settings
from persona_agent.persona import directive as persona_directive
from persona_agent.persona import store as persona_store
from persona_agent.state import Message, TurnState

_NO_DIRECTIVE_RESPONSE = "어떤 부분을 바꾸고 싶으신지 조금 더 구체적으로 말씀해 주시겠어요?"


def _confirmation_message(directive: persona_directive.PersonaDirective) -> str:
    """단언 종류에 맞는 확인 응답 문구를 만든다."""
    if directive.kind == "ocean":
        return "알겠어요, 그런 방향으로 성격을 조금 조정해볼게요."
    if directive.display_name:
        return f"좋아요, 이제부터 저를 '{directive.display_name}'라고 불러주세요."
    if directive.honorific:
        return f"알겠어요, 앞으로 '{directive.honorific}'라고 부를게요."
    if directive.speech_style:
        return "알겠어요, 말투를 그렇게 바꿔볼게요."
    return "알겠어요, 반영했어요."


async def persona_update_node(state: TurnState, settings: Settings) -> dict:
    """route=persona 턴을 처리한다.

    단언이 감지되면 `persona.store.apply_directive`로 기억 파이프라인을 거쳐
    `memory/persona.md`를 갱신하고, 갱신된 `PersonaState`를 상태에 반영한다.
    단언이 감지되지 않으면(라우터 오판 등 방어적 경우) persona를 바꾸지 않고 되묻는다.
    """
    parsed = persona_directive.parse(state.user_input)

    if parsed is None:
        response = _NO_DIRECTIVE_RESPONSE
        updated_persona = state.persona
    else:
        updated_persona = persona_store.apply_directive(
            settings.wiki_dir, parsed, index_db=settings.index_db
        )
        response = _confirmation_message(parsed)

    user_message = Message(role="user", content=state.user_input)
    assistant_message = Message(role="assistant", content=response)
    updated_messages = [*state.messages, user_message, assistant_message]

    return {
        "persona": updated_persona,
        "response": response,
        "messages": updated_messages,
    }
