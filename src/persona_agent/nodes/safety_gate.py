"""entry 프리게이트 노드 — 위기 키워드 감지 시 router 이전에 안전 응답으로 단락한다.

`safety.guard.check`(결정론 키워드 매칭)만 사용해 LLM 호출 없이 완주한다. 위기가
아니면 상태를 변경하지 않는 빈 dict를 반환해 그래프가 router로 이어지게 한다.
"""

from persona_agent.safety.guard import check
from persona_agent.state import Message, TurnState


def safety_gate_node(state: TurnState) -> dict:
    """위기 키워드 감지 시 안전 응답으로 `response`·`messages`를 채워 흐름을 단락시킨다."""
    verdict = check(state.user_input)
    if not verdict.crisis:
        return {}

    user_message = Message(role="user", content=state.user_input)
    assistant_message = Message(role="assistant", content=verdict.safe_response or "")
    updated_messages = [*state.messages, user_message, assistant_message]

    return {"response": verdict.safe_response, "messages": updated_messages}
