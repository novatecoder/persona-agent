"""위임 노드 — pi RPC 워커에 프롬프트를 위임하고 raw 결과를 페르소나 톤으로 가공한다.

가공은 결정론 템플릿(페르소나 톤 리드인 + 결과 본문)만 사용하며, 추가 LLM 호출은
하지 않는다(원본 raw 텍스트를 다시 언어모델에 넣어 리라이트하지 않음).
"""

import asyncio

from persona_agent.config import Settings
from persona_agent.state import Message, TurnState
from persona_agent.worker.pi_rpc import delegate as pi_delegate

_SUCCESS_LEAD_IN = "요청하신 작업, 이렇게 처리했어요."
_FAILURE_LEAD_IN = "시도는 해봤는데 결과를 만들지 못했어요."


def _compose_report(state: TurnState, result: dict) -> str:
    """pi raw 결과에 페르소나·감정 톤 리드인을 결합해 최종 보고 텍스트를 만든다.

    톤 합성 순서는 `nodes/chat.py`와 동일하게 `persona.tone_directive` 뒤에
    `affect.tone_hint`를 잇는다(기존 채팅 노드 톤 합성 관례 계승) — 그 뒤에
    성공/실패 리드인 문장 하나를 붙이고, 마지막으로 pi 결과 본문을 블록으로
    덧붙인다. 수치·벡터는 노출하지 않는다.
    """
    tone = state.persona.tone_directive
    if state.affect.tone_hint:
        tone = f"{tone} {state.affect.tone_hint}"
    lead_in_sentence = _SUCCESS_LEAD_IN if result["ok"] else _FAILURE_LEAD_IN
    lead_in = f"{tone} {lead_in_sentence}".strip()

    body = result["text"]
    if not body:
        return lead_in
    return f"{lead_in}\n\n{body}"


async def delegate_node(state: TurnState, settings: Settings) -> dict:
    """pi RPC 워커에 사용자 입력을 위임하고, 결과를 페르소나 톤 보고로 가공해 상태에 반영한다.

    subprocess 기반 `pi_delegate`는 블로킹 호출이므로 `asyncio.to_thread`로
    이벤트 루프를 막지 않게 실행한다.
    """
    result = await asyncio.to_thread(pi_delegate, state.user_input, settings)
    response = _compose_report(state, result)

    user_message = Message(role="user", content=state.user_input)
    assistant_message = Message(role="assistant", content=response)
    updated_messages = [*state.messages, user_message, assistant_message]

    return {
        "delegation_result": result,
        "response": response,
        "messages": updated_messages,
    }
