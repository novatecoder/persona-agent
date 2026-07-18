"""위임 노드 — pi RPC 워커에 프롬프트를 위임하고 raw 결과를 페르소나 톤으로 가공한다.

가공은 결정론 템플릿(페르소나 리드인 + 결과 본문)만 사용하며, 추가 LLM 호출은
하지 않는다(원본 raw 텍스트를 다시 언어모델에 넣어 리라이트하지 않음).
"""

import asyncio

from persona_agent.config import Settings
from persona_agent.state import Message, TurnState
from persona_agent.worker.pi_rpc import delegate as pi_delegate

_SUCCESS_LEAD_IN = "요청하신 작업, 이렇게 처리했어요."
_FAILURE_LEAD_IN = "시도는 해봤는데 결과를 만들지 못했어요."

# VA(valence-arousal) 사분면 → 짧은 페르소나 리드인 구절. `persona.tone_directive`·
# `affect.tone_hint`의 시스템 지시문 원문("...답한다.")을 그대로 사용자 응답에 붙이던
# P4의 톤 누수를 P5에서 수정 — 지시문 문장 대신 짧은 리드인 구절만 쓴다.
_QUADRANT_LEAD_IN: dict[tuple[bool, bool], str] = {
    (True, True): "신난 마음으로",
    (True, False): "차분히 다정하게",
    (False, True): "조심스럽지만 솔직하게",
    (False, False): "담담히",
}


def _lead_in(state: TurnState) -> str:
    """`affect.emotion.vad`의 VA 사분면에 대응하는 짧은 리드인 구절을 반환한다."""
    valence_positive = state.affect.emotion.vad.valence >= 0
    arousal_positive = state.affect.emotion.vad.arousal >= 0
    return _QUADRANT_LEAD_IN[(valence_positive, arousal_positive)]


def _compose_report(state: TurnState, result: dict) -> str:
    """pi raw 결과에 페르소나 리드인을 결합해 최종 보고 텍스트를 만든다.

    짧은 감정 리드인 구절 뒤에 성공/실패 리드인 문장 하나를 붙이고, 마지막으로
    pi 결과 본문을 블록으로 덧붙인다. 수치·벡터·톤 지시문 원문은 노출하지 않는다
    (P4에서 발견된 톤 누수 수정).
    """
    lead_in_sentence = _SUCCESS_LEAD_IN if result["ok"] else _FAILURE_LEAD_IN
    prefix = f"{_lead_in(state)} {lead_in_sentence}".strip()

    body = result["text"]
    if not body:
        return prefix
    return f"{prefix}\n\n{body}"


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
