"""위임 노드 — pi RPC 워커에 프롬프트를 위임하고 raw 결과를 회수한다.

pi 위임 결과의 페르소나 보고 가공(요약·정리)은 이후 단계에서 구현되며,
현재 단계는 raw `{ok, text, events}` 왕복만 수행한다.
"""

import asyncio

from persona_agent.config import Settings
from persona_agent.state import Message, TurnState
from persona_agent.worker.pi_rpc import delegate as pi_delegate


async def delegate_node(state: TurnState, settings: Settings) -> dict:
    """pi RPC 워커에 사용자 입력을 위임하고 결과를 상태에 반영한다.

    subprocess 기반 `pi_delegate`는 블로킹 호출이므로 `asyncio.to_thread`로
    이벤트 루프를 막지 않게 실행한다.
    """
    result = await asyncio.to_thread(pi_delegate, state.user_input, settings)

    user_message = Message(role="user", content=state.user_input)
    assistant_message = Message(role="assistant", content=result["text"])
    updated_messages = [*state.messages, user_message, assistant_message]

    return {
        "delegation_result": result,
        "response": result["text"],
        "messages": updated_messages,
    }
