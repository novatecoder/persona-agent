"""대화 REPL 엔트리 — 입력마다 라우팅→노드 실행→응답 출력을 반복한다."""

import asyncio
import logging

from persona_agent.config import load_settings
from persona_agent.graph import build_graph
from persona_agent.state import AffectState, Message, PersonaState, TurnState

logger = logging.getLogger(__name__)

QUIT_COMMAND = "/quit"


def _to_turn_state(result: dict | TurnState) -> TurnState:
    """그래프 실행 결과(dict 또는 TurnState)를 `TurnState`로 정규화한다."""
    if isinstance(result, TurnState):
        return result
    return TurnState.model_validate(result)


async def main() -> None:
    """대화 루프를 실행한다. `/quit` 입력 시 종료한다."""
    settings = load_settings()
    graph = build_graph(settings)

    persona = PersonaState()
    affect = AffectState()
    messages: list[Message] = []

    print(f"persona-agent 대화 루프 시작 (APP_MODE={settings.app_mode}). 종료: {QUIT_COMMAND}")
    while True:
        try:
            user_input = input("> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if user_input.strip() == QUIT_COMMAND:
            break
        if not user_input.strip():
            continue

        state = TurnState(
            user_input=user_input,
            messages=messages,
            persona=persona,
            affect=affect,
        )
        try:
            result = await graph.ainvoke(state)
        except Exception:
            logger.exception("그래프 실행 중 오류 발생")
            print("오류가 발생했습니다. 다시 시도해 주세요.")
            continue

        turn_state = _to_turn_state(result)
        messages = turn_state.messages
        print(turn_state.response)


def run() -> None:
    """동기 엔트리포인트 — `asyncio.run(main())`을 실행한다."""
    asyncio.run(main())


if __name__ == "__main__":
    run()
