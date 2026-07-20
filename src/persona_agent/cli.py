"""대화 REPL 엔트리 — 입력마다 라우팅→노드 실행→응답 출력을 반복한다."""

import asyncio
import logging
import time

from persona_agent.config import load_settings
from persona_agent.graph import build_graph
from persona_agent.memory.consolidation import consolidate
from persona_agent.persona import store as persona_store
from persona_agent.session import persist as session_persist
from persona_agent.state import AffectState, Message, TurnState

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

    # 시작 시 저장된 페르소나를 로드한다(persona.md 없으면 무명·중립 디폴트).
    # 재기동 후에도 정체성이 유지되는 지점.
    persona = persona_store.load(settings.wiki_dir)
    # 저장된 세션(감정·대화)이 있으면 경과시간만큼 감쇠 적용해 복원한다.
    # 없으면(최초 실행) 디폴트 중립 상태 + 빈 히스토리로 시작한다.
    restored = session_persist.load_session(settings.session_path, now=time.time())
    affect: AffectState
    messages: list[Message]
    if restored is not None:
        affect, messages = restored
    else:
        affect = AffectState()
        messages = []

    print(f"persona-agent 대화 루프 시작 (APP_MODE={settings.app_mode}). 종료: {QUIT_COMMAND}")
    while True:
        try:
            user_input = input("> ")
        except (EOFError, KeyboardInterrupt):
            print()
            await consolidate(messages, settings)
            session_persist.save_session(settings.session_path, affect, messages)
            break

        if user_input.strip() == QUIT_COMMAND:
            await consolidate(messages, settings)
            session_persist.save_session(settings.session_path, affect, messages)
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
        # 대화 히스토리와 함께 persona·affect도 다음 턴으로 이월한다 — 감정 연속성(감쇠·누적)과
        # 세션 내 페르소나 갱신(정체성 단언 반영)이 다음 턴에 반영되게 한다.
        messages = turn_state.messages
        persona = turn_state.persona
        affect = turn_state.affect
        session_persist.save_session(settings.session_path, affect, messages)
        print(turn_state.response)


def run() -> None:
    """동기 엔트리포인트 — `asyncio.run(main())`을 실행한다."""
    asyncio.run(main())


if __name__ == "__main__":
    run()
