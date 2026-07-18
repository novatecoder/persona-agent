"""그래프 노드 — 매 턴 이벤트로 affect 상태를 1회 갱신한다.

router 직후·chat/retrieve/delegate 분기 이전에 실행되어, 어느 분기로 가든 해당 턴의
이벤트가 affect에 반영되게 한다. 감정 엔진(affect 모듈)은 LLM을 호출하지 않는다.
"""

import time
from collections.abc import Callable

from persona_agent.affect.classifier import classify
from persona_agent.affect.engine import update as engine_update
from persona_agent.affect.tone import map as tone_map
from persona_agent.state import TurnState

Clock = Callable[[], float]


def _wall_clock() -> float:
    """벽시계 시각(초)을 반환하는 기본 clock."""
    return time.time()


def affect_update_node(state: TurnState, clock: Clock = _wall_clock) -> dict:
    """사용자 입력을 이벤트로 분류하고 감정 엔진으로 affect를 1회 갱신한다.

    `dt`는 `affect.last_update_ts`와 현재 `clock()` 차이로 계산한다. 최초 호출(ts
    없음)은 `dt=0`으로 처리해 감쇠 없이 이벤트 델타만 반영한다. `clock`을 주입 인자로
    받아 테스트에서 결정론적 시각을 고정할 수 있다(디폴트는 실제 벽시계).
    """
    event = classify(state.user_input)
    now = clock()
    dt = 0.0 if state.affect.last_update_ts is None else max(0.0, now - state.affect.last_update_ts)

    updated_affect = engine_update(state.affect, event, dt, clock)
    tone_hint = tone_map(updated_affect)
    updated_affect = updated_affect.model_copy(update={"tone_hint": tone_hint})

    return {"affect": updated_affect}
