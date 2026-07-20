"""그래프 노드 — 매 턴 appraisal 결과로 affect 상태를 1회 갱신한다.

router 직후·chat/retrieve/delegate/task/persona 분기 이전에 실행되어, 어느
분기로 가든 해당 턴의 감정 반응이 affect에 반영되게 한다. 입력의 *해석*은
LLM(`affect.appraisal`)이 맡고, 상태의 적분·시간 감쇠·클리핑·안전 관성은 결정론
엔진(`affect.engine`)이 맡는다.
"""

import time
from collections.abc import Callable

from persona_agent.affect.appraisal import appraise
from persona_agent.affect.engine import update as engine_update
from persona_agent.config import Settings
from persona_agent.state import TurnState, VADState

Clock = Callable[[], float]


def _wall_clock() -> float:
    """벽시계 시각(초)을 반환하는 기본 clock."""
    return time.time()


async def affect_update_node(
    state: TurnState, settings: Settings, clock: Clock = _wall_clock
) -> dict:
    """사용자 입력을 appraisal(LLM)로 평가하고 감정 엔진으로 affect를 1회 갱신한다.

    `dt`는 `affect.last_update_ts`와 현재 `clock()` 차이로 계산한다. 최초 호출(ts
    없음)은 `dt=0`으로 처리해 감쇠 없이 delta만 반영한다. `clock`을 주입 인자로
    받아 테스트에서 결정론적 시각을 고정할 수 있다(디폴트는 실제 벽시계).
    """
    appraisal = await appraise(state.user_input, state.affect, settings)
    delta = VADState(
        valence=appraisal.valence_delta,
        arousal=appraisal.arousal_delta,
        dominance=appraisal.dominance_delta,
    )

    now = clock()
    dt = 0.0 if state.affect.last_update_ts is None else max(0.0, now - state.affect.last_update_ts)

    updated_affect = engine_update(state.affect, delta, dt, clock)

    # 응답 표현에는 주입하지 않는 디버그 전용 근거 — devui 등 모니터링 하네스가
    # 이번 턴 appraisal 판단 이유를 관찰할 수 있게 그대로 상태에 얹는다.
    return {"affect": updated_affect, "last_appraisal_reason": appraisal.reason}
