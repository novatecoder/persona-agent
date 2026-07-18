"""affect_update 노드 테스트 — 이벤트 분류→엔진 갱신→tone_hint 산출."""

from persona_agent.nodes.affect_update import affect_update_node
from persona_agent.state import TurnState


def test_affect_update_node_sets_tone_hint_on_praise_input():
    """칭찬 입력이면 affect가 갱신되고 tone_hint가 비어있지 않게 채워진다."""
    state = TurnState(user_input="정말 잘했어 고마워")

    result = affect_update_node(state, clock=lambda: 100.0)

    assert result["affect"].tone_hint
    assert result["affect"].emotion.vad.valence > 0
    assert result["affect"].last_update_ts == 100.0


def test_affect_update_node_first_call_uses_zero_dt():
    """last_update_ts가 없는 최초 호출은 dt=0으로 처리해 감쇠 없이 델타만 반영한다."""
    state = TurnState(user_input="정말 잘했어")

    result = affect_update_node(state, clock=lambda: 100.0)

    assert result["affect"].emotion.vad.valence == 0.35


def test_affect_update_node_computes_dt_from_last_update_ts():
    """last_update_ts가 있으면 clock() - last_update_ts로 dt를 계산해 감쇠에 반영한다."""
    state = TurnState(user_input="오늘 날씨 어때")
    state.affect.last_update_ts = 0.0

    result = affect_update_node(state, clock=lambda: 3600.0)

    # dt=3600초(1시간) 경과 후 중립 이벤트 — emotion half-life 90초라 baseline 근접
    assert abs(result["affect"].emotion.vad.valence - 0.15) < 1e-3


def test_affect_update_node_neutral_input_does_not_change_valence_sign_unexpectedly():
    """중립 입력은 이벤트 델타가 0이라 valence가 baseline 방향으로만 움직인다."""
    state = TurnState(user_input="오늘 점심 뭐 먹지")

    result = affect_update_node(state, clock=lambda: 0.0)

    assert result["affect"].emotion.dominant == "neutral"
