"""감정 델타 엔진(engine.update) 테스트 — 결정성·감쇠·클리핑·안전 관성.

delta는 이제 appraisal(LLM)이 산출하는 임의 `VADState`다 — 이벤트 열거형·고정
델타표 대신 테스트가 직접 delta를 구성해 엔진의 결정론 로직만 검증한다.
"""

import pytest

from persona_agent.affect.engine import (
    BASELINE_AROUSAL,
    BASELINE_VALENCE,
    EMOTION_VALENCE_HALF_LIFE_S,
    MAX_EMOTION,
    decay,
    update,
)
from persona_agent.state import AffectState, EmotionState, MoodState, VADState

_PRAISE_DELTA = VADState(valence=0.35, arousal=0.20, dominance=0.15)
_ZERO_DELTA = VADState()


def test_update_is_deterministic_for_same_inputs():
    """동일 (affect, delta, dt) 입력을 두 번 실행하면 완전히 동일한 결과가 나온다."""
    affect = AffectState()
    clock = lambda: 1000.0  # noqa: E731

    result_1 = update(affect, _PRAISE_DELTA, dt=30.0, clock=clock)
    result_2 = update(affect, _PRAISE_DELTA, dt=30.0, clock=clock)

    assert result_1.emotion.vad == result_2.emotion.vad
    assert result_1.mood.vad == result_2.mood.vad
    assert result_1.low_valence_streak == result_2.low_valence_streak
    assert result_1.last_update_ts == result_2.last_update_ts


def test_decay_converges_toward_baseline_with_large_dt():
    """큰 dt로 감쇠하면 emotion VAD가 baseline에 수렴한다."""
    affect = AffectState(
        emotion=EmotionState(vad=VADState(valence=0.8, arousal=0.5, dominance=0.3))
    )

    result = update(
        affect, _ZERO_DELTA, dt=EMOTION_VALENCE_HALF_LIFE_S * 20, clock=lambda: 0.0
    )

    assert result.emotion.vad.valence == pytest.approx(BASELINE_VALENCE, abs=1e-3)
    assert result.emotion.vad.arousal == pytest.approx(BASELINE_AROUSAL, abs=1e-3)


def test_arousal_decays_faster_than_valence():
    """부정 감정 후 동일 dt에서 arousal이 valence보다 baseline에 더 가까워진다.

    화(높은 arousal)는 빨리 식고 서운함(낮은 valence)은 오래 남는다 — 삐짐 궤적의 근거.
    """
    affect = AffectState(
        emotion=EmotionState(vad=VADState(valence=-0.8, arousal=0.8, dominance=0.0))
    )

    result = update(affect, _ZERO_DELTA, dt=90.0, clock=lambda: 0.0)

    # arousal은 baseline(0)에 크게 근접, valence는 여전히 뚜렷한 음수로 남는다.
    assert result.emotion.vad.arousal < 0.3
    assert result.emotion.vad.valence < -0.3


def test_zero_dt_applies_delta_without_decay():
    """dt=0이면 감쇠 없이 delta만 반영된다(최초 호출 케이스)."""
    affect = AffectState()

    result = update(affect, _PRAISE_DELTA, dt=0.0, clock=lambda: 0.0)

    assert result.emotion.vad.valence == pytest.approx(0.35)


def test_delta_application_clips_at_max_emotion():
    """클리핑 한계 근처에서 delta를 적용하면 max_emotion을 넘지 않는다."""
    affect = AffectState(
        emotion=EmotionState(vad=VADState(valence=0.8, arousal=0.8, dominance=0.8))
    )

    result = update(affect, _PRAISE_DELTA, dt=0.0, clock=lambda: 0.0)

    assert result.emotion.vad.valence <= MAX_EMOTION
    assert result.emotion.vad.arousal <= MAX_EMOTION
    assert result.emotion.vad.dominance <= MAX_EMOTION


def test_mood_accumulates_from_emotion_after_update():
    """emotion 갱신 후 mood VAD가 beta 비율만큼 누적된다(0에서 변화가 생김)."""
    affect = AffectState()

    result = update(affect, _PRAISE_DELTA, dt=0.0, clock=lambda: 0.0)

    assert result.mood.vad.valence != affect.mood.vad.valence


def test_safety_inertia_increments_streak_below_limit():
    """valence가 임계 미만이어도 연속 횟수가 한계 미만이면 강제 회귀하지 않는다."""
    affect = AffectState(
        emotion=EmotionState(vad=VADState(valence=-0.9, arousal=0.0, dominance=0.0)),
        low_valence_streak=0,
    )

    result = update(affect, _ZERO_DELTA, dt=0.0, clock=lambda: 0.0)

    assert result.low_valence_streak == 1
    assert result.emotion.vad.valence < -0.8


def test_safety_inertia_resets_after_three_consecutive_low_valence_turns():
    """valence가 임계 미만으로 3턴 연속 지속되면 강제로 baseline 회귀하고 streak가 리셋된다."""
    affect = AffectState(
        emotion=EmotionState(vad=VADState(valence=-0.9, arousal=0.0, dominance=0.0)),
        low_valence_streak=2,
    )

    result = update(affect, _ZERO_DELTA, dt=0.0, clock=lambda: 100.0)

    assert result.low_valence_streak == 0
    assert result.emotion.vad.valence == BASELINE_VALENCE
    assert result.emotion.vad.arousal == BASELINE_AROUSAL


def test_dominant_label_reflects_delta_valence_sign():
    """emotion.dominant가 delta.valence 부호(positive/negative/neutral)를 반영한다."""
    affect = AffectState()

    positive = update(affect, VADState(valence=0.3), dt=0.0, clock=lambda: 0.0)
    negative = update(affect, VADState(valence=-0.3), dt=0.0, clock=lambda: 0.0)
    neutral = update(affect, VADState(valence=0.0), dt=0.0, clock=lambda: 0.0)

    assert positive.emotion.dominant == "positive"
    assert negative.emotion.dominant == "negative"
    assert neutral.emotion.dominant == "neutral"


def test_decay_is_deterministic_for_same_inputs():
    """동일 (affect, dt) 입력을 두 번 실행하면 완전히 동일한 결과가 나온다(세션 복원 결정성)."""
    affect = AffectState(
        emotion=EmotionState(vad=VADState(valence=-0.8, arousal=0.6, dominance=0.1))
    )
    clock = lambda: 500.0  # noqa: E731

    result_1 = decay(affect, dt=120.0, clock=clock)
    result_2 = decay(affect, dt=120.0, clock=clock)

    assert result_1.emotion.vad == result_2.emotion.vad
    assert result_1.mood.vad == result_2.mood.vad
    assert result_1.last_update_ts == result_2.last_update_ts


def test_decay_converges_emotion_toward_baseline_with_large_dt():
    """큰 dt로 decay하면 emotion VAD가 baseline에 수렴한다(재시작 후 경과시간 복원)."""
    affect = AffectState(
        emotion=EmotionState(vad=VADState(valence=-0.8, arousal=0.6, dominance=0.1))
    )

    result = decay(affect, dt=EMOTION_VALENCE_HALF_LIFE_S * 20, clock=lambda: 0.0)

    assert result.emotion.vad.valence == pytest.approx(BASELINE_VALENCE, abs=1e-3)
    assert result.emotion.vad.arousal == pytest.approx(BASELINE_AROUSAL, abs=1e-3)


def test_decay_with_zero_dt_is_noop_on_values():
    """dt=0이면 emotion·mood VAD가 그대로 유지된다(감쇠 없음)."""
    affect = AffectState(
        emotion=EmotionState(vad=VADState(valence=-0.5, arousal=0.4, dominance=0.2)),
        mood=MoodState(vad=VADState(valence=0.1, arousal=0.0, dominance=0.0)),
    )

    result = decay(affect, dt=0.0, clock=lambda: 0.0)

    assert result.emotion.vad.valence == pytest.approx(-0.5)
    assert result.emotion.vad.arousal == pytest.approx(0.4)
    assert result.mood.vad.valence == pytest.approx(0.1)


def test_decay_preserves_trait_label_and_streak_without_mutating_events():
    """decay는 이벤트성 부작용(mood 누적·안전 관성 갱신) 없이 trait·label·streak를 보존한다."""
    affect = AffectState(
        emotion=EmotionState(vad=VADState(valence=-0.9, arousal=0.1, dominance=0.0)),
        mood=MoodState(label="삐짐"),
        low_valence_streak=2,
    )

    result = decay(affect, dt=10.0, clock=lambda: 1.0)

    assert result.trait == affect.trait
    assert result.mood.label == "삐짐"
    assert result.low_valence_streak == 2


def test_decay_updates_last_update_ts_via_clock():
    """decay 결과의 last_update_ts는 주입된 clock() 값으로 기록된다."""
    affect = AffectState()

    result = decay(affect, dt=5.0, clock=lambda: 999.5)

    assert result.last_update_ts == 999.5


def test_engine_module_does_not_import_llm():
    """엔진 모듈이 LLM 클라이언트를 import하지 않는지(결정론 사이드카) 확인한다."""
    import persona_agent.affect.engine as engine_module

    with open(engine_module.__file__, encoding="utf-8") as f:
        source = f.read()
    assert "persona_agent.llm" not in source
    assert "llm_chat" not in source
