"""감정 델타 엔진 — 순수 함수.

이벤트 델타 적용(+trait 게인)+클리핑 → emotion·mood 지수 감쇠 → mood 누적(beta) →
안전 관성(valence 극단 강제 회귀) 순서로 `AffectState`를 갱신한다. LLM을 호출하지
않는다(결정론 사이드카). `clock`은 결과 상태의 `last_update_ts` 기록용으로만 쓰이며
계산 자체에는 관여하지 않는다 — 동일 `(affect, event, dt)` 입력은 항상 동일한
emotion/mood/streak 결과를 낸다(결정성).

동역학 상수는 전부 명세 제안 초기값(튜닝 대상) — [[tdd]] 결정성 강제 원칙에 따라
시계·난수 대신 dt·clock을 인자로 주입한다.
"""

import math
from collections.abc import Callable

from persona_agent.affect.deltas import EVENT_DELTAS, EventType
from persona_agent.state import AffectState, EmotionState, MoodState, VADState

MAX_EMOTION = 0.85
"""emotion VAD 각 축의 클리핑 진폭 한계."""

# emotion 축별 half-life — arousal(각성/열기)은 빨리 식고 valence(기분/서운함)는 오래
# 간다. 이 비대칭이 "화내다가(높은 arousal) 시간이 지나면 삐진다(arousal 식고 valence만
# 낮게 남음)"는 감정 궤적을 만든다. 전부 제안 초기값(튜닝 대상).
EMOTION_VALENCE_HALF_LIFE_S = 150.0
"""emotion valence baseline 수렴 half-life (초) — 느리게 식음(서운함 지속)."""

EMOTION_AROUSAL_HALF_LIFE_S = 45.0
"""emotion arousal baseline 수렴 half-life (초) — 빠르게 식음(열기 가라앉음)."""

EMOTION_DOMINANCE_HALF_LIFE_S = 90.0
"""emotion dominance baseline 수렴 half-life (초)."""

MOOD_HALF_LIFE_S = 12.0 * 3600.0
"""mood baseline 수렴 half-life (초, 12시간)."""

MOOD_ACCUMULATION_BETA = 0.04
"""emotion → mood 누적 비율."""

BASELINE_VALENCE = 0.15
"""valence baseline (약양성 디폴트)."""

BASELINE_AROUSAL = 0.0
"""arousal baseline."""

BASELINE_DOMINANCE = 0.0
"""dominance baseline."""

LOW_VALENCE_THRESHOLD = -0.8
"""안전 관성 발동 valence 임계값."""

LOW_VALENCE_STREAK_LIMIT = 3
"""안전 관성 발동에 필요한 연속 턴 수."""

Clock = Callable[[], float]


def _clip(value: float, limit: float) -> float:
    """값을 `[-limit, limit]` 범위로 클리핑한다."""
    return max(-limit, min(limit, value))


def _decay_to_baseline(current: float, baseline: float, dt: float, half_life: float) -> float:
    """지수 감쇠식 `s = b + (s-b)*exp(-dt/tau)`로 baseline에 수렴시킨다.

    `tau = half_life / ln(2)`. `dt<=0`이면 감쇠 없이 현재값을 그대로 반환한다.
    """
    if dt <= 0:
        return current
    tau = half_life / math.log(2)
    return baseline + (current - baseline) * math.exp(-dt / tau)


def _trait_gain(trait) -> float:
    """OCEAN에서 파생한 음성 이벤트 valence 게인.

    neuroticism이 0.5(중립)보다 높을수록 게인이 커지고 낮을수록 작아진다(제안 계수).
    """
    return 1.0 + 0.5 * (trait.neuroticism - 0.5)


def _apply_event_delta(affect: AffectState, event: EventType) -> VADState:
    """이벤트 델타를 emotion VAD에 적용하고 클리핑한 결과를 반환한다.

    음성(valence<0) 이벤트의 valence 성분에만 trait 게인을 곱한다(명세 예시:
    "neuroticism↑ → 음성 valence 이벤트 게인↑").
    """
    delta = EVENT_DELTAS[event]
    gain = _trait_gain(affect.trait)
    delta_valence = delta.valence * gain if delta.valence < 0 else delta.valence

    return VADState(
        valence=_clip(affect.emotion.vad.valence + delta_valence, MAX_EMOTION),
        arousal=_clip(affect.emotion.vad.arousal + delta.arousal, MAX_EMOTION),
        dominance=_clip(affect.emotion.vad.dominance + delta.dominance, MAX_EMOTION),
    )


def _decay_vad(
    vad: VADState, dt: float, hl_valence: float, hl_arousal: float, hl_dominance: float
) -> VADState:
    """VADState 3축을 각자의 baseline으로, 축별 half-life로 감쇠시킨다."""
    return VADState(
        valence=_decay_to_baseline(vad.valence, BASELINE_VALENCE, dt, hl_valence),
        arousal=_decay_to_baseline(vad.arousal, BASELINE_AROUSAL, dt, hl_arousal),
        dominance=_decay_to_baseline(vad.dominance, BASELINE_DOMINANCE, dt, hl_dominance),
    )


def update(affect: AffectState, event: EventType, dt: float, clock: Clock) -> AffectState:
    """`affect`를 이벤트·경과시간(`dt`)으로 1회 갱신한 새 `AffectState`를 반환한다.

    순서: (1) 이벤트 델타를 trait 게인과 함께 적용 후 클리핑 (2) emotion을
    half-life 90초로 baseline 감쇠 (3) 감쇠된 emotion 변화분을 beta 비율로 mood에
    누적 후 mood를 half-life 12시간으로 baseline 감쇠 (4) valence가
    `LOW_VALENCE_THRESHOLD` 미만으로 `LOW_VALENCE_STREAK_LIMIT`턴 연속 지속되면
    emotion을 강제로 baseline 회귀시키고 streak를 리셋한다(안전 관성). 부수효과
    없는 순수 함수 — 반환값의 `last_update_ts`만 `clock()`으로 기록한다.
    """
    emotion_after_delta = _apply_event_delta(affect, event)
    decayed_emotion_vad = _decay_vad(
        emotion_after_delta,
        dt,
        EMOTION_VALENCE_HALF_LIFE_S,
        EMOTION_AROUSAL_HALF_LIFE_S,
        EMOTION_DOMINANCE_HALF_LIFE_S,
    )

    mood_accumulated_vad = VADState(
        valence=affect.mood.vad.valence + MOOD_ACCUMULATION_BETA * decayed_emotion_vad.valence,
        arousal=affect.mood.vad.arousal + MOOD_ACCUMULATION_BETA * decayed_emotion_vad.arousal,
        dominance=affect.mood.vad.dominance
        + MOOD_ACCUMULATION_BETA * decayed_emotion_vad.dominance,
    )
    decayed_mood_vad = _decay_vad(
        mood_accumulated_vad, dt, MOOD_HALF_LIFE_S, MOOD_HALF_LIFE_S, MOOD_HALF_LIFE_S
    )

    is_low_valence = decayed_emotion_vad.valence < LOW_VALENCE_THRESHOLD
    streak = affect.low_valence_streak + 1 if is_low_valence else 0

    if streak >= LOW_VALENCE_STREAK_LIMIT:
        decayed_emotion_vad = VADState(
            valence=BASELINE_VALENCE, arousal=BASELINE_AROUSAL, dominance=BASELINE_DOMINANCE
        )
        streak = 0

    intensity = min(1.0, math.sqrt(decayed_emotion_vad.valence**2 + decayed_emotion_vad.arousal**2))

    return AffectState(
        trait=affect.trait,
        mood=MoodState(vad=decayed_mood_vad, label=affect.mood.label),
        emotion=EmotionState(vad=decayed_emotion_vad, dominant=event.value, intensity=intensity),
        tone_hint=affect.tone_hint,
        low_valence_streak=streak,
        last_update_ts=clock(),
    )
