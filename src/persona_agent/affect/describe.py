"""감정 상태 표현 — 응답 생성측에 주입할 짧은 한국어 상태 서술.

`affect.appraisal`이 사용자 발화를 *해석*하는 것과 달리, 여기서는 이미 갱신된
현재 감정 상태를 *표현*만 한다 — 입력을 버킷으로 분류하는 taxonomy가 아니라
연속값(valence·arousal)을 사람이 읽을 자연어 문장으로 옮기는 것뿐이라 canned
taxonomy 금지 대상이 아니다(HOW 명세 §M2 참조). 과도한 세분화를 피하고 중립
근처는 완충대(deadzone)로 묶어 평온하게 서술한다.
"""

from persona_agent.state import AffectState

_NEUTRAL_BAND = 0.15
"""이 범위 안의 valence·arousal은 중립(평온)으로 서술한다(과도한 세분화 방지)."""

_QUADRANT_DESCRIPTIONS: dict[tuple[bool, bool], str] = {
    (True, True): "지금 기분이 들뜨고 신난 상태다",
    (True, False): "지금 기분이 차분하고 만족스러운 상태다",
    (False, True): "지금 마음이 날카롭고 예민한 상태다",
    (False, False): "지금 기분이 가라앉아 시무룩한 상태다",
}
"""(valence>=0, arousal>=0) 사분면 → 현재 감정 상태 서술 문장 (마침표 제외)."""


def describe(affect: AffectState) -> str:
    """현재 emotion VAD를 짧은 한국어 상태 서술 문장으로 반환한다.

    valence·arousal이 모두 중립 완충대 안이면 "평온하다"로 서술하고, 그 외에는
    VA 사분면에 대응하는 서술 문장을 반환한다. 수치·벡터는 노출하지 않는다.
    """
    vad = affect.emotion.vad
    if abs(vad.valence) < _NEUTRAL_BAND and abs(vad.arousal) < _NEUTRAL_BAND:
        return "지금은 특별한 동요 없이 평온한 상태다."

    valence_positive = vad.valence >= 0
    arousal_positive = vad.arousal >= 0
    return f"{_QUADRANT_DESCRIPTIONS[(valence_positive, arousal_positive)]}."
