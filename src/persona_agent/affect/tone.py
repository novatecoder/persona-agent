"""VA(valence-arousal) 사분면 → 한국어 톤 지시문 매핑."""

from persona_agent.state import AffectState

_QUADRANT_TONE: dict[tuple[bool, bool], str] = {
    (True, True): "밝고 활기차게, 적극적으로 답한다.",
    (True, False): "차분하고 다정하게 답한다.",
    (False, True): "예민함이 묻어나되 공격적이지 않게 답한다.",
    (False, False): "가라앉고 담담하게 답한다.",
}
"""(valence>=0, arousal>=0) 사분면 → 한국어 톤 지시문."""


def map(affect: AffectState) -> str:
    """`affect.emotion.vad`의 valence·arousal 부호로 VA 사분면을 판정해 톤 지시문을 반환한다."""
    valence_positive = affect.emotion.vad.valence >= 0
    arousal_positive = affect.emotion.vad.arousal >= 0
    return _QUADRANT_TONE[(valence_positive, arousal_positive)]
