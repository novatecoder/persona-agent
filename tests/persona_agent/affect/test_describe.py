"""affect.describe — 감정 상태 자연어 서술 테스트."""

from persona_agent.affect.describe import describe
from persona_agent.state import AffectState, EmotionState, VADState


def _affect_with_vad(valence: float, arousal: float) -> AffectState:
    """지정한 valence·arousal로 emotion VAD를 구성한 AffectState를 반환한다."""
    return AffectState(emotion=EmotionState(vad=VADState(valence=valence, arousal=arousal)))


def test_describe_neutral_band_is_calm():
    """valence·arousal 모두 중립 완충대 안이면 평온 서술을 반환한다."""
    affect = _affect_with_vad(valence=0.05, arousal=-0.05)

    assert describe(affect) == "지금은 특별한 동요 없이 평온한 상태다."


def test_describe_high_valence_high_arousal_is_excited():
    """valence·arousal 모두 양이면 들뜨고 신난 서술을 반환한다."""
    affect = _affect_with_vad(valence=0.5, arousal=0.5)

    assert "들뜨고 신난" in describe(affect)


def test_describe_low_valence_low_arousal_is_gloomy():
    """valence·arousal 모두 음이면 가라앉아 시무룩한 서술을 반환한다."""
    affect = _affect_with_vad(valence=-0.5, arousal=-0.3)

    assert "가라앉아 시무룩한" in describe(affect)


def test_describe_low_valence_high_arousal_is_sharp():
    """valence 음·arousal 양이면 날카롭고 예민한 서술을 반환한다(도발·화남 궤적)."""
    affect = _affect_with_vad(valence=-0.5, arousal=0.4)

    assert "날카롭고 예민한" in describe(affect)


def test_describe_never_exposes_numeric_values():
    """서술 문장에 수치·부호가 노출되지 않는지 확인한다."""
    affect = _affect_with_vad(valence=-0.42, arousal=0.31)

    result = describe(affect)

    assert "0.4" not in result
    assert "0.3" not in result
