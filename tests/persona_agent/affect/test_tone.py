"""VA 사분면 → 톤 지시문 매핑 테스트."""

from persona_agent.affect import tone
from persona_agent.state import AffectState, EmotionState, VADState


def _affect_with(valence: float, arousal: float) -> AffectState:
    """지정한 valence·arousal로 emotion VAD를 채운 AffectState를 만든다."""
    return AffectState(emotion=EmotionState(vad=VADState(valence=valence, arousal=arousal)))


def test_positive_valence_positive_arousal_is_bright_tone():
    """valence·arousal 모두 양이면 밝고 활기찬 톤을 반환한다."""
    result = tone.map(_affect_with(valence=0.5, arousal=0.5))
    assert "밝고" in result


def test_positive_valence_negative_arousal_is_calm_tone():
    """valence 양·arousal 음이면 차분한 톤을 반환한다."""
    result = tone.map(_affect_with(valence=0.5, arousal=-0.5))
    assert "차분하고" in result


def test_negative_valence_positive_arousal_is_edgy_but_not_aggressive_tone():
    """valence 음·arousal 양이면 예민하되 공격적이지 않은 톤을 반환한다(안전 관성 대상)."""
    result = tone.map(_affect_with(valence=-0.5, arousal=0.5))
    assert "예민함" in result
    assert "공격적이지 않게" in result


def test_negative_valence_negative_arousal_is_subdued_tone():
    """valence·arousal 모두 음이면 가라앉은 톤을 반환한다."""
    result = tone.map(_affect_with(valence=-0.5, arousal=-0.5))
    assert "가라앉고" in result


def test_near_neutral_valence_is_not_edgy():
    """거의 중립인 valence(완충대 안)는 예민한 톤이 아니라 평온한 톤을 반환한다."""
    result = tone.map(_affect_with(valence=-0.1, arousal=0.1))
    assert "예민함" not in result
    assert "평온하고" in result


def test_negative_valence_low_arousal_is_sulky_tone():
    """valence는 음성이나 arousal이 식었으면 삐진(가라앉은) 톤을 반환한다."""
    result = tone.map(_affect_with(valence=-0.5, arousal=0.1))
    assert "가라앉고" in result
