"""VA(valence-arousal) → 한국어 톤 지시문 매핑 (중립 완충대 포함)."""

from persona_agent.state import AffectState

DEADZONE = 0.2
"""valence·arousal 중립 완충대 폭. |값| < DEADZONE이면 그 축을 중립으로 본다.

부호만 보면 V=-0.05 같은 거의 중립 상태도 '음성'으로 취급돼 예민한 톤이 나오는
문제를 막는다 — 완충대 안은 중립으로 처리해 평상시 대화의 자연스러움을 지킨다.
"""


def map(affect: AffectState) -> str:
    """`affect.emotion.vad`의 valence·arousal로 톤 지시문을 반환한다.

    valence를 양성/중립/음성 3대역(완충대 DEADZONE)으로 나눈다. 음성 대역에서는
    arousal이 높으면 '예민함(화남)', 낮으면 '가라앉음(삐짐)'으로 갈린다 — arousal이
    valence보다 빨리 식으므로(engine의 축별 half-life), 화가 난 뒤 시간이 지나면
    자연히 삐진 톤으로 이행한다.
    """
    valence = affect.emotion.vad.valence
    arousal = affect.emotion.vad.arousal

    if valence > DEADZONE:
        return "밝고 활기차게, 적극적으로 답한다." if arousal >= 0 else "차분하고 다정하게 답한다."

    if valence < -DEADZONE:
        if arousal > DEADZONE:
            return "예민함이 묻어나되 공격적이지 않게 답한다."
        return "가라앉고 담담하게, 살짝 시무룩하게 답한다."

    # 중립 valence 대역 — arousal만으로 결을 정한다.
    if arousal > DEADZONE:
        return "활기 있되 담백하게 답한다."
    if arousal < -DEADZONE:
        return "차분하고 담담하게 답한다."
    return "평온하고 자연스럽게 답한다."
