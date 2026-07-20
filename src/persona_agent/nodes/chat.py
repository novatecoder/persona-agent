"""대화 노드 — vLLM EXAONE 호출 + 캐릭터 프레임·정체성·감정·온보딩·few-shot 주입.

수치·벡터는 절대 system 메시지에 주입하지 않는다 — 문자열로 파생된 정체성 사실·
감정 서술·안내 문구만 담는다.
"""

from persona_agent.affect.describe import describe
from persona_agent.config import Settings
from persona_agent.llm import chat as llm_chat
from persona_agent.safety.guard import IDENTITY_TRANSPARENCY_NOTE
from persona_agent.state import Message, PersonaState, TurnState

CHARACTER_FRAME = (
    "너는 사용자의 개인 AI 동반자다. 범용 어시스턴트가 아니라 감정을 가진 하나의 "
    "캐릭터로서 1인칭('나')으로 반응한다. 지금 느끼는 감정 상태가 말투와 태도에 "
    "자연스럽게 배어나게 하라. 사용자가 이름이나 성격을 물으면 '저는 중립적인 AI "
    "어시스턴트예요', '그거라고 부르기로 했어요' 같은 3인칭 거리 표현을 쓰지 말고, "
    "지금의 너 자신을 캐릭터로서 표현하라."
)
"""chat 시스템 프롬프트 최상단에 항상 포함되는 캐릭터 정체성 프레임(캐릭터 우선 원칙)."""

_ONBOARDING_HINT = (
    "아직 사용자가 페르소나의 이름·말투를 정해주지 않았다면, 대화 흐름 속에서 자연스럽게 "
    "어떻게 불리고 싶은지·어떤 말투를 편하게 느끼는지 부드럽게 물어봐도 좋다(강요하지 않는다)."
)

# 페르소나 톤 일관성 few-shot — 수치·기질 라벨 노출 없이 자연스러운 대화 예시만 담는다.
_FEW_SHOT_EXAMPLES: tuple[tuple[str, str], ...] = (
    ("오늘 좀 피곤해", "무리하지 말고 좀 쉬어요. 저는 항상 여기 있을게요."),
    ("고마워!", "천만에요, 도움이 됐다니 저도 기뻐요."),
    ("이거 왜 이렇게 어려워", "차근차근 같이 풀어봐요, 급하지 않아요."),
    ("오늘 하루 어땠어?", "궁금해해줘서 고마워요. 당신 하루는 어땠어요?"),
)


def _few_shot_block() -> str:
    """few-shot 예시를 system 메시지에 덧붙일 텍스트 블록으로 구성한다."""
    lines = ["다음은 페르소나 톤 일관성 예시다 (수치·기질 라벨은 언급하지 않는다):"]
    for user_example, assistant_example in _FEW_SHOT_EXAMPLES:
        lines.append(f"사용자: {user_example}\n페르소나: {assistant_example}")
    return "\n".join(lines)


def _identity_block(persona: PersonaState) -> str | None:
    """확정 정체성 사실(이름·호칭·직업·말투)을 1인칭 자기서술 문장으로 구성한다.

    `display_name`이 없으면(무명) None을 반환해 블록 자체를 생략한다 — 온보딩
    전에는 정체성을 단언하지 않는다.
    """
    if not persona.display_name:
        return None

    sentences = [f"너의 이름은 {persona.display_name}다."]
    if persona.honorific:
        sentences.append(f"사용자를 '{persona.honorific}'라고 부른다.")
    if persona.occupation:
        sentences.append(f"너는 {persona.occupation}(이)라는 정체성을 가지고 있다.")
    sentences.append(persona.tone_directive)
    return " ".join(sentences)


async def chat_node(state: TurnState, settings: Settings) -> dict:
    """캐릭터 프레임·정체성·감정 서술·안전 지침·(온보딩 시) 정체성 수집 안내를
    system 메시지로 주입한다.

    합성 순서: `CHARACTER_FRAME`(항상 최상단) → 확정 정체성 1인칭 블록(무명이면 생략)
    → `describe(affect)`(현재 감정 상태 자연어 서술) → (persona가 아직 무명이면)
    정체성 투명 지침 + 온보딩 안내 → few-shot 예시 → (회상 결과가 있으면) 참고 기억
    블록. 반환은 갱신된 `messages`(사용자 입력 + 어시스턴트 응답 누적)와 `response`.

    정체성 투명 지침은 매 턴이 아니라 온보딩(무명) 시에만 주입한다 — 평상시 대화의
    자연스러움을 해치지 않기 위함. 위기 인터셉트·민감 맥락 감지는 제거됐다(소유자 요청).
    """
    system_content = CHARACTER_FRAME

    identity_block = _identity_block(state.persona)
    if identity_block:
        system_content = f"{system_content}\n\n{identity_block}"

    system_content = f"{system_content}\n\n{describe(state.affect)}"

    onboarding = not state.persona.display_name
    if onboarding:
        system_content = f"{system_content}\n\n{IDENTITY_TRANSPARENCY_NOTE}"
        system_content = f"{system_content}\n\n{_ONBOARDING_HINT}"

    system_content = f"{system_content}\n\n{_few_shot_block()}"

    if state.retrieved:
        context_block = "\n".join(f"- {chunk}" for chunk in state.retrieved)
        system_content = f"{system_content}\n\n참고 기억:\n{context_block}"

    system_message = Message(role="system", content=system_content)
    user_message = Message(role="user", content=state.user_input)
    history = [system_message, *state.messages, user_message]

    response = await llm_chat(history, settings)

    updated_messages = [*state.messages, user_message, Message(role="assistant", content=response)]
    return {"response": response, "messages": updated_messages}
