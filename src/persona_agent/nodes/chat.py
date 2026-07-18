"""대화 노드 — vLLM EXAONE 호출 + persona 톤·온보딩·few-shot·안전 지침 주입.

수치·벡터는 절대 system 메시지에 주입하지 않는다 — 문자열로 파생된 톤 지시문·
안내 문구만 담는다.
"""

from persona_agent.config import Settings
from persona_agent.llm import chat as llm_chat
from persona_agent.safety.guard import IDENTITY_TRANSPARENCY_NOTE, is_sensitive_context
from persona_agent.state import Message, TurnState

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


async def chat_node(state: TurnState, settings: Settings) -> dict:
    """persona 톤·감정 톤·안전 지침·(온보딩 시) 정체성 수집 안내를 system 메시지로 주입한다.

    합성 순서: `persona.tone_directive` + `affect.tone_hint`(있으면) → (온보딩이거나
    민감 맥락일 때만) 정체성 투명·agency 존중 지침(`IDENTITY_TRANSPARENCY_NOTE`) →
    (persona가 아직 무명이면) 온보딩 안내 → few-shot 예시 → (회상 결과가 있으면) 참고
    기억 블록. 반환은 갱신된 `messages`(사용자 입력 + 어시스턴트 응답 누적)와 `response`.

    정체성 투명 지침은 매 턴이 아니라 온보딩(무명) 또는 민감 맥락(정체성 혼동·독점적
    애착 신호)에서만 주입한다 — 평상시 대화의 자연스러움을 해치지 않기 위함.
    """
    system_content = state.persona.tone_directive
    if state.affect.tone_hint:
        system_content = f"{system_content} {state.affect.tone_hint}"

    onboarding = not state.persona.display_name
    if onboarding or is_sensitive_context(state.user_input):
        system_content = f"{system_content}\n\n{IDENTITY_TRANSPARENCY_NOTE}"

    if onboarding:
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
