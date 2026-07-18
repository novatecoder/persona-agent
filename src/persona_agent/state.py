"""LangGraph 상태 스키마.

`TurnState`가 그래프 노드 사이를 흐르는 최상위 상태이며, `PersonaState`·`AffectState`는
현재 단계에서 인터페이스 심(seam)만 고정한 스텁이다. 실체(OCEAN 기질·OCC 감정 엔진)는
후속 단계에서 채워진다.
"""

from typing import Literal

from pydantic import BaseModel, Field


class Message(BaseModel):
    """대화 히스토리의 메시지 1건."""

    role: Literal["user", "assistant", "system"] = Field(description="메시지 발화자 역할")
    content: str = Field(description="메시지 본문")


class PersonaState(BaseModel):
    """페르소나 상태 스텁.

    온보딩·진화 전 중립 디폴트만 담는다. OCEAN 등 기질 필드는 이후 단계에서 추가한다(YAGNI).
    """

    display_name: str = Field(default="", description="페르소나 표시 이름 (온보딩 전 무명 디폴트)")
    tone_directive: str = Field(
        default="중립적이고 담백한 말투로 답한다.",
        description="대화 노드가 system 메시지에 주입할 톤 지시문",
    )


class AffectState(BaseModel):
    """감정 상태 스텁.

    감정 엔진이 실전화되기 전까지 빈 톤 힌트만 유지한다. VAD·mood·emotion 필드는 이후 추가.
    """

    tone_hint: str = Field(default="", description="감정 엔진이 채울 톤 지시문 (현재는 빈 값)")


class TurnState(BaseModel):
    """한 턴의 대화 처리 흐름을 표현하는 LangGraph 상태."""

    user_input: str = Field(description="이번 턴 사용자 입력")
    messages: list[Message] = Field(default_factory=list, description="대화 히스토리 누적")
    route: Literal["chat", "retrieve", "delegate"] | None = Field(
        default=None, description="라우터가 판정한 처리 경로"
    )
    route_confidence: float = Field(default=0.0, description="rule 라우터 신뢰도 [0,1]")
    route_source: Literal["rule", "llm"] | None = Field(
        default=None, description="라우팅 판정 출처 (rule 또는 llm 폴백)"
    )
    persona: PersonaState = Field(default_factory=PersonaState, description="페르소나 상태 스텁")
    affect: AffectState = Field(default_factory=AffectState, description="감정 상태 스텁")
    retrieved: list[str] = Field(
        default_factory=list, description="회상된 컨텍스트 (현재 단계는 항상 빈 리스트)"
    )
    delegation_result: dict | None = Field(
        default=None, description="pi 위임 결과 raw dict ({ok, text, events})"
    )
    response: str = Field(default="", description="사용자에게 보일 최종 응답")
