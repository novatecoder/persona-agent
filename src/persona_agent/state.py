"""LangGraph 상태 스키마.

`TurnState`가 그래프 노드 사이를 흐르는 최상위 상태다. `AffectState`는 `affect` 모듈의
결정론적 감정 엔진이 갱신하는 실체(OCEAN 기질·VAD mood/emotion)를 담고, `PersonaState`는
페르소나 진화 전까지 중립 디폴트만 담는 인터페이스 심(seam) 스텁이다.
"""

from typing import Literal

from pydantic import BaseModel, Field


class Message(BaseModel):
    """대화 히스토리의 메시지 1건."""

    role: Literal["user", "assistant", "system"] = Field(description="메시지 발화자 역할")
    content: str = Field(description="메시지 본문")


class OceanTrait(BaseModel):
    """OCEAN 성격 특성 (시드 고정).

    디폴트는 전부 중립값 0.5 — 감정 엔진의 trait 게인 산출에 쓰인다.
    사용자 명시 요청 시에만 조정 대상.
    """

    openness: float = Field(default=0.5, description="개방성 [0,1]")
    conscientiousness: float = Field(default=0.5, description="성실성 [0,1]")
    extraversion: float = Field(default=0.5, description="외향성 [0,1]")
    agreeableness: float = Field(default=0.5, description="우호성 [0,1]")
    neuroticism: float = Field(default=0.5, description="신경성 [0,1]")


class PersonaState(BaseModel):
    """페르소나 상태 — 대화로 진화하는 정체성 사실 + 시드 고정 OCEAN.

    정체성 사실(display_name·occupation·honorific·speech_style)은 사용자의 직접 단언으로만
    갱신되고(AI 추론 반영 없음), 온보딩 전에는 무명·중립 디폴트를 유지한다. `tone_directive`는
    `speech_style`에서 파생되는 값이라 `persona.store`가 갱신 시 함께 재계산한다.
    """

    display_name: str = Field(default="", description="페르소나 표시 이름 (온보딩 전 무명 디폴트)")
    occupation: str = Field(default="", description="페르소나 직업 (온보딩 전 빈 값)")
    honorific: str = Field(
        default="", description="페르소나가 사용자를 부르는 호칭 (온보딩 전 빈 값)"
    )
    speech_style: str = Field(
        default="친근하고 다정한 말투", description="페르소나 말투 서술 (사람이 읽는 정본)"
    )
    ocean: OceanTrait = Field(
        default_factory=OceanTrait, description="OCEAN 성격 특성 (시드 고정, 명시 요청 시만 조정)"
    )
    tone_directive: str = Field(
        default="친근하고 다정한 말투로 답한다.",
        description="대화 노드가 system 메시지에 주입할 톤 지시문 (speech_style에서 파생)",
    )


class VADState(BaseModel):
    """Valence-Arousal-Dominance 3차원 감정 좌표."""

    valence: float = Field(default=0.0, description="긍정-부정 축 [-1,1]")
    arousal: float = Field(default=0.0, description="각성-이완 축 [-1,1]")
    dominance: float = Field(default=0.0, description="지배-순응 축 [-1,1]")


class MoodState(BaseModel):
    """느린 변화(장기) 기분 상태 — half-life 12시간으로 baseline에 수렴한다."""

    vad: VADState = Field(default_factory=VADState, description="기분 VAD 좌표")
    label: str = Field(default="neutral", description="기분 라벨")


class EmotionState(BaseModel):
    """빠른 변화(단기) 감정 상태 — half-life 90초로 baseline에 수렴한다."""

    vad: VADState = Field(default_factory=VADState, description="감정 VAD 좌표")
    dominant: str = Field(default="neutral", description="우세 감정 라벨(트리거 이벤트 유형)")
    intensity: float = Field(default=0.0, description="감정 강도 [0,1]")


class AffectState(BaseModel):
    """감정 상태 — 결정론적 사이드카 엔진(affect 모듈)이 갱신하는 실체.

    trait(OCEAN 시드고정)·mood(장기)·emotion(단기)·low_valence_streak(안전 관성 카운터)·
    last_update_ts(감쇠 dt 계산용)를 담는다. 응답측 표현은 `affect.describe.describe()`가
    이 상태를 읽어 매 턴 자연어로 산출한다(고정 톤 문자열을 상태에 들고 있지 않는다).
    """

    trait: OceanTrait = Field(default_factory=OceanTrait, description="OCEAN 성격 특성 (시드 고정)")
    mood: MoodState = Field(default_factory=MoodState, description="장기 기분 상태")
    emotion: EmotionState = Field(default_factory=EmotionState, description="단기 감정 상태")
    low_valence_streak: int = Field(
        default=0, description="valence 극단(<-0.8) 연속 지속 턴 카운터 (안전 관성)"
    )
    last_update_ts: float | None = Field(
        default=None, description="마지막 갱신 시각 (감쇠 dt 계산용, 최초 호출은 None)"
    )


class TurnState(BaseModel):
    """한 턴의 대화 처리 흐름을 표현하는 LangGraph 상태."""

    user_input: str = Field(description="이번 턴 사용자 입력")
    messages: list[Message] = Field(default_factory=list, description="대화 히스토리 누적")
    route: Literal["chat", "retrieve", "delegate", "task", "persona"] | None = Field(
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
    last_appraisal_reason: str = Field(
        default="",
        description="직전 턴 appraisal(감정 해석) LLM이 남긴 짧은 한국어 근거 — 디버그·모니터링용",
    )
    response: str = Field(default="", description="사용자에게 보일 최종 응답")
