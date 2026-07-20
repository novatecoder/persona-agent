"""테스트 전용 로컬 웹 UI(devui) 서버 — 프로덕션 대상 아님.

카카오톡풍 채팅 화면 옆에 페르소나·감정(VAD) 상태를 실시간으로 관찰하기 위한
개발용 하네스다. `persona_agent`의 그래프(`build_graph`)를 HTTP로 감싸고, CLI
(`persona_agent.cli`)와 동일하게 매 턴 `persona`·`affect`·`messages`를 세션에
이월한다. 1인 로컬 테스트 도구라 세션은 프로세스 전역 단일 슬롯으로 둔다.
"""

import logging
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from persona_agent.affect.describe import describe
from persona_agent.config import Settings, load_settings
from persona_agent.graph import build_graph
from persona_agent.memory.consolidation import consolidate
from persona_agent.persona import store as persona_store
from persona_agent.persona.directive import PersonaDirective
from persona_agent.session import persist as session_persist
from persona_agent.state import AffectState, Message, PersonaState, TurnState

_OCEAN_TRAITS = (
    "openness",
    "conscientiousness",
    "extraversion",
    "agreeableness",
    "neuroticism",
)

logger = logging.getLogger(__name__)

_INDEX_HTML_PATH = Path(__file__).resolve().parent / "index.html"


def _to_turn_state(result: dict | TurnState) -> TurnState:
    """그래프 실행 결과(dict 또는 TurnState)를 `TurnState`로 정규화한다.

    `persona_agent.cli`의 동명 헬퍼와 동일한 정규화 로직 — 그래프 컴파일 결과가
    LangGraph 내부 dict 타입으로 오는 경우와 TurnState 인스턴스로 오는 경우를
    모두 흡수한다.
    """
    if isinstance(result, TurnState):
        return result
    return TurnState.model_validate(result)


class _Session:
    """1인 로컬 테스트용 프로세스 전역 세션 — persona·affect·messages를 턴 간 이월한다."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.graph = build_graph(settings)
        self.persona: PersonaState = persona_store.load(self.settings.wiki_dir)
        self.affect: AffectState = AffectState()
        self.messages: list[Message] = []
        self.last_appraisal_reason: str = ""
        self._restore_from_disk()

    def _restore_from_disk(self) -> None:
        """저장된 세션 파일이 있으면 경과시간만큼 감쇠 적용해 감정·대화를 복원한다.

        프로세스 시작(`__init__`) 전용 — persona.md는 이미 로드된 상태를 유지하고
        affect·messages만 덮어쓴다. 저장 파일이 없으면(최초 실행) 디폴트 상태를
        그대로 둔다.
        """
        restored = session_persist.load_session(self.settings.session_path, now=time.time())
        if restored is not None:
            self.affect, self.messages = restored

    def save(self) -> None:
        """현재 affect·messages를 세션 파일에 저장한다."""
        session_persist.save_session(self.settings.session_path, self.affect, self.messages)

    def reset(self) -> None:
        """세션을 초기 상태로 되돌린다 (persona.md 재로드 + affect 초기화 + 히스토리 비움).

        명시적 초기화 요청이므로 저장된 세션 파일도 즉시 초기 상태로 덮어써,
        다음 프로세스 재시작이 리셋 이전의 감정을 되살리지 않게 한다.
        """
        self.persona = persona_store.load(self.settings.wiki_dir)
        self.affect = AffectState()
        self.messages = []
        self.last_appraisal_reason = ""
        self.save()


class ChatRequest(BaseModel):
    """`/chat` 요청 바디."""

    message: str = Field(min_length=1, description="사용자 발화 (빈 문자열 금지)")


class OceanUpdateRequest(BaseModel):
    """`/persona/ocean` 요청 바디 — devui 슬라이더로 OCEAN 특성 1건을 직접 조정한다.

    `trait`·`value` 자체의 타입(str·float)만 여기서 강제하고, 값 범위·특성 키
    유효성 검사는 라우터 핸들러에서 수행해 위반 시 FastAPI 디폴트 422가 아닌
    프로젝트 표준 에러 형식(status·message·detail)의 400으로 응답한다.
    """

    trait: str = Field(description="조정할 OCEAN 특성 키 (openness 등 5종 중 하나)")
    value: float = Field(description="조정할 절대값 (0~1 범위)")


def create_app() -> FastAPI:
    """devui FastAPI 앱을 생성한다.

    앱 생성 시점에 `load_settings()`로 환경을 읽어 그래프·세션을 1회 구성한다.
    `APP_MODE`는 프로세스 환경을 그대로 따른다(디폴트 real).
    """
    settings = load_settings()
    session = _Session(settings)
    app = FastAPI(title="persona-agent devui")

    @app.get("/")
    async def index() -> FileResponse:
        """단일 자기완결 HTML 화면(`devui/index.html`)을 서빙한다."""
        if not _INDEX_HTML_PATH.exists():
            raise HTTPException(
                status_code=500, detail="devui/index.html이 존재하지 않습니다."
            )
        return FileResponse(_INDEX_HTML_PATH)

    @app.post("/chat")
    async def chat(body: ChatRequest) -> dict:
        """사용자 발화 1건을 그래프에 흘려 응답 + 페르소나·감정 스냅샷을 반환한다.

        입력 유효성은 `ChatRequest`(빈 문자열 금지)가 담당한다. 그래프 실행 실패는
        일관된 에러 형식(`status`·`message`·`detail`)의 500으로 변환한다 — 세션은
        실패 이전 상태로 보존되어 다음 요청에 영향을 주지 않는다.
        """
        state = TurnState(
            user_input=body.message,
            messages=session.messages,
            persona=session.persona,
            affect=session.affect,
        )
        try:
            result = await session.graph.ainvoke(state)
        except Exception as exc:  # noqa: BLE001 - 그래프 내부 예외를 일관 에러 응답으로 변환
            logger.exception("devui 그래프 실행 중 오류 발생")
            raise HTTPException(
                status_code=500,
                detail={
                    "status": "error",
                    "message": "그래프 실행 중 오류가 발생했습니다.",
                    "detail": str(exc),
                },
            ) from exc

        turn_state = _to_turn_state(result)
        session.messages = turn_state.messages
        session.persona = turn_state.persona
        session.affect = turn_state.affect
        session.last_appraisal_reason = turn_state.last_appraisal_reason
        session.save()

        return _snapshot(turn_state)

    @app.post("/consolidate")
    async def consolidate_endpoint() -> dict:
        """현재 세션 대화를 단기→장기 기억으로 승격한다(대화는 유지, 대화만 소비되지 않음).

        추출된 사실 건수와 각 건의 처리 액션(created·updated·skipped·rejected)을
        반환한다 — devui에서 승격 결과를 눈으로 확인하기 위함이다.
        """
        results = await consolidate(session.messages, session.settings)
        return {
            "count": len(results),
            "results": [
                {"action": result.action, "doc_id": result.doc_id, "reason": result.reason}
                for result in results
            ],
        }

    @app.post("/reset")
    async def reset() -> dict:
        """대화를 장기 기억으로 승격한 뒤 세션을 초기화하고 초기 스냅샷을 반환한다.

        초기화가 대화 히스토리를 비우기 전에 `consolidate()`를 1회 실행해, 리셋으로
        날아가기 전 대화 내용이 장기 기억으로 남을 기회를 준다.
        """
        await consolidate(session.messages, session.settings)
        session.reset()
        return {
            "persona": _persona_payload(session.persona),
            "affect": _affect_payload(session.affect, session.last_appraisal_reason),
        }

    @app.post("/persona/ocean")
    async def update_ocean(body: OceanUpdateRequest) -> dict:
        """devui 슬라이더로 OCEAN 특성 1건을 절대값으로 조정하고 갱신된 페르소나를 반환한다.

        입력 유효성(특성 키·0~1 범위)은 아래에서 직접 검사한다(Pydantic 필드 제약이
        아닌 수동 검사 — 위반 시 FastAPI 디폴트 422 대신 프로젝트 표준 에러 형식의
        400을 반환하기 위함). `PersonaDirective(kind="ocean")`로 감싸
        `persona_store.apply_directive`에 위임한다 — persona.md 지속·git 커밋까지
        일반 대화 중 OCEAN 조정과 동일 경로를 탄다. `trait`가 5종 키가 아니거나
        `value`가 [0,1] 범위를 벗어나면 400(일관 에러 형식)을 반환한다.
        """
        if body.trait not in _OCEAN_TRAITS:
            raise HTTPException(
                status_code=400,
                detail={
                    "status": "error",
                    "message": "유효하지 않은 OCEAN 특성 키입니다.",
                    "detail": f"trait는 {_OCEAN_TRAITS} 중 하나여야 합니다: {body.trait!r}",
                },
            )
        if not (0.0 <= body.value <= 1.0):
            raise HTTPException(
                status_code=400,
                detail={
                    "status": "error",
                    "message": "OCEAN 값은 0~1 범위여야 합니다.",
                    "detail": f"value={body.value!r}",
                },
            )

        directive = PersonaDirective(
            kind="ocean",
            ocean_trait=body.trait,
            ocean_value=body.value,
            raw_text=f"devui 슬라이더 조정: {body.trait}={body.value}",
        )
        try:
            updated = persona_store.apply_directive(session.settings.wiki_dir, directive)
        except Exception as exc:  # noqa: BLE001 - 저장소 오류를 일관 에러 응답으로 변환
            logger.exception("devui OCEAN 조정 중 오류 발생")
            raise HTTPException(
                status_code=400,
                detail={
                    "status": "error",
                    "message": "OCEAN 조정 중 오류가 발생했습니다.",
                    "detail": str(exc),
                },
            ) from exc

        session.persona = updated
        return {"persona": _persona_payload(session.persona)}

    return app


def _persona_payload(persona: PersonaState) -> dict:
    """`PersonaState`를 devui 응답 payload 형태로 변환한다."""
    return {
        "display_name": persona.display_name or "무명",
        "occupation": persona.occupation,
        "honorific": persona.honorific,
        "speech_style": persona.speech_style,
        "ocean": {
            "openness": persona.ocean.openness,
            "conscientiousness": persona.ocean.conscientiousness,
            "extraversion": persona.ocean.extraversion,
            "agreeableness": persona.ocean.agreeableness,
            "neuroticism": persona.ocean.neuroticism,
        },
    }


def _affect_payload(affect: AffectState, appraisal_reason: str) -> dict:
    """`AffectState`를 devui 응답 payload 형태로 변환한다.

    `summary`는 `affect.describe.describe()`가 산출하는 자연어 감정 요약
    한 줄(수치 미노출) — devui 감정 패널 상단에 크게 표시하기 위함이다.
    """
    return {
        "summary": describe(affect),
        "emotion": {
            "valence": affect.emotion.vad.valence,
            "arousal": affect.emotion.vad.arousal,
            "dominance": affect.emotion.vad.dominance,
            "dominant": affect.emotion.dominant,
            "intensity": affect.emotion.intensity,
        },
        "mood": {
            "valence": affect.mood.vad.valence,
            "arousal": affect.mood.vad.arousal,
            "dominance": affect.mood.vad.dominance,
            "label": affect.mood.label,
        },
        "low_valence_streak": affect.low_valence_streak,
        "appraisal_reason": appraisal_reason,
    }


def _snapshot(turn_state: TurnState) -> dict:
    """`/chat` 응답 payload를 조립한다."""
    return {
        "response": turn_state.response,
        "persona": _persona_payload(turn_state.persona),
        "affect": _affect_payload(turn_state.affect, turn_state.last_appraisal_reason),
    }


app = create_app()


if __name__ == "__main__":
    import os

    import uvicorn

    port = int(os.environ.get("DEVUI_PORT", "8800"))
    uvicorn.run(app, host="127.0.0.1", port=port)
