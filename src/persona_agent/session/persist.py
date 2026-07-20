"""세션(감정·대화 히스토리) JSON 디스크 지속.

재시작해도 직전 감정(mood/emotion)·대화가 소멸하지 않도록 `AffectState`와
`Message` 목록을 단일 JSON 파일에 저장·복원한다. 복원 시에는 저장 시점부터
경과한 시간(`dt`)만큼 `affect.engine.decay()`를 1회 적용해, "화났는데 재시작하면
풀려 있는" 부자연스러움 대신 시간에 비례해 자연스럽게 가라앉은 상태로 이어지게
한다. 대화 히스토리는 무한 누적을 막기 위해 최근 `MAX_HISTORY_MESSAGES`건만
유지한다.
"""

import json
import logging
from pathlib import Path

from persona_agent.affect import engine
from persona_agent.affect.engine import Clock
from persona_agent.state import AffectState, Message

logger = logging.getLogger(__name__)

MAX_HISTORY_MESSAGES = 40
"""세션 저장 시 유지할 최근 대화 메시지 상한 (무한 증가 방지)."""


def save_session(path: str, affect: AffectState, messages: list[Message]) -> None:
    """`affect`·`messages`를 `path`에 JSON으로 저장한다.

    대화 히스토리는 최근 `MAX_HISTORY_MESSAGES`건만 잘라 저장한다. 부모 디렉토리가
    없으면 자동 생성한다.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    trimmed_messages = messages[-MAX_HISTORY_MESSAGES:]
    payload = {
        "affect": affect.model_dump(),
        "messages": [message.model_dump() for message in trimmed_messages],
    }
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_session(
    path: str, now: float, clock: Clock | None = None
) -> tuple[AffectState, list[Message]] | None:
    """`path`에서 세션을 복원한다. 파일이 없으면 `None`을 반환한다.

    저장된 `affect.last_update_ts`가 있으면 `dt = now - last_update_ts`만큼
    `affect.engine.decay()`를 적용해, 재시작까지 경과한 시간만큼 감정이 baseline
    쪽으로 가라앉은 상태로 반환한다(초기화가 아니라 자연스러운 시간 경과 복원).
    `last_update_ts`가 없으면(과거 포맷·최초 상태) 감쇠 없이 그대로 반환한다.
    `clock`을 넘기지 않으면 `now`를 그대로 기록하는 clock을 사용한다(테스트
    결정성을 위해 외부 clock 주입 가능).
    """
    target = Path(path)
    if not target.exists():
        return None

    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        logger.exception("세션 파일 로드 실패 — 디폴트 상태로 시작합니다: %s", path)
        return None

    affect = AffectState.model_validate(payload.get("affect", {}))
    messages = [Message.model_validate(item) for item in payload.get("messages", [])]

    effective_clock: Clock = clock if clock is not None else (lambda: now)

    if affect.last_update_ts is not None:
        dt = now - affect.last_update_ts
        affect = engine.decay(affect, dt=dt, clock=effective_clock)

    return affect, messages
