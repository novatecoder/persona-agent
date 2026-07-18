"""vLLM 비동기 클라이언트.

OpenAI 호환 `/chat/completions` 엔드포인트를 httpx AsyncClient로 호출한다.
`APP_MODE=mock`이면 외부 프로세스 호출 없이 결정론적 문자열을 반환한다(테스트 게이트).
"""

import logging

import httpx

from persona_agent.config import Settings
from persona_agent.state import Message

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_S = 60.0


class LlmCallError(Exception):
    """vLLM 호출 실패(타임아웃·비정상 응답 등)를 나타내는 예외."""


async def chat(
    messages: list[Message],
    settings: Settings,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> str:
    """메시지 히스토리를 vLLM(OpenAI 호환)에 보내 어시스턴트 응답 텍스트를 반환한다.

    `settings.is_mock`이면 외부 호출 없이 마지막 사용자 메시지를 반영한 결정론적
    문자열을 반환한다. real 모드에서는 `settings.llm_base_url`의 `/chat/completions`를
    호출하고, 타임아웃·비정상 응답 시 `LlmCallError`를 발생시킨다.
    """
    if settings.is_mock:
        return _mock_response(messages)

    payload = {
        "model": settings.llm_model,
        "messages": [{"role": m.role, "content": m.content} for m in messages],
    }
    url = f"{settings.llm_base_url.rstrip('/')}/chat/completions"
    try:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
    except httpx.TimeoutException as exc:
        logger.error("vLLM 호출 타임아웃: url=%s timeout=%.1fs", url, timeout_s)
        raise LlmCallError(f"vLLM 호출 타임아웃 ({timeout_s}s)") from exc
    except httpx.HTTPError as exc:
        logger.error("vLLM 호출 실패: url=%s error=%s", url, exc)
        raise LlmCallError(f"vLLM 호출 실패: {exc}") from exc

    try:
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as exc:
        logger.error("vLLM 응답 형식 불일치: %s", data)
        raise LlmCallError("vLLM 응답 형식이 예상과 다름") from exc


def _mock_response(messages: list[Message]) -> str:
    """mock 모드 결정론적 응답을 생성한다.

    마지막 사용자 메시지를 반영해 고정 포맷 문자열을 반환한다 — 매 호출 동일 입력에
    동일 출력을 보장한다.
    """
    last_user = next(
        (m.content for m in reversed(messages) if m.role == "user"),
        "",
    )
    return f"[mock 응답] {last_user}"
