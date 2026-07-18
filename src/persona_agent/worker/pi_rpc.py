"""pi RPC subprocess 위임 클라이언트 — P0 PoC(`poc/pi_rpc.py`) 승격판.

P0에서 실측한 pi 0.74.0 `--mode rpc` 프로토콜을 그대로 유지한다.
  입력(stdin, JSONL): {"type": "prompt", "message": "<텍스트>"}
  출력(stdout, JSONL): agent_start / turn_start / message_start / message_update /
                       message_end / turn_end / agent_end 이벤트 스트림
어시스턴트 텍스트는 `message_end`(role=assistant) 이벤트의 `content[].text`에서 회수하고,
`agent_end` 이벤트로 스트림 종료를 판단한다.
"""

import json
import logging
import subprocess
import threading

from persona_agent.config import Settings

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_S = 180.0

# pi RPC 실행 인자 — EXAONE tool calling 미지원(-nt), 세션 미저장(--no-session),
# AGENTS.md/CLAUDE.md 자동 로드 차단(-nc, 컨텍스트 오염 방지)
PI_ARGS = [
    "pi",
    "--provider", "vllm-local",
    "--model", "exaone-3.5-7.8b-awq",
    "--mode", "rpc",
    "-nt",
    "--no-session",
    "-nc",
]


class PiRpcError(Exception):
    """pi RPC subprocess 위임 실패를 나타내는 예외."""


def delegate(prompt: str, settings: Settings, timeout_s: float = DEFAULT_TIMEOUT_S) -> dict:
    """프롬프트 1건을 pi subprocess에 위임하고 구조화 결과를 회수한다.

    `settings.is_mock`이면 subprocess를 띄우지 않고 결정론적 결과를 반환한다.
    반환: {"ok": bool, "text": str, "events": int}.
    """
    if settings.is_mock:
        return _mock_result(prompt)

    proc = subprocess.Popen(
        PI_ARGS,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    request = json.dumps({"type": "prompt", "message": prompt}, ensure_ascii=False)
    assistant_chunks: list[str] = []
    event_count = 0
    try:
        proc.stdin.write(request + "\n")
        proc.stdin.flush()

        def _kill_on_timeout() -> None:
            """타임아웃 시 subprocess 강제 종료 (readline 블로킹 해제)."""
            logger.error("pi RPC 타임아웃(%.1fs) — subprocess 강제 종료", timeout_s)
            proc.kill()

        timer = threading.Timer(timeout_s, _kill_on_timeout)
        timer.start()
        try:
            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                event = json.loads(line)
                event_count += 1
                if event.get("type") == "message_end":
                    message = event.get("message", {})
                    if message.get("role") == "assistant":
                        for part in message.get("content", []):
                            if part.get("type") == "text":
                                assistant_chunks.append(part["text"])
                if event.get("type") == "agent_end":
                    break
        finally:
            timer.cancel()
    finally:
        if proc.stdin:
            proc.stdin.close()
        proc.terminate()

    text = "\n".join(assistant_chunks)
    return {"ok": bool(text), "text": text, "events": event_count}


def _mock_result(prompt: str) -> dict:
    """mock 모드 결정론적 pi 위임 결과를 생성한다."""
    return {"ok": True, "text": f"[mock pi 위임 결과] {prompt}", "events": 1}
