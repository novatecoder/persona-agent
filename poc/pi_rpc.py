"""pi RPC subprocess 1왕복 PoC — JSONL stdin/stdout 프로토콜 실측.

pi 0.74.0 `--mode rpc` 실측 스키마:
  입력(stdin, JSONL): {"type": "prompt", "message": "<텍스트>"}
  출력(stdout, JSONL): response / agent_start / turn_start / message_start /
                       message_update / message_end / turn_end / agent_end 이벤트 스트림
"""

import json
import subprocess
import sys

PI_ARGS = [
    "pi",
    "--provider", "vllm-local",
    "--model", "exaone-3.5-7.8b-awq",
    "--mode", "rpc",
    "-nt",            # EXAONE tool calling 미지원 (선행 프로젝트 실측) — 도구 비활성
    "--no-session",   # PoC는 세션 저장 안 함
    "-nc",            # AGENTS.md/CLAUDE.md 자동 로드 차단 (컨텍스트 오염 방지)
]


def delegate(prompt: str, timeout_s: float = 180.0) -> dict:
    """pi subprocess에 프롬프트 1건을 위임하고 구조화 결과를 회수한다.

    반환: {"ok": bool, "text": str, "events": int} — agent_end까지 수집한
    assistant 메시지 텍스트와 이벤트 수.
    """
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
        # agent_end 이벤트까지 stdout JSONL을 순차 파싱
        import threading

        def _kill_on_timeout() -> None:
            """타임아웃 시 subprocess 강제 종료 (readline 블로킹 해제)."""
            proc.kill()

        timer = threading.Timer(timeout_s, _kill_on_timeout)
        timer.start()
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
        timer.cancel()
    finally:
        proc.stdin.close()
        proc.terminate()
    text = "\n".join(assistant_chunks)
    return {"ok": bool(text), "text": text, "events": event_count}


if __name__ == "__main__":
    task = sys.argv[1] if len(sys.argv) > 1 else "파이썬으로 1부터 10까지 합을 구하는 한 줄 코드를 보여줘."
    result = delegate(task)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    sys.exit(0 if result["ok"] else 1)
