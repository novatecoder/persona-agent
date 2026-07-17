"""회로 검증 E2E — 캐릭터 스텁 → pi 위임 → 구조화 결과 회수 1회.

캐릭터 오케스트레이터의 최소 스텁: 사용자 요청을 받아 코딩 과제로 판단되면
pi RPC로 위임하고, 회수한 결과를 캐릭터 보고 형태로 표준 출력에 요약한다.
LangGraph 정식 루프는 다음 단계 — 여기서는 위임 회로 도달만 검증한다.
"""

import json
import sys

from pi_rpc import delegate

USER_REQUEST = "파이썬으로 피보나치 수열 10항을 출력하는 코드를 짜줘."


def main() -> int:
    """위임 왕복 1회를 실행하고 구조화 결과를 보고한다."""
    print(f"[캐릭터] 사용자 요청 수신: {USER_REQUEST}")
    print("[캐릭터] 코딩 과제로 판단 — pi 워커에 위임합니다.")
    result = delegate(USER_REQUEST)
    print("[캐릭터] 위임 결과 회수:")
    print(json.dumps({"ok": result["ok"], "events": result["events"]}, ensure_ascii=False))
    print("--- 워커 응답 본문 ---")
    print(result["text"][:1500])
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
