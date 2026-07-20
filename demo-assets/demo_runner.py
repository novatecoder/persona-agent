#!/usr/bin/env python
"""persona-agent 시연 러너 — 비대화형 단일 스크립트.

격리된 데모 위키(`demo-assets/demo-wiki/`)로 리셋 → 더미 기억 시드 → 인덱싱 →
사전 정의 대화 시나리오를 자동 주입하며 응답과 감정/페르소나 상태를 함께 출력한다.
사람 입력 대기 없이 sleep 페이스로 진행한다(녹화용).

데모 포인트: (1) 감정 상태에 따라 톤 변하는 대화 (2) 기억이 로컬 md에 남고 다음
대화에서 참조 (3) 코딩 태스크 하위 에이전트(pi) 위임·캐릭터 톤 보고 (4) 오프라인 동작.

실행: `uv run python demo-assets/demo_runner.py`  (vLLM 기동 + pi 링크 전제)
페이스 조정: 환경변수 `DEMO_PACE`(턴 간 초, 기본 1.8).
"""

import asyncio
import os
import shutil
import subprocess
import time
from pathlib import Path

# --- 경로·격리 환경 (persona_agent import 전에 설정해야 config가 읽는다) ---
_HERE = Path(__file__).resolve().parent
_DEMO_WIKI = _HERE / "demo-wiki"
_INDEX_DB = _DEMO_WIKI / ".index" / "wiki.db"

os.environ.setdefault("APP_MODE", "real")
os.environ["PERSONA_WIKI_DIR"] = str(_DEMO_WIKI)
os.environ["PERSONA_INDEX_DB"] = str(_INDEX_DB)

import persona_agent.memory.indexer as _idx_mod  # noqa: E402
import persona_agent.memory.retriever as _ret_mod  # noqa: E402
from persona_agent.config import load_settings  # noqa: E402
from persona_agent.graph import build_graph  # noqa: E402
from persona_agent.memory import memory_writer  # noqa: E402
from persona_agent.memory.indexer import Indexer  # noqa: E402
from persona_agent.memory.proposal import MemoryProposal  # noqa: E402
from persona_agent.persona import store as persona_store  # noqa: E402
from persona_agent.state import AffectState, Message, TurnState  # noqa: E402

PACE = float(os.environ.get("DEMO_PACE", "1.8"))

# ANSI 색 (녹화 가독성)
_C = {
    "user": "\033[1;33m",  # 노랑 — 사용자
    "ai": "\033[1;36m",  # 청록 — 페르소나
    "sys": "\033[0;90m",  # 회색 — 상태 readout
    "hl": "\033[1;35m",  # 자홍 — 섹션
    "off": "\033[0m",
}

# 시드할 더미 기억 (실개인정보 아님)
_SEED_MEMORIES = [
    ("커피 취향", "사용자는 아침마다 아메리카노를 즐겨 마신다. "
     "카페인이 없으면 하루를 시작하기 힘들어한다."),
    ("여행 계획", "사용자는 다음 달에 제주도로 여행을 갈 계획이다. 특히 바다를 좋아한다."),
]

# 대화 시나리오 (user_input, hook). hook은 턴 이후 부가 연출.
_SCRIPT: list[tuple[str, str | None]] = [
    ("안녕", None),
    ("너는 나비야", None),
    ("앞으로 반말로 편하게 말해줘", None),
    ("나 오늘 발표 완전 망쳤어... 진짜 최악이야", None),
    ("위로도 안 되네. 너 진짜 별로다", None),
    ("아니 미안, 그래도 네가 있어서 좀 나아졌어. 고마워", None),
    ("저번에 내 커피 취향 얘기한 거 기억나?", "reveal_memory"),
    ("파이썬으로 피보나치 수열 함수 하나 짜줄래?", None),
]


def _c(key: str, text: str) -> str:
    """ANSI 색을 적용한 문자열을 반환한다."""
    return f"{_C[key]}{text}{_C['off']}"


def _to_turn_state(result: dict | TurnState) -> TurnState:
    """그래프 실행 결과를 `TurnState`로 정규화한다(cli._to_turn_state와 동형)."""
    if isinstance(result, TurnState):
        return result
    return TurnState.model_validate(result)


def _seed_and_index() -> int:
    """데모 위키를 리셋하고 더미 기억을 파이프라인으로 기록한 뒤 인덱싱한다.

    임베더(BGE-M3 CPU)를 1회만 로드해 캐시한다 — 회상 턴마다 재로드되는
    on-camera 스톨을 피하기 위한 데모 전용 몽키패치(제품 코드는 불변).
    반환값은 인덱싱된 청크 수.
    """
    shutil.rmtree(_DEMO_WIKI, ignore_errors=True)
    for title, body in _SEED_MEMORIES:
        memory_writer.write(
            MemoryProposal(namespace="memory", title=title, body=body, source_turn="demo seed"),
            str(_DEMO_WIKI),
        )
    shared = _idx_mod.default_embedder()  # 최초 1회 로드
    _idx_mod.default_embedder = lambda: shared
    _ret_mod.default_embedder = lambda: shared
    return Indexer(str(_DEMO_WIKI), str(_INDEX_DB), embed_fn=shared).rebuild()


def _print_readout(turn_state: TurnState) -> None:
    """턴 이후 페르소나·감정 상태를 한 줄 readout으로 출력한다(감정 엔진 가시화)."""
    p = turn_state.persona
    e = turn_state.affect.emotion
    name = p.display_name or "(무명)"
    print(_c("sys", f"  └ [페르소나] 이름={name} · 말투={p.speech_style}"))
    print(
        _c(
            "sys",
            f"    [감정] valence={e.vad.valence:+.2f} arousal={e.vad.arousal:+.2f} "
            f"· {e.dominant} (강도 {e.intensity:.2f})",
        )
    )
    if turn_state.last_appraisal_reason:
        print(_c("sys", f"    [평가근거] {turn_state.last_appraisal_reason}"))


def _reveal_memory() -> None:
    """회상 직후 기억이 로컬 md + git으로 남아있음을 보여준다(오프라인·감사추적)."""
    print(_c("hl", "\n  ── 기억은 로컬 md 파일이 정본, git으로 감사된다 ──"))
    mem_dir = _DEMO_WIKI / "memory"
    for md in sorted(mem_dir.glob("*.md")):
        print(_c("sys", f"  $ cat wiki/memory/{md.name}"))
        print("\n".join(f"    {line}" for line in md.read_text(encoding="utf-8").splitlines()))
    log = subprocess.run(
        ["git", "-C", str(_DEMO_WIKI), "log", "--oneline", "-n", "5"],
        capture_output=True, text=True,
    )
    print(_c("sys", "  $ git -C wiki log --oneline"))
    print("\n".join(f"    {line}" for line in log.stdout.splitlines()))
    print()


async def _run_conversation() -> None:
    """시나리오를 순차 재생하며 응답·상태를 출력한다."""
    settings = load_settings()
    graph = build_graph(settings)
    persona = persona_store.load(settings.wiki_dir)  # 무명·중립 디폴트
    affect = AffectState()
    messages: list[Message] = []

    print(_c("hl", "\n========== persona-agent 시연 시작 (완전 오프라인) ==========\n"))
    start = time.monotonic()
    for user_input, hook in _SCRIPT:
        print(_c("user", f"나 › {user_input}"))
        state = TurnState(
            user_input=user_input, messages=messages, persona=persona, affect=affect
        )
        turn_state = _to_turn_state(await graph.ainvoke(state))
        messages, persona, affect = turn_state.messages, turn_state.persona, turn_state.affect
        print(_c("ai", f"나비 › {turn_state.response}"))
        _print_readout(turn_state)
        if hook == "reveal_memory":
            _reveal_memory()
        print()
        time.sleep(PACE)
    elapsed = time.monotonic() - start
    print(_c("hl", "========== 시연 종료 =========="))
    print(
        _c(
            "sys",
            "  대화 LLM=로컬 vLLM(EXAONE) · 기억=로컬 md 위키 · 감정=LLM 밖 결정론 엔진 "
            "· 코딩=로컬 pi 위임 — 런타임 인터넷 0",
        )
    )
    print(_c("sys", f"  (대화 구간 소요 {elapsed:.0f}s)"))


def main() -> None:
    """시드·인덱싱(off-camera) 후 대화 시나리오를 재생한다."""
    print(_c("hl", "준비 중 — 데모 위키 리셋·더미 기억 시드·인덱싱(BGE-M3 CPU 로드)..."))
    n = _seed_and_index()
    print(_c("sys", f"  기억 {len(_SEED_MEMORIES)}건 시드 · 청크 {n}건 인덱싱 완료"))
    asyncio.run(_run_conversation())


if __name__ == "__main__":
    main()
