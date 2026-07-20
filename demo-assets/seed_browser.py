#!/usr/bin/env python
"""브라우저 시연용 데모 위키 시드 — 기억만 넣고 페르소나는 비운다(무명 온보딩 시작).

`demo-assets/demo-wiki-browser/`를 리셋하고 더미 기억을 파이프라인으로 기록한 뒤
인덱싱한다. devui 서버를 이 위키(`PERSONA_WIKI_DIR`)로 기동하면 무명 상태로 시작해
브라우저 시연에서 이름 온보딩부터 자연스럽게 흐른다.
실행: `uv run python demo-assets/seed_browser.py`.
"""

import os
import shutil
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_WIKI = _HERE / "demo-wiki-browser"
_INDEX = _WIKI / ".index" / "wiki.db"

os.environ["PERSONA_WIKI_DIR"] = str(_WIKI)
os.environ["PERSONA_INDEX_DB"] = str(_INDEX)

from persona_agent.memory import memory_writer  # noqa: E402
from persona_agent.memory.indexer import Indexer  # noqa: E402
from persona_agent.memory.proposal import MemoryProposal  # noqa: E402

_SEED_MEMORIES = [
    ("커피 취향", "사용자는 아침마다 아메리카노를 즐겨 마신다. "
     "카페인이 없으면 하루를 시작하기 힘들어한다."),
    ("여행 계획", "사용자는 다음 달에 제주도로 여행을 갈 계획이다. 특히 바다를 좋아한다."),
]


def main() -> None:
    """데모 브라우저 위키를 리셋·시드·인덱싱하고 경로와 청크 수를 출력한다."""
    shutil.rmtree(_WIKI, ignore_errors=True)
    for title, body in _SEED_MEMORIES:
        memory_writer.write(
            MemoryProposal(namespace="memory", title=title, body=body, source_turn="demo seed"),
            str(_WIKI),
        )
    n = Indexer(str(_WIKI), str(_INDEX)).rebuild()
    print(f"seeded {len(_SEED_MEMORIES)} memories, indexed {n} chunks → {_WIKI}")


if __name__ == "__main__":
    main()
