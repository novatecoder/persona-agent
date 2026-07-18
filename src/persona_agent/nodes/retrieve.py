"""회상 노드 — 하이브리드 검색(retriever)으로 위키를 조회해 `retrieved`를 채운다.

인덱스가 비어 있거나 아직 생성되지 않은 상태(온보딩 초기)에는 빈 리스트를 그대로
반환한다 — 이는 회상 실패가 아니라 정상 상태다.
"""

import asyncio

from persona_agent.config import Settings, load_settings
from persona_agent.memory.retriever import Retriever
from persona_agent.state import TurnState


async def retrieve_node(state: TurnState, settings: Settings | None = None) -> dict:
    """하이브리드 검색으로 사용자 입력과 관련된 위키 청크를 회상해 `retrieved`를 채운다.

    `settings` 미전달 시 env에서 로드한다(그래프 조립부의 기존 무인자 호출과 호환).
    임베딩·sqlite 연산은 블로킹이므로 `asyncio.to_thread`로 이벤트 루프를 막지 않는다.
    """
    if settings is None:
        settings = load_settings()

    retriever = Retriever(settings.index_db)
    chunks = await asyncio.to_thread(retriever.search, state.user_input)

    return {"retrieved": [chunk.text for chunk in chunks]}
