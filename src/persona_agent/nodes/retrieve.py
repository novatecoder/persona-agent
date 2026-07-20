"""회상 노드 — 임계 기반 게이트 통과 시에만 하이브리드 검색(retriever)으로 위키를
조회해 `retrieved`를 채운다.

인덱스가 비어 있거나 아직 생성되지 않은 상태(온보딩 초기)이거나, 사용자 입력과
회상 후보의 최상위 코사인 유사도가 임계(`settings.retrieve_threshold`) 미만이면
빈 리스트를 그대로 반환한다 — 이는 회상 실패가 아니라 정상 상태(무관 회상 노이즈
억제)다. `route == "chat"`도 이 노드를 거치므로, 명시적 회상 트리거(RETRIEVE 키워드)
없이도 유사도가 높으면 회상 컨텍스트가 주입된다.
"""

import asyncio

from persona_agent.config import Settings, load_settings
from persona_agent.memory.retriever import Retriever
from persona_agent.state import TurnState


async def retrieve_node(state: TurnState, settings: Settings | None = None) -> dict:
    """사용자 입력과 회상 후보의 최상위 코사인 유사도가 임계 이상일 때만 회상 청크로
    `retrieved`를 채운다.

    `settings` 미전달 시 env에서 로드한다(그래프 조립부의 기존 무인자 호출과 호환).
    게이트 판단은 `Retriever.nearest`(코사인 유사도)로, 실제 주입 컨텍스트는
    `Retriever.search`(RRF 융합 top-k)로 구한다 — 인덱스가 없으면 `nearest`가 곧바로
    None을 반환해 임베딩 계산 자체를 건너뛴다. 임베딩·sqlite 연산은 블로킹이므로
    `asyncio.to_thread`로 이벤트 루프를 막지 않는다.
    """
    if settings is None:
        settings = load_settings()

    retriever = Retriever(settings.index_db)

    top = await asyncio.to_thread(retriever.nearest, state.user_input)
    if top is None or top.score < settings.retrieve_threshold:
        return {"retrieved": []}

    chunks = await asyncio.to_thread(retriever.search, state.user_input)

    return {"retrieved": [chunk.text for chunk in chunks]}
