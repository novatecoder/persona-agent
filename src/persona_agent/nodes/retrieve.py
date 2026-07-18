"""회상 노드 스텁 — 현재 단계는 빈 컨텍스트만 설정하고 대화 노드로 폴스루한다.

실 회상(기억 저장·인덱서·하이브리드 검색·RRF)은 이후 단계에서 구현된다.
"""

from persona_agent.state import TurnState


async def retrieve_node(state: TurnState) -> dict:
    """빈 `retrieved` 리스트를 설정한다.

    이후 그래프 엣지가 이 노드의 결과를 대화 노드로 폴스루시켜 실제 응답을 생성한다.
    """
    return {"retrieved": []}
