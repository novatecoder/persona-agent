"""LangGraph StateGraph 조립 — safety_gate(entry) → router → affect_update → 분기 → 노드 → END.

`safety_gate`가 entry 프리게이트로 위기 키워드를 감지하면 router·감정 엔진·LLM 어느
것도 거치지 않고 안전 응답으로 즉시 단락한다(안전은 시스템 레벨, LLM 신뢰 불가).
위기가 아니면 통과해 기존 흐름을 탄다: router가 판정한 route 값을 affect_update
노드가 그대로 통과시키며, 어느 분기든 분기 이전에 감정 엔진이 1회 실행되게 한다.
affect_update 이후 route 값에 따라 chat/retrieve/delegate/task/persona 노드로
분기하고, retrieve는 실제 응답 생성을 위해 chat 노드로 폴스루한다.
"""

from langgraph.graph import END, StateGraph

from persona_agent.config import Settings
from persona_agent.nodes.affect_update import affect_update_node
from persona_agent.nodes.chat import chat_node
from persona_agent.nodes.delegate import delegate_node
from persona_agent.nodes.persona_update import persona_update_node
from persona_agent.nodes.retrieve import retrieve_node
from persona_agent.nodes.safety_gate import safety_gate_node
from persona_agent.nodes.task import task_node
from persona_agent.router import classify
from persona_agent.state import TurnState


def _select_route(state: TurnState) -> str:
    """상태의 `route` 값을 조건부 엣지 분기 키로 반환한다. 미판정 시 chat으로 디폴트."""
    return state.route or "chat"


def _select_after_safety_gate(state: TurnState) -> str:
    """safety_gate 통과 후 분기 키를 반환한다.

    위기 감지로 `response`가 이미 채워졌으면 그래프를 즉시 종료하고, 비어 있으면
    (위기 아님) router로 진행한다.
    """
    return "end" if state.response else "router"


def build_graph(settings: Settings):
    """`settings`를 노드에 바인딩한 컴파일된 LangGraph 그래프를 반환한다.

    entry는 `safety_gate` — 위기 감지 시 router 도달 전에 안전 응답으로 단락한다.
    통과하면 router 노드가 `route`·`route_confidence`·`route_source`를 판정하고,
    affect_update 이후 조건부 엣지로 chat/retrieve/delegate/task/persona 노드에
    분기한다. retrieve는 chat으로 폴스루하는 엣지를 가진다(현재 단계의 회상 스텁 정책).
    """

    async def _router_node(state: TurnState) -> dict:
        """라우터 노드 — settings를 클로저로 바인딩해 classify를 호출한다."""
        route, confidence, source = await classify(state.user_input, settings)
        return {"route": route, "route_confidence": confidence, "route_source": source}

    async def _chat_node(state: TurnState) -> dict:
        """대화 노드 — settings를 클로저로 바인딩한다."""
        return await chat_node(state, settings)

    async def _retrieve_node(state: TurnState) -> dict:
        """회상 노드 — settings를 클로저로 바인딩해 하이브리드 검색을 수행한다."""
        return await retrieve_node(state, settings)

    async def _delegate_node(state: TurnState) -> dict:
        """위임 노드 — settings를 클로저로 바인딩한다."""
        return await delegate_node(state, settings)

    async def _task_node(state: TurnState) -> dict:
        """task 노드 — settings를 클로저로 바인딩한다."""
        return await task_node(state, settings)

    async def _persona_node(state: TurnState) -> dict:
        """persona 노드 — settings를 클로저로 바인딩한다."""
        return await persona_update_node(state, settings)

    graph = StateGraph(TurnState)
    graph.add_node("safety_gate", safety_gate_node)
    graph.add_node("router", _router_node)
    graph.add_node("affect_update", affect_update_node)
    graph.add_node("chat", _chat_node)
    graph.add_node("retrieve", _retrieve_node)
    graph.add_node("delegate", _delegate_node)
    graph.add_node("task", _task_node)
    graph.add_node("persona", _persona_node)

    graph.set_entry_point("safety_gate")
    graph.add_conditional_edges(
        "safety_gate", _select_after_safety_gate, {"end": END, "router": "router"}
    )
    graph.add_edge("router", "affect_update")
    graph.add_conditional_edges(
        "affect_update",
        _select_route,
        {
            "chat": "chat",
            "retrieve": "retrieve",
            "delegate": "delegate",
            "task": "task",
            "persona": "persona",
        },
    )
    graph.add_edge("retrieve", "chat")
    graph.add_edge("chat", END)
    graph.add_edge("delegate", END)
    graph.add_edge("task", END)
    graph.add_edge("persona", END)

    return graph.compile()
