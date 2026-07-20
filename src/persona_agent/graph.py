"""LangGraph StateGraph 조립 — router(entry) → affect_update → 분기 → 노드 → END.

router가 판정한 route 값을 affect_update 노드가 그대로 통과시키며, 어느 분기든 분기
이전에 감정 엔진이 1회 실행되게 한다. affect_update 이후 route 값에 따라
delegate/task/persona 노드로 바로 분기하고, chat·retrieve 두 route는 공통으로
retrieve 노드를 거쳐 chat 노드로 폴스루한다 — RETRIEVE 키워드 트리거 없이도(route ==
"chat") 유사도 임계 게이트를 넘으면 회상 컨텍스트가 주입되게 하기 위함.
"""

from datetime import UTC, datetime
from pathlib import Path

from langgraph.graph import END, StateGraph

from persona_agent.config import Settings
from persona_agent.memory.indexer import Indexer
from persona_agent.memory.wiki_store import WikiDocument
from persona_agent.nodes.affect_update import affect_update_node
from persona_agent.nodes.chat import chat_node
from persona_agent.nodes.delegate import delegate_node
from persona_agent.nodes.persona_update import persona_update_node
from persona_agent.nodes.retrieve import retrieve_node
from persona_agent.nodes.task import task_node
from persona_agent.router import classify
from persona_agent.state import TurnState


def _select_route(state: TurnState) -> str:
    """상태의 `route` 값을 조건부 엣지 분기 키로 반환한다. 미판정 시 chat으로 디폴트."""
    return state.route or "chat"


def _index_knowledge_dir(settings: Settings) -> None:
    """`settings.knowledge_dir`가 설정·존재하면 그 안의 문서를 `knowledge` 네임스페이스로
    인덱싱해 회상 소스에 편입한다.

    그래프 조립(`build_graph`) 시 1회만 호출된다. knowledge_dir은 위키 frontmatter
    포맷이 아닐 수 있는 평문 `.md` 모음(예: `_admin` 위키)이라, 각 파일을 최소
    `WikiDocument`로 감싸 `Indexer.index_document`(기존 upsert 경로, 신규 메서드 추가
    없음)로 등록한다. 정본 wiki 인덱스와 **같은 index_db를 공유**해, 네임스페이스
    무필터인 `Retriever.search`/`nearest`가 자동으로 함께 회상하게 한다. 미설정·경로
    부재 시 아무 것도 하지 않는다(오프라인 환경 등 knowledge 없이도 정상 동작).
    """
    if not settings.knowledge_dir:
        return
    knowledge_path = Path(settings.knowledge_dir)
    if not knowledge_path.exists():
        return

    indexer = Indexer(settings.wiki_dir, settings.index_db)
    now = datetime.now(UTC).isoformat()
    for md_path in sorted(knowledge_path.rglob("*.md")):
        doc_id = str(md_path.relative_to(knowledge_path).with_suffix("")).replace("/", "_")
        doc = WikiDocument(
            id=doc_id,
            namespace="knowledge",
            created=now,
            updated=now,
            lifecycle="persistent",
            sensitivity="normal",
            body=md_path.read_text(encoding="utf-8"),
        )
        indexer.index_document(doc)


def build_graph(settings: Settings):
    """`settings`를 노드에 바인딩한 컴파일된 LangGraph 그래프를 반환한다.

    entry는 `router` — `route`·`route_confidence`·`route_source`를 판정하고,
    affect_update 이후 조건부 엣지로 delegate/task/persona 노드에 바로 분기하거나
    chat·retrieve 두 route를 retrieve 노드로 보낸다(retrieve는 chat으로 폴스루). 조립
    시 `settings.knowledge_dir`가 설정돼 있으면 그 문서를 knowledge 네임스페이스로
    1회 인덱싱한다.
    """
    _index_knowledge_dir(settings)

    async def _router_node(state: TurnState) -> dict:
        """라우터 노드 — settings를 클로저로 바인딩해 classify를 호출한다."""
        route, confidence, source = await classify(state.user_input, settings)
        return {"route": route, "route_confidence": confidence, "route_source": source}

    async def _affect_update_node(state: TurnState) -> dict:
        """감정 갱신 노드 — settings를 클로저로 바인딩해 appraisal(LLM)+엔진을 호출한다."""
        return await affect_update_node(state, settings)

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
    graph.add_node("router", _router_node)
    graph.add_node("affect_update", _affect_update_node)
    graph.add_node("chat", _chat_node)
    graph.add_node("retrieve", _retrieve_node)
    graph.add_node("delegate", _delegate_node)
    graph.add_node("task", _task_node)
    graph.add_node("persona", _persona_node)

    graph.set_entry_point("router")
    graph.add_edge("router", "affect_update")
    graph.add_conditional_edges(
        "affect_update",
        _select_route,
        {
            "chat": "retrieve",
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
