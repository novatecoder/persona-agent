"""consolidation — 단기(대화) → 장기(위키) 기억 승격 결정론 테스트.

LLM·retriever(임베더) 모두 stub으로 격리한다 — 실 EXAONE/BGE-M3 호출 없이 파싱·write
배선만 검증한다.
"""

from persona_agent.config import Settings
from persona_agent.memory.consolidation import consolidate, parse_extraction_response
from persona_agent.memory.retriever import Retriever
from persona_agent.state import Message


def _settings(tmp_path) -> Settings:
    """테스트용 격리 위키 경로를 가진 Settings를 생성한다."""
    return Settings(app_mode="mock", wiki_dir=str(tmp_path / "wiki"))


def _messages() -> list[Message]:
    return [
        Message(role="user", content="저는 초코라는 강아지를 키워요"),
        Message(role="assistant", content="[mock 응답] 저는 초코라는 강아지를 키워요"),
    ]


async def _facts_llm_chat(messages, settings):  # noqa: ARG001 - stub 시그니처 일치 목적
    """사실 2건을 반환하는 결정론 stub."""
    return "- 사용자는 초코라는 이름의 강아지를 키운다.\n- 사용자는 매운 음식을 좋아한다."


async def _no_facts_llm_chat(messages, settings):  # noqa: ARG001
    """추출할 사실이 없다는 결정론 stub."""
    return "없음"


async def _failing_llm_chat(messages, settings):  # noqa: ARG001
    """LLM 호출 실패를 흉내내는 stub."""
    raise RuntimeError("llm 호출 실패")


def _stub_embed_fn(texts: list[str]) -> list[list[float]]:
    """실 BGE-M3 로드를 회피하는 결정론 임베딩 stub."""
    return [[float(len(text)), 0.0, 0.0, 0.0] for text in texts]


def _stub_retriever(settings: Settings) -> Retriever:
    """실 임베더 로드 없이 nearest() 조회가 가능한 Retriever를 만든다."""
    return Retriever(settings.index_db, embed_fn=_stub_embed_fn)


class TestParseExtractionResponse:
    """LLM 추출 응답 텍스트 파싱 단위 테스트."""

    def test_parses_bulleted_facts(self):
        response = "- 사실 하나\n- 사실 둘"
        assert parse_extraction_response(response) == ["사실 하나", "사실 둘"]

    def test_no_facts_marker_returns_empty(self):
        assert parse_extraction_response("없음") == []

    def test_blank_response_returns_empty(self):
        assert parse_extraction_response("   \n  ") == []

    def test_numbered_list_strips_marker(self):
        response = "1. 첫 사실\n2. 둘째 사실"
        assert parse_extraction_response(response) == ["첫 사실", "둘째 사실"]


async def test_consolidate_writes_extracted_facts_to_wiki(tmp_path):
    """추출된 사실이 각각 memory_writer.write를 거쳐 위키에 기록된다."""
    settings = _settings(tmp_path)

    results = await consolidate(
        _messages(),
        settings,
        llm_chat=_facts_llm_chat,
        retriever=_stub_retriever(settings),
        embed_fn=_stub_embed_fn,
    )

    assert len(results) == 2
    assert all(result.ok for result in results)
    assert {result.action for result in results} <= {"created", "updated", "skipped"}


async def test_consolidate_no_facts_writes_nothing(tmp_path):
    """LLM이 '없음'을 반환하면 아무것도 기록하지 않는다."""
    settings = _settings(tmp_path)

    results = await consolidate(
        _messages(),
        settings,
        llm_chat=_no_facts_llm_chat,
        retriever=_stub_retriever(settings),
        embed_fn=_stub_embed_fn,
    )

    assert results == []


async def test_consolidate_llm_failure_returns_empty_silently(tmp_path):
    """LLM 호출이 실패해도 예외를 전파하지 않고 빈 리스트를 반환한다."""
    settings = _settings(tmp_path)

    results = await consolidate(
        _messages(),
        settings,
        llm_chat=_failing_llm_chat,
        retriever=_stub_retriever(settings),
        embed_fn=_stub_embed_fn,
    )

    assert results == []


async def test_consolidate_empty_messages_skips_llm_call(tmp_path):
    """대화가 비어 있으면 LLM 호출 없이 빈 리스트를 반환한다."""
    settings = _settings(tmp_path)
    called = False

    async def _tracking_llm_chat(messages, settings):  # noqa: ARG001
        nonlocal called
        called = True
        return "없음"

    results = await consolidate(
        [],
        settings,
        llm_chat=_tracking_llm_chat,
        retriever=_stub_retriever(settings),
        embed_fn=_stub_embed_fn,
    )

    assert results == []
    assert called is False


async def test_consolidate_duplicate_fact_is_skipped(tmp_path):
    """이미 위키에 있는 사실과 중복이면 신규 생성 대신 skip 처리된다."""
    settings = _settings(tmp_path)
    retriever = _stub_retriever(settings)

    first = await consolidate(
        [Message(role="user", content="사용자는 초코라는 이름의 강아지를 키운다.")],
        settings,
        llm_chat=_dog_fact_llm_chat,
        retriever=retriever,
        embed_fn=_stub_embed_fn,
    )
    assert first[0].action == "created"

    # 인덱스에 반영된 동일 사실을 다시 제안 — nearest()가 자기 자신을 반환해 스킵되어야 한다.
    second = await consolidate(
        [Message(role="user", content="사용자는 초코라는 이름의 강아지를 키운다.")],
        settings,
        llm_chat=_dog_fact_llm_chat,
        retriever=retriever,
        embed_fn=_stub_embed_fn,
    )
    assert second[0].action == "skipped"


async def _dog_fact_llm_chat(messages, settings):  # noqa: ARG001
    """반려동물 사실 1건을 반환하는 결정론 stub — 중복 스킵 테스트 전용."""
    return "- 사용자는 초코라는 이름의 강아지를 키운다."
