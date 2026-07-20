"""단기(대화) → 장기(위키) 기억 승격 — 세션 종료 시 일괄 실행.

매 턴이 아니라 세션 종료 시 1회, 대화 히스토리 전체에서 장기 기억할 만한 사실(개인정보·
선호·약속·성향)을 LLM으로 추출해 `MemoryProposal`로 변환한 뒤 `memory_writer.write()`
파이프라인(검증 4종 → 위키 기록 → 증분 인덱싱)을 거쳐 기록한다.

LLM(EXAONE)은 tool calling을 지원하지 않으므로 구조화 출력 대신 줄 단위 텍스트로
응답을 받아 파싱한다. 추출 실패·빈 결과는 세션 종료를 막지 않도록 조용히 흡수한다.
"""

import logging
from collections.abc import Awaitable, Callable

from persona_agent.config import Settings
from persona_agent.llm import chat as default_llm_chat
from persona_agent.memory.indexer import EmbedFn
from persona_agent.memory.memory_writer import WriteResult, write
from persona_agent.memory.proposal import MemoryProposal
from persona_agent.memory.retriever import Retriever
from persona_agent.state import Message

logger = logging.getLogger(__name__)

# 추출 결과가 "기억할 사실 없음"임을 나타내는 응답 — 대소문자·공백 변형은 비교 전 정규화한다.
_NO_FACTS_MARKERS = ("없음", "none", "해당 없음", "해당사항 없음")

_TITLE_MAX_LEN = 24

_EXTRACTION_INSTRUCTION = (
    "다음은 사용자와 어시스턴트의 대화 기록이다. 이 대화에서 다음 세션에도 기억해 두면 "
    "좋을 장기 기억할 만한 사실(개인정보·선호·약속·성향 등)만 골라 한 줄에 하나씩 "
    "간결한 문장으로 나열하라. 그런 사실이 전혀 없으면 다른 말 없이 '없음'이라고만 답하라."
)

LlmChatFn = Callable[[list[Message], Settings], Awaitable[str]]


def _format_transcript(messages: list[Message]) -> str:
    """대화 히스토리를 `role: content` 줄 목록의 평문 텍스트로 직렬화한다."""
    return "\n".join(f"{message.role}: {message.content}" for message in messages)


def _strip_bullet(line: str) -> str:
    """줄 앞의 불릿·번호 마커(`-`·`*`·`1.` 등)를 제거한다."""
    stripped = line.strip()
    for prefix in ("- ", "* ", "• "):
        if stripped.startswith(prefix):
            return stripped[len(prefix) :].strip()
    # "1. 사실" 형태의 번호 마커 제거
    head, sep, rest = stripped.partition(".")
    if sep and head.strip().isdigit():
        return rest.strip()
    return stripped


def _is_no_facts(line: str) -> bool:
    """줄 하나가 '기억할 사실 없음' 응답인지 판정한다."""
    normalized = line.strip().strip(".。 ").lower()
    return normalized in _NO_FACTS_MARKERS


def parse_extraction_response(response: str) -> list[str]:
    """LLM 추출 응답 텍스트를 사실 문장 리스트로 파싱한다.

    빈 줄·불릿/번호 마커·'없음' 응답을 걸러내고 실제 사실 문장만 남긴다.
    """
    facts: list[str] = []
    for raw_line in response.splitlines():
        if not raw_line.strip():
            continue
        line = _strip_bullet(raw_line)
        if not line or _is_no_facts(line):
            continue
        facts.append(line)
    return facts


def _make_title(fact: str) -> str:
    """사실 문장에서 위키 문서 제목(slug 생성 근거)을 짧게 만든다."""
    if len(fact) <= _TITLE_MAX_LEN:
        return fact
    return fact[:_TITLE_MAX_LEN].rstrip() + "…"


async def consolidate(
    messages: list[Message],
    settings: Settings,
    llm_chat: LlmChatFn | None = None,
    retriever: Retriever | None = None,
    embed_fn: EmbedFn | None = None,
) -> list[WriteResult]:
    """대화 히스토리에서 장기 기억할 사실을 추출해 위키에 기록한다.

    세션 종료 시 1회 호출한다(매 턴 아님). LLM 호출·파싱이 실패하거나 추출 결과가
    없으면 아무것도 기록하지 않고 빈 리스트를 반환한다 — 이 함수가 세션 종료 절차를
    막아서는 안 된다.

    `embed_fn` 미주입 시 인덱싱은 실 BGE-M3 임베더를 지연 사용한다(운영 기본값).
    테스트에서는 무거운 실 임베딩 로드를 피하기 위해 결정론 stub을 주입한다 — `retriever`도
    같은 stub으로 구성해야 중복 검사·인덱싱이 동일 임베딩 공간에서 일관되게 동작한다.
    """
    if not messages:
        return []

    chat_fn = llm_chat or default_llm_chat
    extraction_prompt = Message(
        role="user",
        content=f"{_EXTRACTION_INSTRUCTION}\n\n---\n{_format_transcript(messages)}",
    )

    try:
        response = await chat_fn([extraction_prompt], settings)
    except Exception:
        logger.exception("기억 승격 추출 중 LLM 호출 실패 — 이번 세션 승격을 건너뜀")
        return []

    try:
        facts = parse_extraction_response(response)
    except Exception:
        logger.exception("기억 승격 추출 응답 파싱 실패 — 이번 세션 승격을 건너뜀")
        return []

    if not facts:
        return []

    lookup = retriever or Retriever(settings.index_db, embed_fn=embed_fn)
    results: list[WriteResult] = []
    for fact in facts:
        proposal = MemoryProposal(
            namespace="memory",
            title=_make_title(fact),
            body=fact,
            source_turn="consolidation",
        )
        result = write(
            proposal,
            settings.wiki_dir,
            nearest_lookup=lookup.nearest,
            index_db=settings.index_db,
            embed_fn=embed_fn,
        )
        results.append(result)

    return results
