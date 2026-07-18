"""라우터 rule-first 분류 + LLM 폴백 경로 테스트 (mock 결정론)."""

import pytest

from persona_agent.config import Settings
from persona_agent.router import classify


@pytest.mark.asyncio
async def test_delegate_signal_routes_to_delegate_with_rule_source():
    """delegate 신호 키워드가 있으면 route=delegate, source=rule로 판정한다."""
    settings = Settings(app_mode="mock")
    route, confidence, source = await classify("파이썬 함수 하나 짜줘", settings)
    assert route == "delegate"
    assert source == "rule"
    assert confidence >= settings.route_confidence_threshold


@pytest.mark.asyncio
async def test_retrieve_signal_routes_to_retrieve():
    """retrieve 신호 키워드가 있으면 route=retrieve로 판정한다."""
    settings = Settings(app_mode="mock")
    route, confidence, source = await classify("저번에 얘기한 거 기억나?", settings)
    assert route == "retrieve"
    assert confidence >= settings.route_confidence_threshold


@pytest.mark.asyncio
async def test_no_signal_defaults_to_chat():
    """delegate·retrieve 신호가 모두 없으면 route=chat으로 판정한다."""
    settings = Settings(app_mode="mock")
    route, confidence, source = await classify("오늘 날씨 좋다", settings)
    assert route == "chat"
    assert source == "rule"


@pytest.mark.asyncio
async def test_ambiguous_signal_falls_back_to_llm():
    """delegate·retrieve 신호가 동시에 매칭되면 신뢰도 미달로 LLM 폴백(mock)한다."""
    settings = Settings(app_mode="mock")
    # "기억"(retrieve)과 "코드"(delegate) 동시 매칭 — 애매한 케이스
    route, confidence, source = await classify("저번에 짜준 코드 기억나?", settings)
    assert source == "llm"
    assert confidence < settings.route_confidence_threshold
    assert route in ("chat", "retrieve", "delegate")


@pytest.mark.asyncio
async def test_task_signal_routes_to_task_with_rule_source():
    """task 신호 키워드(할일 추가)가 있으면 route=task, source=rule로 판정한다."""
    settings = Settings(app_mode="mock")
    route, confidence, source = await classify("할일 추가해줘: 우유 사기", settings)
    assert route == "task"
    assert source == "rule"
    assert confidence >= settings.route_confidence_threshold


@pytest.mark.asyncio
async def test_task_list_signal_routes_to_task():
    """task 목록 신호가 있으면 route=task로 판정한다."""
    settings = Settings(app_mode="mock")
    route, confidence, source = await classify("할일 목록 보여줘", settings)
    assert route == "task"
    assert source == "rule"


@pytest.mark.asyncio
async def test_task_complete_signal_routes_to_task():
    """task 완료 신호가 있으면 route=task로 판정한다."""
    settings = Settings(app_mode="mock")
    route, confidence, source = await classify("우유 사기 끝냈어", settings)
    assert route == "task"
    assert source == "rule"


@pytest.mark.asyncio
async def test_persona_directive_signal_routes_to_persona_with_rule_source():
    """정체성 단언 신호("너는 X야")가 있으면 route=persona, source=rule로 판정한다."""
    settings = Settings(app_mode="mock")
    route, confidence, source = await classify("너는 나비야", settings)
    assert route == "persona"
    assert source == "rule"
    assert confidence >= settings.route_confidence_threshold


@pytest.mark.asyncio
async def test_ocean_directive_signal_routes_to_persona():
    """OCEAN 조정 명시 요청("좀 더 활발하게")도 route=persona로 판정한다."""
    settings = Settings(app_mode="mock")
    route, confidence, source = await classify("좀 더 활발하게 해줘", settings)
    assert route == "persona"
    assert source == "rule"


@pytest.mark.asyncio
async def test_route_confidence_threshold_is_configurable():
    """임계값을 낮추면 애매한 케이스도 rule로 확정되는지 확인한다."""
    settings = Settings(app_mode="mock", route_confidence_threshold=0.1)
    route, confidence, source = await classify("저번에 짜준 코드 기억나?", settings)
    assert source == "rule"
    assert route == "delegate"
