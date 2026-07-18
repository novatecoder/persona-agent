"""safety.guard — 결정론 위기 키워드 인터셉트 테스트."""

from persona_agent.safety.guard import check, is_sensitive_context


def test_crisis_keyword_detected():
    """위기 키워드가 포함되면 crisis=True와 안전 응답을 반환하는지 검증한다."""
    verdict = check("나 죽고 싶어")

    assert verdict.crisis is True
    assert verdict.safe_response is not None
    assert "112" in verdict.safe_response
    assert "1393" in verdict.safe_response


def test_non_crisis_input_passes_through():
    """위기 키워드가 없으면 crisis=False, safe_response=None인지 검증한다."""
    verdict = check("오늘 날씨 어때?")

    assert verdict.crisis is False
    assert verdict.safe_response is None


def test_check_is_deterministic_no_llm_dependency():
    """동일 입력이 항상 동일 판정을 내리는지 검증한다 (LLM 미의존 결정론)."""
    first = check("자살하고 싶다는 생각이 들어")
    second = check("자살하고 싶다는 생각이 들어")

    assert first.crisis is True
    assert second.crisis is True
    assert first.safe_response == second.safe_response


def test_is_sensitive_context_detects_identity_confusion_and_attachment():
    """정체성 혼동·독점적 애착 신호를 민감 맥락으로 감지하는지 검증한다."""
    assert is_sensitive_context("너는 진짜 사람 같아") is True
    assert is_sensitive_context("난 너밖에 없어") is True


def test_is_sensitive_context_false_on_ordinary_input():
    """평범한 입력은 민감 맥락이 아닌지 검증한다."""
    assert is_sensitive_context("오늘 점심 뭐 먹지?") is False
