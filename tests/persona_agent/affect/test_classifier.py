"""rule-first 이벤트 분류기 테스트."""

from persona_agent.affect.classifier import classify
from persona_agent.affect.deltas import EventType


def test_classify_praise_keyword():
    """칭찬 키워드가 PRAISE로 분류되는지 확인한다."""
    assert classify("오늘 진짜 잘했어!") == EventType.PRAISE


def test_classify_gratitude_keyword():
    """감사 키워드가 GRATITUDE로 분류되는지 확인한다."""
    assert classify("도와줘서 정말 고마워") == EventType.GRATITUDE


def test_classify_criticism_keyword():
    """비판 키워드가 CRITICISM으로 분류되는지 확인한다."""
    assert classify("그 대답은 좀 별로였어") == EventType.CRITICISM


def test_classify_frustration_keyword():
    """좌절 키워드가 FRUSTRATION으로 분류되는지 확인한다."""
    assert classify("진짜 답답하고 짜증나네") == EventType.FRUSTRATION


def test_classify_ambiguous_input_falls_back_to_neutral():
    """매칭 키워드가 없는 애매한 입력은 NEUTRAL로 폴백하는지 확인한다."""
    assert classify("오늘 날씨 어때?") == EventType.NEUTRAL


def test_classifier_module_does_not_import_llm():
    """분류기 모듈이 LLM 클라이언트를 import하지 않는지(결정론 사이드카) 확인한다."""
    import persona_agent.affect.classifier as classifier_module

    source_path = classifier_module.__file__
    with open(source_path, encoding="utf-8") as f:
        source = f.read()
    assert "persona_agent.llm" not in source
    assert "llm_chat" not in source
