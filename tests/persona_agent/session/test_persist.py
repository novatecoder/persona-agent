"""세션(감정·대화) 디스크 지속 왕복 테스트 — 저장→경과시간→복원 감쇠 결정성."""

import json

from persona_agent.session.persist import MAX_HISTORY_MESSAGES, load_session, save_session
from persona_agent.state import AffectState, EmotionState, Message, VADState


def test_load_session_returns_none_when_file_missing(tmp_path):
    """세션 파일이 없으면 `load_session`은 None을 반환한다(디폴트 중립 상태로 시작)."""
    path = str(tmp_path / "session.json")

    result = load_session(path, now=1000.0)

    assert result is None


def test_save_then_load_round_trip_restores_messages(tmp_path):
    """저장 후 복원하면 대화 히스토리가 그대로 돌아온다(dt=0, 감쇠 영향 없음)."""
    path = str(tmp_path / "session.json")
    affect = AffectState(last_update_ts=1000.0)
    messages = [
        Message(role="user", content="안녕"),
        Message(role="assistant", content="안녕하세요"),
    ]

    save_session(path, affect, messages)
    restored = load_session(path, now=1000.0, clock=lambda: 1000.0)

    assert restored is not None
    restored_affect, restored_messages = restored
    assert [m.content for m in restored_messages] == ["안녕", "안녕하세요"]
    assert restored_affect.emotion.vad == affect.emotion.vad


def test_load_session_decays_emotion_by_elapsed_time(tmp_path):
    """저장 시점 이후 경과한 시간(dt)만큼 emotion이 baseline 쪽으로 감쇠된 채 복원된다."""
    path = str(tmp_path / "session.json")
    affect = AffectState(
        emotion=EmotionState(vad=VADState(valence=-0.8, arousal=0.6, dominance=0.0)),
        last_update_ts=0.0,
    )
    save_session(path, affect, [])

    # 저장 후 아주 긴 시간(사실상 재시작)이 경과했다고 가정 — baseline에 강하게 수렴해야 한다.
    restored = load_session(path, now=1_000_000.0, clock=lambda: 1_000_000.0)

    assert restored is not None
    restored_affect, _ = restored
    assert restored_affect.emotion.vad.valence > affect.emotion.vad.valence
    assert restored_affect.emotion.vad.arousal < affect.emotion.vad.arousal


def test_load_session_is_deterministic_for_same_now_and_clock(tmp_path):
    """동일 (저장 상태, now, clock) 입력을 두 번 로드하면 완전히 동일한 결과가 나온다."""
    path = str(tmp_path / "session.json")
    affect = AffectState(
        emotion=EmotionState(vad=VADState(valence=-0.5, arousal=0.3, dominance=0.0)),
        last_update_ts=100.0,
    )
    save_session(path, affect, [])

    result_1 = load_session(path, now=250.0, clock=lambda: 250.0)
    result_2 = load_session(path, now=250.0, clock=lambda: 250.0)

    assert result_1 is not None
    assert result_2 is not None
    assert result_1[0].emotion.vad == result_2[0].emotion.vad
    assert result_1[0].last_update_ts == result_2[0].last_update_ts


def test_load_session_without_last_update_ts_skips_decay(tmp_path):
    """저장된 affect에 last_update_ts가 없으면(과거 포맷) 감쇠 없이 그대로 복원한다."""
    path = str(tmp_path / "session.json")
    affect = AffectState(
        emotion=EmotionState(vad=VADState(valence=-0.5, arousal=0.3, dominance=0.0))
    )
    assert affect.last_update_ts is None
    save_session(path, affect, [])

    restored = load_session(path, now=999999.0, clock=lambda: 999999.0)

    assert restored is not None
    restored_affect, _ = restored
    assert restored_affect.emotion.vad == affect.emotion.vad


def test_save_session_creates_parent_directory(tmp_path):
    """부모 디렉토리가 없어도 `save_session`이 자동 생성한다."""
    path = str(tmp_path / "nested" / "dir" / "session.json")

    save_session(path, AffectState(), [])

    assert (tmp_path / "nested" / "dir" / "session.json").exists()


def test_save_session_trims_history_to_max_messages(tmp_path):
    """대화 히스토리가 상한을 넘으면 최근 `MAX_HISTORY_MESSAGES`건만 저장한다."""
    path = str(tmp_path / "session.json")
    messages = [Message(role="user", content=str(i)) for i in range(MAX_HISTORY_MESSAGES + 10)]

    save_session(path, AffectState(), messages)
    raw = json.loads((tmp_path / "session.json").read_text(encoding="utf-8"))

    assert len(raw["messages"]) == MAX_HISTORY_MESSAGES
    assert raw["messages"][-1]["content"] == str(MAX_HISTORY_MESSAGES + 9)


def test_load_session_returns_none_on_corrupt_json(tmp_path):
    """세션 파일이 손상된 JSON이면 예외 대신 None을 반환한다(디폴트 상태로 폴백)."""
    path = tmp_path / "session.json"
    path.write_text("이건 JSON이 아님 {", encoding="utf-8")

    result = load_session(str(path), now=1.0)

    assert result is None
