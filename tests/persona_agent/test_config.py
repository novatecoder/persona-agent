"""`config.load_settings`의 `PERSONA_SESSION_PATH` env 반영 테스트."""

from pathlib import Path

from persona_agent.config import load_settings


def test_session_path_defaults_under_wiki_dir(monkeypatch):
    """`PERSONA_SESSION_PATH` 미설정 시 `<wiki_dir>/.session/session.json`이 디폴트다."""
    monkeypatch.delenv("PERSONA_SESSION_PATH", raising=False)
    monkeypatch.setenv("PERSONA_WIKI_DIR", "/tmp/my-wiki")

    settings = load_settings()

    assert settings.session_path == str(Path("/tmp/my-wiki") / ".session" / "session.json")


def test_session_path_reads_from_env(monkeypatch):
    """`PERSONA_SESSION_PATH`가 설정되면 그 값을 그대로 사용한다."""
    monkeypatch.setenv("PERSONA_SESSION_PATH", "/tmp/custom/session.json")

    settings = load_settings()

    assert settings.session_path == "/tmp/custom/session.json"


def test_knowledge_dir_defaults_to_none(monkeypatch):
    """`PERSONA_KNOWLEDGE_DIR` 미설정 시 knowledge_dir은 None이다.

    knowledge 없이도 정상 동작해야 한다(오프라인 환경 대응).
    """
    monkeypatch.delenv("PERSONA_KNOWLEDGE_DIR", raising=False)

    settings = load_settings()

    assert settings.knowledge_dir is None


def test_knowledge_dir_reads_from_env(monkeypatch):
    """`PERSONA_KNOWLEDGE_DIR`가 설정되면 그 값을 그대로 사용한다."""
    monkeypatch.setenv("PERSONA_KNOWLEDGE_DIR", "/tmp/company-wiki")

    settings = load_settings()

    assert settings.knowledge_dir == "/tmp/company-wiki"


def test_retrieve_threshold_defaults_to_035(monkeypatch):
    """`PERSONA_RETRIEVE_THRESHOLD` 미설정 시 디폴트 0.35를 사용한다."""
    monkeypatch.delenv("PERSONA_RETRIEVE_THRESHOLD", raising=False)

    settings = load_settings()

    assert settings.retrieve_threshold == 0.35


def test_retrieve_threshold_reads_from_env(monkeypatch):
    """`PERSONA_RETRIEVE_THRESHOLD`가 설정되면 float으로 변환해 사용한다."""
    monkeypatch.setenv("PERSONA_RETRIEVE_THRESHOLD", "0.6")

    settings = load_settings()

    assert settings.retrieve_threshold == 0.6
