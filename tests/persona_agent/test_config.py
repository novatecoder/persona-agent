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
