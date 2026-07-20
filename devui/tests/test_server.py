"""devui/server.py 엔드포인트 테스트 — mock 모드 + 임시 wiki_dir로 격리한다.

devui는 `src/persona_agent` 패키지가 아닌 최상위 개발 도구라 `tests/`가 아닌
`devui/tests/`에 둔다. `devui.server`는 모듈 임포트 시점에 `create_app()`을
호출해 `app_mode`·`wiki_dir` 등을 1회 확정하므로, 임포트 이전에 환경변수를
설정해 vLLM 미기동(mock 모드) + 격리된 임시 디렉터리를 보장한다.
"""

import os
import tempfile

os.environ.setdefault("APP_MODE", "mock")
os.environ["PERSONA_WIKI_DIR"] = tempfile.mkdtemp(prefix="devui-test-wiki-")

from fastapi.testclient import TestClient  # noqa: E402 - 환경변수 설정 이후 임포트 필요

from devui.server import app  # noqa: E402 - 환경변수 설정 이후 임포트 필요

client = TestClient(app)


def test_persona_ocean_updates_trait_and_returns_updated_persona():
    """유효한 trait/value 요청은 200과 함께 갱신된 OCEAN 값을 반환한다."""
    res = client.post("/persona/ocean", json={"trait": "extraversion", "value": 0.9})

    assert res.status_code == 200
    body = res.json()
    assert body["persona"]["ocean"]["extraversion"] == 0.9


def test_persona_ocean_persists_across_reload():
    """조정값이 persona.md에 저장되어 세션 리셋(재로드) 후에도 유지되는지 검증한다."""
    res = client.post("/persona/ocean", json={"trait": "agreeableness", "value": 0.8})
    assert res.status_code == 200

    reset_res = client.post("/reset")
    assert reset_res.status_code == 200
    assert reset_res.json()["persona"]["ocean"]["agreeableness"] == 0.8


def test_persona_ocean_rejects_invalid_trait_key():
    """OCEAN 5종 키가 아닌 trait는 일관 에러 형식의 400을 반환한다."""
    res = client.post("/persona/ocean", json={"trait": "not_a_trait", "value": 0.5})

    assert res.status_code == 400
    detail = res.json()["detail"]
    assert detail["status"] == "error"
    assert "message" in detail and "detail" in detail


def test_persona_ocean_rejects_out_of_range_value():
    """0~1 범위를 벗어난 value는 일관 에러 형식의 400을 반환한다."""
    res = client.post("/persona/ocean", json={"trait": "openness", "value": 1.5})

    assert res.status_code == 400
    detail = res.json()["detail"]
    assert detail["status"] == "error"


def test_reset_response_includes_non_empty_affect_summary():
    """`/reset` 응답의 affect에 자연어 감정 요약(summary)이 포함되는지 검증한다."""
    res = client.post("/reset")

    assert res.status_code == 200
    summary = res.json()["affect"]["summary"]
    assert isinstance(summary, str)
    assert summary != ""
