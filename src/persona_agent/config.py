"""환경 변수 기반 설정.

vLLM 접속 정보·라우팅 임계값·앱 모드(mock/real)를 env에서 읽어 단일 설정 객체로 노출한다.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

AppMode = Literal["mock", "real"]


def _default_wiki_dir() -> str:
    """위키 루트 기본 경로(`<레포 루트>/wiki`)를 계산한다.

    본 파일(`src/persona_agent/config.py`) 기준 두 단계 상위가 레포 루트다.
    """
    repo_root = Path(__file__).resolve().parents[2]
    return str(repo_root / "wiki")


@dataclass(frozen=True)
class Settings:
    """persona_agent 런타임 설정.

    env에서 읽은 값을 불변 dataclass로 고정한다. 테스트에서는 인스턴스를 직접 생성해 주입 가능.
    """

    app_mode: AppMode = "real"
    llm_base_url: str = "http://localhost:8000/v1"
    llm_model: str = "exaone-3.5-7.8b-awq"
    route_confidence_threshold: float = 0.5
    wiki_dir: str = "wiki"
    index_db: str = "wiki/.index/wiki.db"

    @property
    def is_mock(self) -> bool:
        """현재 설정이 mock 모드인지 여부를 반환한다."""
        return self.app_mode == "mock"


def load_settings() -> Settings:
    """환경 변수에서 `Settings`를 로드한다.

    `APP_MODE`(mock|real, 디폴트 real) · `PERSONA_LLM_BASE_URL` · `PERSONA_LLM_MODEL` ·
    `ROUTE_CONFIDENCE_THRESHOLD` · `PERSONA_WIKI_DIR`(디폴트 `<레포 루트>/wiki`) ·
    `PERSONA_INDEX_DB`(디폴트 `<위키 루트>/.index/wiki.db`)를 읽는다.
    값이 없으면 기본값을 사용한다.
    """
    app_mode = os.environ.get("APP_MODE", "real")
    if app_mode not in ("mock", "real"):
        app_mode = "real"
    wiki_dir = os.environ.get("PERSONA_WIKI_DIR", _default_wiki_dir())
    index_db = os.environ.get(
        "PERSONA_INDEX_DB", str(Path(wiki_dir) / ".index" / "wiki.db")
    )
    return Settings(
        app_mode=app_mode,  # type: ignore[arg-type]
        llm_base_url=os.environ.get("PERSONA_LLM_BASE_URL", "http://localhost:8000/v1"),
        llm_model=os.environ.get("PERSONA_LLM_MODEL", "exaone-3.5-7.8b-awq"),
        route_confidence_threshold=float(
            os.environ.get("ROUTE_CONFIDENCE_THRESHOLD", "0.5")
        ),
        wiki_dir=wiki_dir,
        index_db=index_db,
    )
