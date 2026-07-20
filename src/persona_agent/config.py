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
    index_db: str | None = None
    session_path: str | None = None
    knowledge_dir: str | None = None
    retrieve_threshold: float = 0.35

    def __post_init__(self) -> None:
        """`index_db`·`session_path`가 명시되지 않으면 `wiki_dir`에서 파생한다.

        직접 생성(`Settings(wiki_dir=...)`) 시에도 인덱스·세션 경로가 위키 경로를 따라가게
        해, 위키만 격리하고 인덱스는 기본 리터럴(실 레포 경로)로 새는 함정을 막는다
        (`load_settings`의 파생 규칙과 동일). 명시 전달 시엔 그 값을 그대로 존중한다.
        frozen dataclass라 `object.__setattr__`로 채운다.
        """
        if self.index_db is None:
            object.__setattr__(
                self, "index_db", str(Path(self.wiki_dir) / ".index" / "wiki.db")
            )
        if self.session_path is None:
            object.__setattr__(
                self, "session_path", str(Path(self.wiki_dir) / ".session" / "session.json")
            )

    @property
    def is_mock(self) -> bool:
        """현재 설정이 mock 모드인지 여부를 반환한다."""
        return self.app_mode == "mock"


def load_settings() -> Settings:
    """환경 변수에서 `Settings`를 로드한다.

    `APP_MODE`(mock|real, 디폴트 real) · `PERSONA_LLM_BASE_URL` · `PERSONA_LLM_MODEL` ·
    `ROUTE_CONFIDENCE_THRESHOLD` · `PERSONA_WIKI_DIR`(디폴트 `<레포 루트>/wiki`) ·
    `PERSONA_INDEX_DB`(디폴트 `<위키 루트>/.index/wiki.db`) ·
    `PERSONA_SESSION_PATH`(디폴트 `<위키 루트>/.session/session.json`) ·
    `PERSONA_KNOWLEDGE_DIR`(디폴트 미설정 — 설정 시 그 경로의 문서를 knowledge
    네임스페이스로 인덱싱) · `PERSONA_RETRIEVE_THRESHOLD`(디폴트 0.35 — 회상 주입
    코사인 유사도 임계값)를 읽는다. 값이 없으면 기본값을 사용한다.
    """
    app_mode = os.environ.get("APP_MODE", "real")
    if app_mode not in ("mock", "real"):
        app_mode = "real"
    wiki_dir = os.environ.get("PERSONA_WIKI_DIR", _default_wiki_dir())
    index_db = os.environ.get(
        "PERSONA_INDEX_DB", str(Path(wiki_dir) / ".index" / "wiki.db")
    )
    session_path = os.environ.get(
        "PERSONA_SESSION_PATH", str(Path(wiki_dir) / ".session" / "session.json")
    )
    knowledge_dir = os.environ.get("PERSONA_KNOWLEDGE_DIR") or None
    return Settings(
        app_mode=app_mode,  # type: ignore[arg-type]
        llm_base_url=os.environ.get("PERSONA_LLM_BASE_URL", "http://localhost:8000/v1"),
        llm_model=os.environ.get("PERSONA_LLM_MODEL", "exaone-3.5-7.8b-awq"),
        route_confidence_threshold=float(
            os.environ.get("ROUTE_CONFIDENCE_THRESHOLD", "0.5")
        ),
        wiki_dir=wiki_dir,
        index_db=index_db,
        session_path=session_path,
        knowledge_dir=knowledge_dir,
        retrieve_threshold=float(
            os.environ.get("PERSONA_RETRIEVE_THRESHOLD", "0.35")
        ),
    )
