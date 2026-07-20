# devui — 로컬 테스트용 채팅 + 감정 모니터

`persona_agent` 그래프를 HTTP로 감싼 **개발용 하네스**다. 프로덕션 UI가 아니며,
카카오톡풍 채팅 화면 옆에 페르소나(OCEAN·정체성)와 감정(VAD emotion/mood) 상태를
매 턴 실시간으로 보여준다.

## 실행 (real 모드 — vLLM 필요)

vLLM을 먼저 기동한다.

```bash
docker compose -f infra/docker-compose.yml up -d
```

vLLM 헬스체크가 끝나면 devui 서버를 띄운다.

```bash
uv sync
uv run uvicorn devui.server:app --port 8800
```

브라우저에서 http://localhost:8800 접속.

## 실행 (mock 모드 — UI만 확인, LLM 미호출)

vLLM 없이 화면·라우팅·감정 엔진 결정론 경로만 볼 때 사용한다.

```bash
APP_MODE=mock uv run uvicorn devui.server:app --port 8800
```

## 환경 변수

- `DEVUI_PORT` — `server.py`를 직접 `python -m` 실행할 때의 포트(디폴트 8800). `uvicorn devui.server:app --port <N>`으로 띄울 땐 uvicorn의 `--port`가 우선한다.
- 그 외(`APP_MODE`·`PERSONA_LLM_BASE_URL`·`PERSONA_WIKI_DIR` 등)는 `persona_agent.config.load_settings()`가 읽는 값을 그대로 따른다.

## 참고

- 세션은 **프로세스 전역 단일 슬롯**(1인 로컬 테스트 전제) — 여러 브라우저 탭이 같은 대화를 공유한다.
- 우측 패널의 "직전 appraisal 근거"는 감정 해석 LLM이 남긴 디버그용 한 문장이며, 사용자에게 보이는 응답에는 주입되지 않는다.
- 리셋 버튼은 `persona.md`를 다시 로드하고 감정 상태·대화 히스토리를 초기화한다(저장된 persona.md 자체는 건드리지 않음).
