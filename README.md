# persona-agent

오프라인에서 도는 **개인 AI 동반자**. 감정선을 가진 캐릭터가 상위에서 대화·기억·일정을 관리하고, 코딩 같은 태스크는 하위 코딩 에이전트(pi)에 위임한다. 런타임에 인터넷을 쓰지 않는다 — 지식·기억은 전부 로컬 md 위키에 있고, 대화용 LLM도 로컬 vLLM으로 서빙한다.

---

## 데모

![persona-agent 브라우저 시연](demo-assets/gif/browser.gif)

카톡풍 채팅(왼쪽)에 말을 걸면 오른쪽 패널의 **감정(VAD)·페르소나 상태가 실시간으로 바뀐다.** 같은 도발도 기분에 따라 다르게 받아들이고(기분 좋을 때 장난 / 나쁠 때 정색), 이름을 정하면 1인칭으로 자기 정체성을 소유한다. 시드된 기억을 로컬 md에서 회상하고, 코딩 태스크는 하위 에이전트(pi)에 위임한다 — 전부 오프라인.

- 브라우저 영상 `demo-assets/rec/browser.mp4` · 터미널 시연 GIF `demo-assets/gif/terminal.gif`
- 자산 설명·재현법: [`demo-assets/README.md`](demo-assets/README.md)

---

## 1. 이게 뭔가 (개념·철학)

- **캐릭터가 주인, 도구는 하위**: 최상위는 페르소나·감정·기억을 소유한 LangGraph 오케스트레이터다. 코딩 에이전트(pi)는 이 캐릭터가 필요할 때 부르는 하위 도구일 뿐이다.
- **오프라인 우선**: 런타임 인터넷 차단. 대화 LLM은 로컬 vLLM(EXAONE), 지식/기억은 로컬 md 위키. 기억(개인정보)은 원격에 올라가지 않는다.
- **감정은 상태다**: 감정을 LLM에게 매번 물어보지 않는다. 이벤트로 변하고 시간이 지나면 가라앉는(감쇠) 결정론적 엔진이 감정을 계산하고, 그 결과가 대화 톤에 배어난다.
- **기억은 사람이 읽고 git이 감사한다**: 기억은 md 파일이 정본이고, 쓰기는 검증기를 거쳐 git 커밋으로 남는다. LLM이 파일에 직접 쓰지 못한다(기억 오염 방지).
- **페르소나는 대화로 자란다**: 이름·말투 같은 정체성은 미리 정하지 않고 대화로 설정된다("너는 나비야"). 새 PC에 코드만 받으면 기억이 비어 있어 온보딩부터 다시 시작한다.

---

## 2. 아키텍처

```
사용자 입력
   │
   ▼
[safety_gate]  위기 키워드면 여기서 안전 응답 후 종료 (라우팅·LLM 이전, 결정론)
   │ (비위기)
   ▼
[router]  rule-first 5분기 (애매하면 경량 LLM 1회 폴백)
   │
   ▼
[affect_update]  이벤트 분류 → 감정 엔진(VAD 갱신·감쇠) → 톤 지시문 산출
   │
   ├─ chat      → vLLM EXAONE 대화 (페르소나 톤 + 감정 톤 + 회상 컨텍스트 주입)
   ├─ retrieve  → 위키 하이브리드 검색(FTS5+벡터·RRF) → 컨텍스트로 chat
   ├─ delegate  → pi RPC 코딩 위임 → 결과를 페르소나 톤으로 보고
   ├─ task      → 일정/할일 md CRUD (add/list/complete)
   └─ persona   → 정체성 단언("너는 X야") → persona.md 갱신
```

- **대화 LLM**: vLLM 단일 EXAONE 3.5 7.8B AWQ (역할은 시스템 프롬프트로 분리)
- **감정 엔진**: LLM 밖의 결정론적 사이드카 (감정용 LLM 호출 0)
- **기억/지식**: md 위키 정본 + 파생 인덱스(SQLite FTS5 + sqlite-vec, BGE-M3 임베딩 CPU)
- **코딩 위임**: pi RPC (JSONL stdin/stdout subprocess), 폴백 Aider `--chat-mode ask`

설계 근거(ADR D1~D11)는 하네스 `harness-persona-agent/02_projects/plan.md`.

---

## 3. 핵심 개념

| 개념 | 설명 |
|------|------|
| **페르소나(persona)** | 정체성 사실(이름·직업·말투·호칭)은 대화로 갱신(가변). 기질(OCEAN)은 시드 고정, 명시 요청 시만 조정. `memory/persona.md`에 저장, 없으면 무명·중립 디폴트 + 온보딩 |
| **감정(affect)** | VAD(valence·arousal·dominance) 연속값. 이벤트(칭찬·비판·좌절…)로 변하고 지수 감쇠로 baseline 수렴. **축별 감쇠**: arousal(열기) 빨리 식고 valence(기분) 오래 감 → "화남→삐짐" 궤적. mood(τ≈12h) 별도 누적. 안전 관성: valence 극단 3턴 지속 시 강제 회귀 |
| **기억(memory)** | `wiki/memory/` md 문서. 쓰기 = proposal → validator(사실성·중복·생명주기) → git 커밋. 회상 = 하이브리드 검색 |
| **지식(knowledge)** | `wiki/knowledge/` md 문서 — Q&A 회상 대상 |
| **일정/할일(tasks)** | `wiki/tasks/` md 문서. 기억과 네임스페이스 격리 |
| **위임(delegate)** | 코딩·태스크를 pi에 위임하고 결과를 캐릭터 톤으로 보고 |
| **안전(safety)** | 온보딩 시 AI 정체성 투명 고지 + 독점 친밀감 억제·사용자 agency 존중(시스템 프롬프트). 위기 키워드 인터셉트는 제거됨(소유자 결정 — 개인 오프라인 동반자, 감정 표현 우선) |

---

## 4. 설치·기동

전제: `uv`, Docker(GPU), 로컬 pi. 모델·이미지 다운로드 시에만 온라인.
아래 명령은 모두 이 레포 루트(`06_repo/persona-agent/`)에서 실행한다.

```bash
# 1) 의존성
uv sync

# 2) vLLM + EXAONE 기동 (모델 로드 ~2분)
docker compose -f infra/docker-compose.yml up -d
curl -fsS http://localhost:8000/v1/models      # 헬스체크

# 3) pi provider 설정 링크 (코딩 위임용)
ln -sf "$(pwd)/pi-config/models.json" ~/.pi/agent/models.json

# 4) 대화 시작
uv run python -m persona_agent
```

> 임베더(BGE-M3)는 **CPU 전담**이다 — vLLM이 GPU를 상시 점유(12GB 중 ~9.6GB)하므로 GPU 동시 적재 시 OOM. 코드가 CPU로 고정한다.

---

## 5. 사용법 (CLI 예시)

`uv run python -m persona_agent` 실행 후 대화. 종료는 `/quit`.

| 입력 예시 | 라우팅 | 동작 |
|-----------|--------|------|
| `안녕, 오늘 좀 지쳤어` | chat | 감정 톤이 반영된 대화 응답 |
| `너는 나비야` | persona | 이름을 '나비'로 설정, `persona.md` 갱신 (재기동해도 유지) |
| `파이썬으로 피보나치 코드 짜줘` | delegate | pi에 위임 → 코드 결과를 캐릭터 톤으로 보고 |
| `저번에 말한 일정 뭐였지?` | retrieve | 위키 회상 → 관련 기억을 근거로 응답 |
| `우유 사기 할일 추가해줘` | task | 할일 생성 |
| `할일 목록 보여줘` / `우유 사기 완료했어` | task | 목록/완료 처리 |

**감정 반응 체험**: 같은 질문이라도 내부 감정 상태에 따라 응답 톤이 달라진다. 예) 계속
`별로다`·`실망이야`·`짜증나`로 약올리면 톤이 예민해지고(화남), 잠시 두면 가라앉아
시무룩해지며(삐짐), `잘했어`·`최고야`·`고마워`로 칭찬하면 다시 밝아진다. 첫 대화에서
`너는 <이름>야`로 이름을 정하면 이후(재기동 포함) 그 이름으로 유지된다.

> 회상(retrieve)은 위키에 쌓인 기억이 있을 때 동작한다 — 새로 시작하면 위키가 비어 있어
> 온보딩부터다(개인 대화는 원격에 올리지 않는 설계, 아래 §6).

---

## 6. 설정 (환경 변수)

`.env`가 아니라 프로세스 환경 변수로 읽는다. 전부 기본값이 있어 그대로도 동작한다.

| 변수 | 기본값 | 설명 |
|------|--------|------|
| `APP_MODE` | `real` | `mock`이면 vLLM·pi 등 외부 호출 없이 결정론 동작(테스트용) |
| `PERSONA_LLM_BASE_URL` | `http://localhost:8000/v1` | vLLM OpenAI 호환 엔드포인트 |
| `PERSONA_LLM_MODEL` | `exaone-3.5-7.8b-awq` | 서빙 모델명 |
| `ROUTE_CONFIDENCE_THRESHOLD` | `0.5` | rule 라우터 신뢰도 임계 — 미만이면 LLM 폴백 |
| `PERSONA_WIKI_DIR` | `<repo>/wiki` | 기억·지식·일정·페르소나 위키 루트 |
| `PERSONA_INDEX_DB` | `<wiki>/.index/wiki.db` | 파생 검색 인덱스(재생성 가능) |

### 위키 저장 정책 (중요)

- `wiki/`와 인덱스는 **코드 레포에 커밋하지 않는다**(`.gitignore`). **코드만 push**된다.
- 위키는 **자체 로컬 git 저장소**를 가진다(기억 쓰기 감사 추적용) — 원격 push 없음.
- 따라서 코드를 다른 PC에 clone하면 위키가 없어 **빈 상태로 새로 시작**한다(온보딩부터). 개인 대화가 원격에 올라가지 않는다.

---

## 7. 개발

```bash
uv run pytest                    # 전체 테스트 (mock 티어, 결정론)
APP_MODE=mock uv run pytest -q   # 명시 mock
uv run ruff check .              # 린트
```

- **테스트 티어**: `mock`(외부 호출 없이 결정론 — CI 게이트) / `real`(vLLM·pi·BGE-M3 실호출 — 통합 확인). 임베딩·LLM·시계는 주입 가능하게 설계돼 테스트에서 고정한다.
- **구조**: `src/persona_agent/` — `state`(상태 스키마) · `graph`(LangGraph 조립) · `router` · `llm` · `nodes/`(chat·retrieve·delegate·task·persona_update·safety_gate·affect_update) · `affect/`(감정 엔진) · `memory/`(기억·검색) · `tasks/` · `persona/` · `safety/` · `worker/pi_rpc` · `cli`.
- `poc/`는 초기 회로 검증 스크립트(참조용, 린트 제외).

---

## 8. 상태

코어 루프 · 기억 · 감정 엔진 · 도구 통합(위임·일정) · 페르소나 진화·안전 가드까지 구현 완료(2026-07-18). 감정·페르소나 파라미터는 제안 초기값 — 실사용 관찰로 튜닝 대상.
