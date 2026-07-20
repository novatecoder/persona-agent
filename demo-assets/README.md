# persona-agent — 시연 자산 (Demo Assets)

> 완전 오프라인에서 동작하는 **개인 AI 동반자** 프로토타입의 시연 자료 모음.
> 스크린샷·녹화·GIF와 각 자산이 무엇을 보여주는지 설명한다. (실개인정보 없음 — 전부 더미 데이터)

---

## 한 줄 소개

캐릭터(페르소나)가 최상위에서 대화·감정·기억을 소유하는 LangGraph 오케스트레이터.
런타임에 인터넷을 쓰지 않는다 — 대화 LLM은 로컬 vLLM(EXAONE), 기억은 로컬 md 위키,
감정은 LLM 밖의 결정론적 엔진이 계산한다. 코딩 같은 태스크는 하위 코딩 에이전트(pi)에 위임한다.

## 기술 하이라이트 (포트폴리오용)

- **LangGraph 자작 오케스트레이터** — router → 감정 갱신 → 분기(chat·retrieve·delegate·task·persona) 상태 그래프
- **결정론적 감정 엔진(사이드카)** — VAD(valence·arousal·dominance) 연속 상태 + 축별 시간 감쇠(half-life). 감정 *상태*는 엔진이 결정론으로 유지하고, 매 턴 *해석*(mood-congruent appraisal)만 LLM이 담당 → 같은 말도 기분에 따라 다르게 받아들임
- **로컬 vLLM 서빙** — EXAONE 3.5 7.8B AWQ, 단일 모델 멀티롤(시스템 프롬프트로 역할 분리)
- **하이브리드 RAG 기억** — md 위키 정본 + 파생 인덱스(SQLite FTS5 + sqlite-vec, BGE-M3 임베딩 CPU, RRF 융합). 기억 쓰기는 검증기 → git 커밋으로 감사 추적
- **하위 에이전트 위임** — 코딩 태스크를 pi(JSONL RPC)에 위임하고 결과를 캐릭터 톤으로 보고
- **오프라인 우선** — 개인 대화·기억이 원격에 올라가지 않음

## 데모 자산 목록

두 가지 시연을 같은 8턴 시나리오로 녹화했다 — **브라우저**(devui, 감정 게이지 시각화)와 **터미널**(감정 수치 readout + 로컬 md/git 노출).

| 자산 | 경로 | 무엇을 보여주나 |
|------|------|----------------|
| 브라우저 영상 | `rec/browser.mp4` (원본 `rec/browser.webm`) | 카톡풍 채팅 + 우측 감정/페르소나 게이지가 매 턴 갱신. 34초 |
| 브라우저 GIF | `gif/browser.gif` | 위 영상의 GIF(760px·1.5배속) — README 임베드용 |
| 터미널 영상 | `rec/terminal.cast` (asciinema) | 응답 + `valence`·`평가근거` readout, 기억 md/`git log` 노출, pi 위임. 대화 구간 32초 |
| 터미널 GIF | `gif/terminal.gif` | 위 cast의 GIF |
| 스크린샷 | `shots/01_start.png` … `shots/06_delegate.png` | 아래 "샷 목록" 참조 |

### 샷 목록 (브라우저, 핵심 장면)

| # | 파일 | 장면 |
|---|------|------|
| 1 | `shots/01_start.png` | 무명 상태 초기 화면(빈 채팅 + 중립 게이지) |
| 2 | `shots/02_naming.png` | `너는 나비야` → 페르소나 패널 이름=나비 갱신 |
| 3 | `shots/03_emotion_down.png` | `발표 망침`·`너 별로다` → emotion valence 음성(게이지 좌측), 상처받은 톤 |
| 4 | `shots/04_emotion_up.png` | `고마워` → valence 회복(게이지 우측), 밝은 톤 |
| 5 | `shots/05_memory.png` | 커피 취향 정확 회상(시드된 로컬 기억) |
| 6 | `shots/06_delegate.png` | 피보나치 코드 위임 결과 + "차분히 다정하게 … 처리했어요" 캐릭터 톤 |

## 데모 포인트 4가지 (관전 포인트)

1. **감정 상태에 따라 톤이 변한다** — 화면 오른쪽 상태 readout의 `valence`·`평가근거`를 보라. 같은 위로도 기분이 좋을 때와 나쁠 때 다르게 반응한다.
2. **기억이 로컬 md에 남고 다음 대화에서 참조된다** — 미리 시드한 기억을 자연스러운 질문("저번에 …")에 정확히 회상하고, 그 근거가 로컬 md 파일 + git 커밋으로 존재함을 보여준다.
3. **코딩 태스크를 하위 에이전트에 위임한다** — 캐릭터가 직접 코드를 짜는 게 아니라 pi에 위임하고, 받은 결과를 자기 톤으로 전달한다.
4. **완전 오프라인** — 대화 LLM·기억·감정 계산·코딩 위임까지 전부 로컬. 런타임 네트워크 0.

## 재현 방법

```bash
# 1) 로컬 vLLM(EXAONE) 기동 (레포 루트에서)
docker compose -f infra/docker-compose.yml up -d
curl -fsS http://localhost:8000/v1/models   # 헬스체크

# 2) pi provider 링크 (코딩 위임용)
ln -sf "$(pwd)/pi-config/models.json" ~/.pi/agent/models.json

# 3-A) 터미널 시연 (격리 데모 위키로 리셋·시드·재생, 사람 입력 없음)
uv run python demo-assets/demo_runner.py

# 3-B) 브라우저 시연 (헤드리스) — 기억 시드 → devui 기동 → 자동 재생·녹화
uv run python demo-assets/seed_browser.py
BW="$(pwd)/demo-assets/demo-wiki-browser"
APP_MODE=real PERSONA_WIKI_DIR="$BW" PERSONA_INDEX_DB="$BW/.index/wiki.db" \
  uv run uvicorn devui.server:app --port 8800 &   # devui 기동
uv run python demo-assets/play_demo.py            # 헤드리스 크롬 녹화 → rec/·shots/
```

재녹화(에셋 갱신) 명령:

```bash
# 터미널: cast + gif
uv run asciinema rec --overwrite -c "uv run python demo-assets/demo_runner.py" demo-assets/rec/terminal.cast
agg --speed 1.5 --theme monokai demo-assets/rec/terminal.cast demo-assets/gif/terminal.gif
# 브라우저: webm → mp4 + gif
ffmpeg -y -i demo-assets/rec/browser.webm -c:v libx264 -pix_fmt yuv420p demo-assets/rec/browser.mp4
ffmpeg -y -i demo-assets/rec/browser.webm -vf "setpts=0.66*PTS,fps=10,scale=760:-1:flags=lanczos" demo-assets/gif/browser.gif
```

- 격리: 터미널 시연은 `demo-assets/demo-wiki/`, 브라우저 시연은 `demo-assets/demo-wiki-browser/`(둘 다 더미)만 쓰고 실제 위키를 건드리지 않는다. 매 실행 리셋되어 재현 가능(`.gitignore` 처리).
- 페이스: 터미널 `DEMO_PACE=<초>`, 브라우저 `PLAY_PACE_MS=<밀리초>`.
- 도구: `asciinema`·`playwright`(dev 그룹), `agg`·`ffmpeg`(시스템). Playwright는 최초 `uv run playwright install chromium` 필요.

## 기술 스택

Python · LangGraph · vLLM(EXAONE 3.5 7.8B AWQ) · SQLite(FTS5)+sqlite-vec · BGE-M3 · pi(코딩 에이전트) · uv

## 주의

- 모든 대화·기억은 **더미**다(시연용). 실개인정보 없음.
- EXAONE AWQ 특성상 간헐적 오타·이모지가 섞일 수 있다(모델 품질, 로직 무관).
