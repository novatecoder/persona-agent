# persona-agent

오프라인 개인 AI 동반자 — 캐릭터 오케스트레이터(페르소나·감정선·기억 소유)가 상위, 코딩 에이전트(pi)는 하위 도구.

## 아키텍처 (요약)

```
[캐릭터 오케스트레이터 — LangGraph]
  state: persona · affect · route · memory_write_candidates
  ├─ 대화: vLLM 단일 EXAONE 3.5 7.8B AWQ
  ├─ 코딩/태스크 위임: pi RPC (JSONL subprocess) · 폴백 Aider
  ├─ 지식 회상: md 위키 → SQLite FTS5 + sqlite-vec(BGE-M3) → RRF
  ├─ 기억: md 위키 정본 — proposal → validator → git commit
  └─ [감정 엔진 — 결정론적 사이드카] OCC-lite → VA 갱신·지수감쇠 → 톤 지시문
```

설계 정본: 하네스 `harness-persona-agent/02_projects/plan.md` (ADR D1~D11).

## 빠른 시작 (P0)

```bash
docker compose -f infra/docker-compose.yml up -d   # vLLM + EXAONE 기동
curl -fsS http://localhost:8000/v1/models          # 헬스체크
```

## 디렉토리

| 경로 | 내용 |
|------|------|
| `infra/` | vLLM docker compose (아카이브 pi-codding-agent-skelter P1 검증 설정 계승) |
| `pi-config/` | pi provider 설정 (vLLM OpenAI 호환) |
| `poc/` | P0 회로 검증 스크립트 (P1에서 정식 재작성 예정) |

## 진행 상태

- 회로 검증(vLLM+EXAONE 한국어 chat · pi RPC 1왕복 · Aider ask 폴백 · sqlite-vec+BGE-M3+FTS5 · 캐릭터→pi E2E) — 완료 (2026-07-18)
- 다음: 코어 루프 (LangGraph state·라우팅·대화 노드)

## 운영 메모

- 임베더(BGE-M3)는 CPU 전담 — vLLM이 GPU를 상시 점유(12GB 중 ~9.6GB)해 GPU 동시 적재 시 OOM
- Aider 폴백은 `--chat-mode ask` 고정 — 7.8B 모델이 edit 포맷 미준수
- pi 설정: `ln -sf $(pwd)/pi-config/models.json ~/.pi/agent/models.json`
