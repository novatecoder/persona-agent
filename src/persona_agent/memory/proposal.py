"""기억 write 파이프라인(proposal → validator → git commit)의 입력 스키마.

LLM·사용자는 위키 파일에 직접 쓰지 못하고, 이 `MemoryProposal`을 통해서만 기억 후보를
제안할 수 있다. 실제 기록 여부는 validator 4검사를 통과해야 결정된다.
"""

from typing import Literal

from pydantic import BaseModel, Field

Namespace = Literal["memory", "knowledge", "tasks"]
Lifecycle = Literal["persistent", "transient"]
Sensitivity = Literal["normal", "sensitive"]


class MemoryProposal(BaseModel):
    """기억·지식 후보 제안 1건.

    `source_turn`이 비어 있으면 사실성 근거가 없는 것으로 간주되어 write 파이프라인에서
    거부된다(hallucinated write 방지).
    """

    namespace: Namespace = Field(description="위키 네임스페이스 (memory|knowledge|tasks)")
    title: str = Field(description="사람이 읽는 제목 — 위키 파일 slug 생성 근거")
    body: str = Field(description="위키 문서 본문 (사람이 읽는 정본 텍스트)")
    source_turn: str | None = Field(
        default=None,
        description="사실성 근거가 되는 대화 턴 참조. 없으면 쓰기가 거부된다",
    )
    lifecycle: Lifecycle = Field(
        default="persistent", description="문서 생명주기 (persistent|transient)"
    )
    sensitivity: Sensitivity = Field(
        default="normal", description="민감도 플래그 — validator가 상향 조정할 수 있다"
    )
