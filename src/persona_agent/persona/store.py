"""persona.md load/save — `memory.memory_writer` 기억 파이프라인 재사용.

신규 저장 컴포넌트를 만들지 않는다. `memory_writer.write()`(validator 4검사 → 위키 로컬
git 커밋)를 그대로 호출해 `memory/persona.md` 단일 문서를 쓴다. `WikiDocument`의
frontmatter는 기억 문서 공통 필드(id·namespace·lifecycle 등)만 가지므로, 정체성 필드
(display_name·occupation·honorific·speech_style·ocean)는 `body` 안에 자체 flat
key:value 블록 + 서술 텍스트로 인코딩한다.
"""

from persona_agent.memory import memory_writer, wiki_store
from persona_agent.memory.indexer import EmbedFn
from persona_agent.memory.proposal import MemoryProposal
from persona_agent.persona.directive import PersonaDirective
from persona_agent.state import OceanTrait, PersonaState

PERSONA_NAMESPACE = "memory"
PERSONA_TITLE = "persona"

_OCEAN_FIELDS = ("openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism")


def _derive_tone_directive(speech_style: str) -> str:
    """`speech_style` 서술로부터 대화 노드가 주입할 톤 지시문 문장을 파생시킨다."""
    return f"{speech_style}로 답한다."


def _serialize_body(persona: PersonaState) -> str:
    """`PersonaState`를 flat key:value 블록 + 서술 텍스트로 직렬화한다 (persona.md body)."""
    lines = [
        f"display_name: {persona.display_name}",
        f"occupation: {persona.occupation}",
        f"honorific: {persona.honorific}",
        f"speech_style: {persona.speech_style}",
    ]
    for field in _OCEAN_FIELDS:
        lines.append(f"ocean_{field}: {getattr(persona.ocean, field)}")
    fields_block = "\n".join(lines)
    narrative = f"{persona.display_name or '(무명, 온보딩 전)'} — {persona.speech_style}"
    return f"{fields_block}\n\n{narrative}"


def _parse_body(body: str) -> PersonaState:
    """persona.md body 텍스트를 `PersonaState`로 파싱한다. 누락 필드는 디폴트로 채운다."""
    fields_block = body.split("\n\n", 1)[0]
    fields: dict[str, str] = {}
    for line in fields_block.splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        fields[key.strip()] = value.strip()

    ocean_kwargs: dict[str, float] = {}
    for field in _OCEAN_FIELDS:
        raw = fields.get(f"ocean_{field}")
        if raw:
            try:
                ocean_kwargs[field] = float(raw)
            except ValueError:
                pass  # 파싱 실패 시 해당 특성은 디폴트(0.5) 유지

    speech_style = fields.get("speech_style") or PersonaState.model_fields["speech_style"].default

    return PersonaState(
        display_name=fields.get("display_name", ""),
        occupation=fields.get("occupation", ""),
        honorific=fields.get("honorific", ""),
        speech_style=speech_style,
        ocean=OceanTrait(**ocean_kwargs),
        tone_directive=_derive_tone_directive(speech_style),
    )


def load(wiki_dir: str) -> PersonaState:
    """`memory/persona.md`를 로드한다. 없으면 디폴트(무명·중립) `PersonaState`를 반환한다."""
    slug = wiki_store.slugify(PERSONA_TITLE)
    doc = wiki_store.read_document(wiki_dir, PERSONA_NAMESPACE, slug)
    if doc is None:
        return PersonaState()
    return _parse_body(doc.body)


def apply_directive(
    wiki_dir: str,
    directive: PersonaDirective,
    *,
    index_db: str | None = None,
    embed_fn: EmbedFn | None = None,
) -> PersonaState:
    """directive를 현재 persona에 병합해 기억 파이프라인으로 저장하고 갱신된 상태를 반환한다.

    OCEAN은 `directive.kind == "ocean"`(사용자 명시 요청)일 때만 조정하고, 조정값은
    `[0,1]`로 클리핑한다. `ocean_value`(절대값 직접 지정)가 있으면 그 값을 그대로
    클리핑해 적용하고, 없으면 `ocean_delta`(상대 조정)를 현재값에 더해 클리핑한다.
    `speech_style`이 바뀌면 `tone_directive`도 함께 재계산한다.

    `index_db`를 지정하면 `memory_writer.write()`가 persona.md를 증분 인덱싱해,
    직후 질의부터 갱신된 정체성이 회상 가능하게 한다(`None`이면 인덱싱 생략 —
    하위호환).
    """
    current = load(wiki_dir)
    updates: dict = {}

    if directive.display_name:
        updates["display_name"] = directive.display_name
    if directive.honorific:
        updates["honorific"] = directive.honorific
    if directive.speech_style:
        updates["speech_style"] = directive.speech_style
    if directive.ocean_trait and directive.ocean_value is not None:
        new_value = min(1.0, max(0.0, directive.ocean_value))
        updates["ocean"] = current.ocean.model_copy(update={directive.ocean_trait: new_value})
    elif directive.ocean_trait and directive.ocean_delta is not None:
        current_value = getattr(current.ocean, directive.ocean_trait)
        new_value = min(1.0, max(0.0, current_value + directive.ocean_delta))
        updates["ocean"] = current.ocean.model_copy(update={directive.ocean_trait: new_value})

    updated = current.model_copy(update=updates)
    if "speech_style" in updates:
        updated = updated.model_copy(
            update={"tone_directive": _derive_tone_directive(updated.speech_style)}
        )

    proposal = MemoryProposal(
        namespace=PERSONA_NAMESPACE,
        title=PERSONA_TITLE,
        body=_serialize_body(updated),
        source_turn=f"persona_directive: {directive.raw_text}",
    )
    memory_writer.write(proposal, wiki_dir, index_db=index_db, embed_fn=embed_fn)
    return updated
