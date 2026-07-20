"""persona.store — memory/persona.md load/save (memory_writer 재사용) 테스트."""

from persona_agent.persona.directive import PersonaDirective
from persona_agent.persona.store import apply_directive, load


def test_load_returns_default_when_persona_md_missing(tmp_path):
    """persona.md가 없으면 디폴트(무명·중립) PersonaState를 반환하는지 검증한다."""
    persona = load(str(tmp_path))

    assert persona.display_name == ""
    assert persona.tone_directive == "친근하고 다정한 말투로 답한다."


def test_apply_directive_persists_display_name_and_survives_reload(tmp_path):
    """display_name 단언 저장 후 재로드하면 갱신된 값이 유지되는지 검증한다 (재기동 유지 DoD)."""
    directive = PersonaDirective(kind="identity", display_name="나비", raw_text="너는 나비야")

    updated = apply_directive(str(tmp_path), directive)
    assert updated.display_name == "나비"

    reloaded = load(str(tmp_path))
    assert reloaded.display_name == "나비"


def test_apply_directive_updates_existing_document_not_create_duplicate(tmp_path):
    """두 번째 단언이 새 문서가 아니라 같은 persona.md를 갱신하는지 검증한다."""
    first = PersonaDirective(kind="identity", display_name="나비", raw_text="너는 나비야")
    second = PersonaDirective(kind="identity", honorific="철수", raw_text="내 이름은 철수야")

    apply_directive(str(tmp_path), first)
    apply_directive(str(tmp_path), second)

    persona_files = list((tmp_path / "memory").glob("*.md"))
    assert len(persona_files) == 1

    reloaded = load(str(tmp_path))
    assert reloaded.display_name == "나비"
    assert reloaded.honorific == "철수"


def test_apply_directive_speech_style_updates_tone_directive(tmp_path):
    """speech_style 단언이 tone_directive도 함께 파생 갱신하는지 검증한다."""
    directive = PersonaDirective(
        kind="identity", speech_style="편하고 친근한 반말투", raw_text="말 편하게 해줘"
    )

    updated = apply_directive(str(tmp_path), directive)

    assert updated.tone_directive == "편하고 친근한 반말투로 답한다."


def test_ocean_unchanged_without_explicit_ocean_directive(tmp_path):
    """identity 단언만으로는 OCEAN 시드값이 변경되지 않는지 검증한다 (DoD)."""
    directive = PersonaDirective(kind="identity", display_name="나비", raw_text="너는 나비야")

    updated = apply_directive(str(tmp_path), directive)

    assert updated.ocean.extraversion == 0.5
    assert updated.ocean.openness == 0.5


def test_ocean_directive_adjusts_only_target_trait_and_clips(tmp_path):
    """OCEAN 조정 지시가 대상 특성만 바꾸고 [0,1] 범위로 클리핑되는지 검증한다."""
    directive = PersonaDirective(
        kind="ocean", ocean_trait="extraversion", ocean_delta=0.2, raw_text="좀 더 활발하게"
    )

    updated = apply_directive(str(tmp_path), directive)
    assert updated.ocean.extraversion == 0.7
    assert updated.ocean.openness == 0.5

    # 상한 클리핑 확인 — 반복 상향 조정이 1.0을 넘지 않는다.
    for _ in range(5):
        directive = PersonaDirective(
            kind="ocean", ocean_trait="extraversion", ocean_delta=0.2, raw_text="좀 더 활발하게"
        )
        updated = apply_directive(str(tmp_path), directive)

    assert updated.ocean.extraversion == 1.0


def test_ocean_value_directive_sets_absolute_value_and_clips(tmp_path):
    """ocean_value(절대값 직접 지정)가 대상 특성에 그대로 적용되고 [0,1]로 클리핑되는지 검증한다."""
    directive = PersonaDirective(
        kind="ocean",
        ocean_trait="conscientiousness",
        ocean_value=0.8,
        raw_text="성실성을 0.8로 해줘",
    )

    updated = apply_directive(str(tmp_path), directive)
    assert updated.ocean.conscientiousness == 0.8
    assert updated.ocean.openness == 0.5

    directive = PersonaDirective(
        kind="ocean",
        ocean_trait="conscientiousness",
        ocean_value=1.5,
        raw_text="성실성을 1.5로 해줘",
    )
    updated = apply_directive(str(tmp_path), directive)
    assert updated.ocean.conscientiousness == 1.0  # store에서도 [0,1] 클리핑 (이중 안전장치)


def test_ocean_value_directive_takes_priority_over_delta(tmp_path):
    """ocean_value와 ocean_delta가 동시에 있으면 ocean_value가 우선 적용되는지 검증한다."""
    directive = PersonaDirective(
        kind="ocean",
        ocean_trait="conscientiousness",
        ocean_value=0.9,
        ocean_delta=0.2,
        raw_text="성실성을 0.9로 해줘",
    )

    updated = apply_directive(str(tmp_path), directive)
    assert updated.ocean.conscientiousness == 0.9
