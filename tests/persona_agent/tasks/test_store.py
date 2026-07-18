"""tasks.store — task CRUD·frontmatter 왕복·네임스페이스 격리 테스트."""

import subprocess

from persona_agent.tasks.store import complete_task, create_task, find_by_title, list_open


def test_create_task_writes_open_status_document(tmp_path):
    """create_task가 status=open frontmatter를 가진 md 문서를 생성한다."""
    doc = create_task(tmp_path, "우유 사기", due=None)

    assert doc.status == "open"
    assert doc.title == "우유 사기"
    assert doc.due is None
    assert doc.completed is None
    assert (tmp_path / "tasks" / f"{doc.id}.md").exists()


def test_create_task_commits_to_local_git(tmp_path):
    """create_task가 위키 로컬 git에 task: 커밋을 남긴다."""
    create_task(tmp_path, "우유 사기")

    result = subprocess.run(
        ["git", "log", "--oneline"], cwd=tmp_path, capture_output=True, text=True, check=True
    )
    assert "task:" in result.stdout


def test_list_open_returns_only_open_tasks(tmp_path):
    """list_open이 open 상태 task만 반환하고 done은 제외한다."""
    open_doc = create_task(tmp_path, "우유 사기")
    done_doc = create_task(tmp_path, "빨래 개기")
    complete_task(tmp_path, done_doc.id)

    open_tasks = list_open(tmp_path)

    ids = {doc.id for doc in open_tasks}
    assert open_doc.id in ids
    assert done_doc.id not in ids


def test_complete_task_updates_status_and_completed_ts(tmp_path):
    """complete_task가 status를 done으로 갱신하고 completed 시각을 채운다."""
    doc = create_task(tmp_path, "우유 사기")

    updated = complete_task(tmp_path, doc.id)

    assert updated is not None
    assert updated.status == "done"
    assert updated.completed is not None


def test_complete_task_missing_slug_returns_none(tmp_path):
    """존재하지 않는 slug를 완료 처리하려 하면 None을 반환한다."""
    create_task(tmp_path, "우유 사기")

    result = complete_task(tmp_path, "no-such-slug")

    assert result is None


def test_complete_task_is_idempotent(tmp_path):
    """이미 done인 task를 다시 완료 처리해도 커밋을 새로 만들지 않고 그대로 반환한다."""
    doc = create_task(tmp_path, "우유 사기")
    first = complete_task(tmp_path, doc.id)

    before = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=tmp_path, capture_output=True, text=True, check=True
    ).stdout

    second = complete_task(tmp_path, doc.id)

    after = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=tmp_path, capture_output=True, text=True, check=True
    ).stdout

    assert second.completed == first.completed
    assert before == after


def test_find_by_title_matches_substring(tmp_path):
    """find_by_title이 제목 부분 문자열로 open task를 찾는다."""
    create_task(tmp_path, "우유 사기")
    create_task(tmp_path, "빨래 개기")

    matches = find_by_title(tmp_path, "우유")

    assert len(matches) == 1
    assert matches[0].title == "우유 사기"


def test_create_task_does_not_touch_memory_namespace(tmp_path):
    """task 생성이 memory/ 네임스페이스 디렉토리를 만들지 않는다(네임스페이스 격리)."""
    create_task(tmp_path, "우유 사기")

    assert not (tmp_path / "memory").exists()
    assert (tmp_path / "tasks").exists()
