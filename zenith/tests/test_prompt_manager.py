from __future__ import annotations

import hashlib
import stat
from pathlib import Path

import pytest

from zenith_harness.prompt_manager import (
    MANAGED_BEGIN_PREFIX,
    MANAGED_END,
    normalize_prompt_body,
    prompt_sha256,
    render_managed_prompt,
    update_orchestrator_prompt,
)


def test_create_and_repeat_is_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "orchestrator_prompt.md"

    created = update_orchestrator_prompt(path, "current prompt\n")
    first = path.read_bytes()
    unchanged = update_orchestrator_prompt(path, "current prompt\n")

    assert created.status == "created"
    assert unchanged.status == "unchanged"
    assert path.read_bytes() == first
    assert MANAGED_BEGIN_PREFIX in first.decode()
    assert MANAGED_END in first.decode()
    assert prompt_sha256(normalize_prompt_body("current prompt\n")) in first.decode()


def test_refresh_preserves_user_text_outside_managed_block(tmp_path: Path) -> None:
    path = tmp_path / "orchestrator_prompt.md"
    outside_before = "user preface\r\n\r\n"
    outside_after = "user appendix\r\n"
    path.write_bytes(
        (outside_before + render_managed_prompt("old prompt") + outside_after).encode()
    )

    result = update_orchestrator_prompt(path, "new prompt")
    updated = path.read_bytes().decode()

    assert result.status == "updated"
    assert updated.startswith(outside_before)
    assert updated.endswith(outside_after)
    assert "new prompt" in updated
    assert "old prompt" not in updated


def test_modified_managed_body_is_skipped_without_force(tmp_path: Path) -> None:
    path = tmp_path / "orchestrator_prompt.md"
    path.write_text(render_managed_prompt("original").replace("original", "customized"))
    original = path.read_bytes()

    result = update_orchestrator_prompt(path, "new")

    assert result.status == "skipped"
    assert "modified" in result.detail
    assert path.read_bytes() == original
    assert not list(tmp_path.glob("*.bak.*"))


def test_force_backs_up_modified_block_and_preserves_outside_text(tmp_path: Path) -> None:
    path = tmp_path / "orchestrator_prompt.md"
    original = "preface\n" + render_managed_prompt("original") + "appendix\n"
    path.write_text(original.replace("original", "customized"))

    result = update_orchestrator_prompt(path, "new", force=True)

    assert result.status == "updated"
    assert result.backup_path is not None
    assert result.backup_path.read_text() == original.replace("original", "customized")
    assert path.read_text().startswith("preface\n")
    assert path.read_text().endswith("appendix\n")
    assert "new" in path.read_text()


def test_known_legacy_prompt_migrates_without_force(tmp_path: Path) -> None:
    path = tmp_path / "orchestrator_prompt.md"
    legacy = "known legacy prompt\n"
    path.write_text(legacy)
    legacy_hash = hashlib.sha256(legacy.encode()).hexdigest()

    result = update_orchestrator_prompt(
        path,
        "current prompt",
        legacy_hashes=frozenset({legacy_hash}),
    )

    assert result.status == "migrated"
    assert path.read_text() == render_managed_prompt("current prompt")


def test_unknown_unmarked_prompt_is_preserved_or_force_replaced(tmp_path: Path) -> None:
    path = tmp_path / "orchestrator_prompt.md"
    path.write_text("user-authored prompt\n")

    skipped = update_orchestrator_prompt(path, "current prompt")
    forced = update_orchestrator_prompt(path, "current prompt", force=True)

    assert skipped.status == "skipped"
    assert forced.status == "updated"
    assert forced.backup_path is not None
    assert forced.backup_path.read_text() == "user-authored prompt\n"
    assert path.read_text() == render_managed_prompt("current prompt")


def test_malformed_or_duplicate_markers_are_not_touched_without_force(
    tmp_path: Path,
) -> None:
    path = tmp_path / "orchestrator_prompt.md"
    malformed = f"{MANAGED_BEGIN_PREFIX}\nbody\n{MANAGED_END}\n{MANAGED_END}\n"
    path.write_text(malformed)

    result = update_orchestrator_prompt(path, "current prompt")

    assert result.status == "skipped"
    assert "malformed" in result.detail
    assert path.read_text() == malformed

    forced = update_orchestrator_prompt(path, "current prompt", force=True)
    assert forced.status == "updated"
    assert forced.backup_path is not None
    assert forced.backup_path.read_text() == malformed
    assert path.read_text() == render_managed_prompt("current prompt")


def test_current_unmarked_bundled_prompt_migrates(tmp_path: Path) -> None:
    path = tmp_path / "orchestrator_prompt.md"
    path.write_text("current prompt\n")

    result = update_orchestrator_prompt(path, "current prompt\n")

    assert result.status == "migrated"


@pytest.mark.parametrize("marker", [MANAGED_BEGIN_PREFIX, MANAGED_END])
def test_bundled_prompt_rejects_reserved_markers(marker: str) -> None:
    with pytest.raises(ValueError, match="reserved managed marker"):
        render_managed_prompt(f"safe text\n{marker}\n")


@pytest.mark.parametrize("dangling", [False, True])
def test_prompt_symlink_is_always_skipped(
    tmp_path: Path, dangling: bool
) -> None:
    target = tmp_path / "target.md"
    if not dangling:
        target.write_text("target prompt\n")
    path = tmp_path / "orchestrator_prompt.md"
    path.symlink_to(target)

    result = update_orchestrator_prompt(path, "current prompt", force=True)

    assert result.status == "skipped"
    assert "symlink" in result.detail
    assert path.is_symlink()
    if not dangling:
        assert target.read_text() == "target prompt\n"
    assert not list(tmp_path.glob("*.bak.*"))


def test_invalid_utf8_is_preserved_or_force_backed_up(tmp_path: Path) -> None:
    path = tmp_path / "orchestrator_prompt.md"
    original = b"\xff\xfeuser prompt"
    path.write_bytes(original)

    skipped = update_orchestrator_prompt(path, "current prompt")
    assert skipped.status == "skipped"
    assert path.read_bytes() == original

    forced = update_orchestrator_prompt(path, "current prompt", force=True)
    assert forced.status == "updated"
    assert forced.backup_path is not None
    assert forced.backup_path.read_bytes() == original
    assert path.read_text() == render_managed_prompt("current prompt")


def test_unsupported_schema_is_preserved_or_force_backed_up(tmp_path: Path) -> None:
    path = tmp_path / "orchestrator_prompt.md"
    original = render_managed_prompt("old prompt").replace("schema=1", "schema=999")
    path.write_text(original)

    skipped = update_orchestrator_prompt(path, "current prompt")
    assert skipped.status == "skipped"
    assert "unsupported managed prompt schema 999" in skipped.detail
    assert path.read_text() == original

    forced = update_orchestrator_prompt(path, "current prompt", force=True)
    assert forced.status == "updated"
    assert forced.backup_path is not None
    assert forced.backup_path.read_text() == original


@pytest.mark.parametrize(
    "content",
    [
        f"{MANAGED_BEGIN_PREFIX} schema=1 sha256={'0' * 64} -->\nbody\n",
        f"body\n{MANAGED_END}\n",
        (
            f"{MANAGED_END}\n"
            f"{MANAGED_BEGIN_PREFIX} schema=1 sha256={'0' * 64} -->\nbody\n"
        ),
        f"{MANAGED_BEGIN_PREFIX}\nbody\n{MANAGED_END}\n",
        render_managed_prompt("one") + render_managed_prompt("two"),
    ],
    ids=["missing-end", "missing-begin", "reversed", "malformed", "duplicated"],
)
def test_marker_shape_errors_are_preserved(tmp_path: Path, content: str) -> None:
    path = tmp_path / "orchestrator_prompt.md"
    path.write_text(content)

    result = update_orchestrator_prompt(path, "current prompt")

    assert result.status == "skipped"
    assert path.read_text() == content


def test_refresh_preserves_read_only_file_mode(tmp_path: Path) -> None:
    path = tmp_path / "orchestrator_prompt.md"
    path.write_text(render_managed_prompt("old prompt"))
    path.chmod(0o444)

    result = update_orchestrator_prompt(path, "current prompt")

    assert result.status == "updated"
    assert stat.S_IMODE(path.stat().st_mode) == 0o444


def test_repeated_forced_replacements_create_distinct_backups(tmp_path: Path) -> None:
    path = tmp_path / "orchestrator_prompt.md"
    path.write_text("first custom prompt\n")
    first = update_orchestrator_prompt(path, "current prompt", force=True)
    path.write_text("second custom prompt\n")
    second = update_orchestrator_prompt(path, "current prompt", force=True)

    assert first.backup_path is not None and second.backup_path is not None
    assert first.backup_path != second.backup_path
    assert first.backup_path.read_text() == "first custom prompt\n"
    assert second.backup_path.read_text() == "second custom prompt\n"


def test_backup_failure_leaves_original_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "orchestrator_prompt.md"
    original = b"custom prompt\n"
    path.write_bytes(original)

    def fail_copy(source: Path, destination: Path) -> None:
        raise OSError("backup failed")

    monkeypatch.setattr("zenith_harness.prompt_manager.shutil.copy2", fail_copy)
    with pytest.raises(OSError, match="backup failed"):
        update_orchestrator_prompt(path, "current prompt", force=True)

    assert path.read_bytes() == original


def test_atomic_replace_failure_leaves_original_and_removes_temporary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "orchestrator_prompt.md"
    original = render_managed_prompt("old prompt").encode()
    path.write_bytes(original)

    def fail_replace(source: Path, destination: Path) -> None:
        raise OSError("replace failed")

    monkeypatch.setattr("zenith_harness.prompt_manager.os.replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        update_orchestrator_prompt(path, "current prompt")

    assert path.read_bytes() == original
    assert not (tmp_path / ".orchestrator_prompt.md.tmp").exists()
