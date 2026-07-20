from __future__ import annotations

import hashlib
import os
import re
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

PROMPT_SCHEMA_VERSION = 1
MANAGED_BEGIN_PREFIX = "<!-- BEGIN ZENITH MANAGED ORCHESTRATOR PROMPT"
MANAGED_END = "<!-- END ZENITH MANAGED ORCHESTRATOR PROMPT -->"

# Exact bundled orchestrator prompt shipped by upstream main before managed
# prompt installation was introduced. Append hashes here when a release changes
# an unmarked historical prompt that should remain safe to migrate automatically.
KNOWN_LEGACY_PROMPT_SHA256 = frozenset(
    {"cbaa2abcf7974792ec7681704abeb557249becb72c090eadaa7c56a4c17ab62b"}
)

PromptUpdateStatus = Literal["created", "updated", "unchanged", "migrated", "skipped"]


@dataclass(frozen=True)
class PromptUpdateResult:
    path: Path
    status: PromptUpdateStatus
    detail: str
    backup_path: Path | None = None


@dataclass(frozen=True)
class _ManagedPrompt:
    before: str
    body: str
    after: str
    declared_hash: str
    schema_version: int


_BEGIN_RE = re.compile(
    rf"^{re.escape(MANAGED_BEGIN_PREFIX)} schema=(\d+) sha256=([0-9a-f]{{64}}) -->$",
    re.MULTILINE,
)
_END_RE = re.compile(rf"^{re.escape(MANAGED_END)}$", re.MULTILINE)


def prompt_sha256(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def normalize_prompt_body(content: str) -> str:
    return content.rstrip("\r\n") + "\n"


def render_managed_prompt(content: str) -> str:
    if MANAGED_BEGIN_PREFIX in content or MANAGED_END in content:
        raise ValueError("bundled prompt body contains a reserved managed marker")
    body = normalize_prompt_body(content)
    digest = prompt_sha256(body)
    return (
        f"{MANAGED_BEGIN_PREFIX} schema={PROMPT_SCHEMA_VERSION} sha256={digest} -->\n"
        f"{body}"
        f"{MANAGED_END}\n"
    )


def update_orchestrator_prompt(
    path: Path,
    bundled_content: str,
    *,
    force: bool = False,
    legacy_hashes: frozenset[str] = KNOWN_LEGACY_PROMPT_SHA256,
) -> PromptUpdateResult:
    managed_content = render_managed_prompt(bundled_content)
    new_body = normalize_prompt_body(bundled_content)
    new_hash = prompt_sha256(new_body)

    if path.is_symlink():
        return PromptUpdateResult(
            path,
            "skipped",
            "prompt path is a symlink and will not be replaced automatically",
        )

    if not path.exists():
        _atomic_write(path, managed_content)
        return PromptUpdateResult(path, "created", "installed managed prompt")

    try:
        existing = path.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        return _replace_or_skip(
            path,
            managed_content,
            force=force,
            detail="existing prompt is not valid UTF-8",
        )

    parsed, parse_error = _parse_managed_prompt(existing)
    if parsed is not None:
        actual_hash = prompt_sha256(parsed.body)
        if parsed.schema_version != PROMPT_SCHEMA_VERSION:
            return _replace_or_skip(
                path,
                managed_content,
                force=force,
                detail=f"unsupported managed prompt schema {parsed.schema_version}",
            )
        if actual_hash != parsed.declared_hash:
            if not force:
                return PromptUpdateResult(
                    path,
                    "skipped",
                    "managed prompt body was modified; use --force to replace it",
                )
            backup = _backup(path)
            updated = parsed.before + managed_content + parsed.after
            _atomic_write(path, updated)
            return PromptUpdateResult(
                path,
                "updated",
                "replaced modified managed prompt and preserved user-owned text",
                backup,
            )
        if actual_hash == new_hash:
            return PromptUpdateResult(path, "unchanged", "managed prompt is current")
        updated = parsed.before + managed_content + parsed.after
        _atomic_write(path, updated)
        return PromptUpdateResult(
            path,
            "updated",
            "refreshed managed prompt and preserved user-owned text",
        )

    if parse_error is not None:
        return _replace_or_skip(
            path,
            managed_content,
            force=force,
            detail=parse_error,
        )

    existing_hash = prompt_sha256(existing)
    safe_hashes = legacy_hashes | {prompt_sha256(bundled_content), new_hash}
    if existing_hash in safe_hashes:
        _atomic_write(path, managed_content)
        return PromptUpdateResult(path, "migrated", "converted known unmarked prompt")

    return _replace_or_skip(
        path,
        managed_content,
        force=force,
        detail="existing unmarked prompt may contain user edits",
    )


def _parse_managed_prompt(content: str) -> tuple[_ManagedPrompt | None, str | None]:
    begins = list(_BEGIN_RE.finditer(content))
    ends = list(_END_RE.finditer(content))
    has_marker_text = MANAGED_BEGIN_PREFIX in content or MANAGED_END in content
    if not has_marker_text:
        return None, None
    if len(begins) != 1 or len(ends) != 1:
        return None, "managed prompt markers are missing, malformed, or duplicated"

    begin = begins[0]
    end = ends[0]
    body_start = begin.end()
    if content[body_start : body_start + 2] == "\r\n":
        body_start += 2
    elif content[body_start : body_start + 1] == "\n":
        body_start += 1
    else:
        return None, "managed prompt start marker is not followed by a newline"
    if end.start() < body_start:
        return None, "managed prompt end marker precedes its start marker"

    block_end = end.end()
    if content[block_end : block_end + 2] == "\r\n":
        block_end += 2
    elif content[block_end : block_end + 1] == "\n":
        block_end += 1
    return (
        _ManagedPrompt(
            before=content[: begin.start()],
            body=content[body_start : end.start()],
            after=content[block_end:],
            declared_hash=begin.group(2),
            schema_version=int(begin.group(1)),
        ),
        None,
    )


def _replace_or_skip(
    path: Path,
    managed_content: str,
    *,
    force: bool,
    detail: str,
) -> PromptUpdateResult:
    if not force:
        return PromptUpdateResult(path, "skipped", f"{detail}; use --force to replace it")
    backup = _backup(path)
    _atomic_write(path, managed_content)
    return PromptUpdateResult(path, "updated", f"replaced prompt: {detail}", backup)


def _backup(path: Path) -> Path:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    backup = path.with_name(f"{path.name}.bak.{timestamp}")
    shutil.copy2(path, backup)
    return backup


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_bytes(content.encode("utf-8"))
        if path.exists():
            shutil.copymode(path, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


__all__ = [
    "KNOWN_LEGACY_PROMPT_SHA256",
    "MANAGED_BEGIN_PREFIX",
    "MANAGED_END",
    "PROMPT_SCHEMA_VERSION",
    "PromptUpdateResult",
    "normalize_prompt_body",
    "prompt_sha256",
    "render_managed_prompt",
    "update_orchestrator_prompt",
]
