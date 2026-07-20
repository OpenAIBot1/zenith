"""CLI integration tests — init / list-projects / show-project / install-skills."""
from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest
from click.testing import CliRunner

from zenith_harness.cli import cli
from zenith_harness.prompt_manager import (
    MANAGED_BEGIN_PREFIX,
    MANAGED_END,
    prompt_sha256,
    render_managed_prompt,
)


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture
def env(harness_home: Path, workspace: Path, monkeypatch) -> dict[str, str]:
    monkeypatch.setenv("ZENITH_HOME", str(harness_home))
    monkeypatch.chdir(workspace)
    return {"ZENITH_HOME": str(harness_home)}


def _expected_mcp_server_args() -> list[str]:
    zenith_root = Path(__file__).resolve().parents[1]
    return [
        "run",
        "--project",
        str(zenith_root),
        "zenith-server",
        "--mode",
        "orchestrator",
    ]


class TestInit:
    def test_stages_host_agent_surface_only(
        self, runner: CliRunner, workspace: Path, env: dict[str, str]
    ) -> None:
        """`zenith init` writes MCP config + provider agents + orchestrator prompt
        but does NOT create the project bucket or workspace shims — those are
        created by `start_project` at the first MCP call."""
        result = runner.invoke(
            cli, ["init", "--workspace-dir", str(workspace), "--agent", "claude"]
        )
        assert result.exit_code == 0, result.output
        # Workspace stays clean of .zenith/ — bucket lives under ZENITH_HOME.
        assert not (workspace / ".zenith").exists()
        # No symlink shims either — start_project handles them.
        assert not (workspace / "AGENTS.md").exists()
        # MCP config + .claude/agents/ are written.
        assert (workspace / ".mcp.json").exists()
        mcp = json.loads((workspace / ".mcp.json").read_text())
        assert "zenith" in mcp["mcpServers"]
        server = mcp["mcpServers"]["zenith"]
        assert server["command"] == "uv"
        assert server["args"] == _expected_mcp_server_args()
        prompt = (workspace / ".claude" / "orchestrator_prompt.md").read_text()
        assert MANAGED_BEGIN_PREFIX in prompt
        assert MANAGED_END in prompt

    def test_init_does_not_touch_gitignore(
        self, runner: CliRunner, workspace: Path, env: dict[str, str]
    ) -> None:
        gitignore = workspace / ".gitignore"
        gitignore.write_text("node_modules/\n")
        original = gitignore.read_text()
        r = runner.invoke(
            cli, ["init", "--workspace-dir", str(workspace), "--agent", "claude"]
        )
        assert r.exit_code == 0, r.output
        assert gitignore.read_text() == original

    def test_idempotent(
        self, runner: CliRunner, workspace: Path, env: dict[str, str]
    ) -> None:
        prompt_path = workspace / ".claude" / "orchestrator_prompt.md"
        first_prompt: bytes | None = None
        for _ in range(2):
            r = runner.invoke(
                cli, ["init", "--workspace-dir", str(workspace), "--agent", "claude"]
            )
            assert r.exit_code == 0, r.output
            if first_prompt is None:
                first_prompt = prompt_path.read_bytes()
            else:
                assert prompt_path.read_bytes() == first_prompt
        # .mcp.json preserved across reruns.
        assert (workspace / ".mcp.json").exists()
        assert "Prompt unchanged" in r.output

    def test_codex_writes_codex_config(
        self, runner: CliRunner, workspace: Path, env: dict[str, str]
    ) -> None:
        r = runner.invoke(cli, ["init", "--workspace-dir", str(workspace), "--agent", "codex"])
        assert r.exit_code == 0, r.output
        config_path = workspace / ".codex" / "config.toml"
        assert config_path.exists()
        config = tomllib.loads(config_path.read_text(encoding="utf-8"))
        server = config["mcp_servers"]["zenith"]
        assert server["command"] == "uv"
        assert server["args"] == _expected_mcp_server_args()
        assert f"Initialized v5 project workspace at {workspace}" in r.output
        assert "Start your agent from the initialized project workspace" in r.output
        assert (
            "First read .codex/orchestrator_prompt.md and treat it as your primary role, "
            "then use Zenith to run this mission." in r.output
        )

    def test_claude_init_writes_reasoning_effort_env(
        self,
        runner: CliRunner,
        workspace: Path,
        env: dict[str, str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("ZENITH_WORKER_REASONING_EFFORT", "high")
        monkeypatch.setenv("ZENITH_VALIDATOR_REASONING_EFFORT", "medium")
        monkeypatch.setenv("ZENITH_TERMINAL_REVIEWER_REASONING_EFFORT", "low")

        r = runner.invoke(cli, ["init", "--workspace-dir", str(workspace), "--agent", "claude"])
        assert r.exit_code == 0, r.output

        mcp = json.loads((workspace / ".mcp.json").read_text(encoding="utf-8"))
        server_env = mcp["mcpServers"]["zenith"]["env"]
        assert server_env["ZENITH_WORKER_REASONING_EFFORT"] == "high"
        assert server_env["ZENITH_VALIDATOR_REASONING_EFFORT"] == "medium"
        assert server_env["ZENITH_TERMINAL_REVIEWER_REASONING_EFFORT"] == "low"

    def test_codex_init_writes_reasoning_effort_env(
        self,
        runner: CliRunner,
        workspace: Path,
        env: dict[str, str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("ZENITH_WORKER_REASONING_EFFORT", "high")
        monkeypatch.setenv("ZENITH_VALIDATOR_REASONING_EFFORT", "medium")
        monkeypatch.setenv("ZENITH_TERMINAL_REVIEWER_REASONING_EFFORT", "low")

        r = runner.invoke(cli, ["init", "--workspace-dir", str(workspace), "--agent", "codex"])
        assert r.exit_code == 0, r.output

        config = tomllib.loads(
            (workspace / ".codex" / "config.toml").read_text(encoding="utf-8")
        )
        server_env = config["mcp_servers"]["zenith"]["env"]
        assert server_env["ZENITH_WORKER_REASONING_EFFORT"] == "high"
        assert server_env["ZENITH_VALIDATOR_REASONING_EFFORT"] == "medium"
        assert server_env["ZENITH_TERMINAL_REVIEWER_REASONING_EFFORT"] == "low"

    def test_init_reasoning_effort_flags_override_env(
        self,
        runner: CliRunner,
        workspace: Path,
        env: dict[str, str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("ZENITH_WORKER_REASONING_EFFORT", "xhigh")

        r = runner.invoke(
            cli,
            [
                "init",
                "--workspace-dir",
                str(workspace),
                "--agent",
                "claude",
                "--worker-reasoning-effort",
                "max",
                "--validator-reasoning-effort",
                "medium",
            ],
        )
        assert r.exit_code == 0, r.output

        mcp = json.loads((workspace / ".mcp.json").read_text(encoding="utf-8"))
        server_env = mcp["mcpServers"]["zenith"]["env"]
        # Flag beats the inherited shell env.
        assert server_env["ZENITH_WORKER_REASONING_EFFORT"] == "max"
        assert server_env["ZENITH_VALIDATOR_REASONING_EFFORT"] == "medium"
        assert "ZENITH_TERMINAL_REVIEWER_REASONING_EFFORT" not in server_env

    def test_init_invalid_inherited_effort_env_fails_despite_flag(
        self,
        runner: CliRunner,
        workspace: Path,
        env: dict[str, str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Flags override valid inherited settings; a broken env var is still a
        # hard error — the same validation would raise at server launch, so
        # masking it at init would only defer the failure.
        monkeypatch.setenv("ZENITH_WORKER_REASONING_EFFORT", "turbo")

        r = runner.invoke(
            cli,
            [
                "init",
                "--workspace-dir",
                str(workspace),
                "--agent",
                "claude",
                "--worker-reasoning-effort",
                "max",
            ],
        )
        assert r.exit_code != 0
        assert isinstance(r.exception, ValueError)
        assert "ZENITH_WORKER_REASONING_EFFORT" in str(r.exception)

    def test_claude_init_writes_runtime_validator_env_names(
        self, runner: CliRunner, workspace: Path, env: dict[str, str]
    ) -> None:
        r = runner.invoke(
            cli,
            [
                "init",
                "--workspace-dir",
                str(workspace),
                "--agent",
                "claude",
                "--validator-provider",
                "codex",
                "--validator-acp-command",
                "custom-validator-acp",
            ],
        )
        assert r.exit_code == 0, r.output

        mcp = json.loads((workspace / ".mcp.json").read_text())
        mcp_env = mcp["mcpServers"]["zenith"]["env"]
        assert mcp_env["ZENITH_VALIDATOR_PROVIDER"] == "codex"
        assert mcp_env["ZENITH_VALIDATOR_ACP_COMMAND"] == "custom-validator-acp"
        assert "ZENITH_VALIDATION_WORKER_PROVIDER" not in mcp_env
        assert "ZENITH_VALIDATION_WORKER_ACP_COMMAND" not in mcp_env

    def test_claude_init_forwards_only_allowed_model_env(
        self,
        runner: CliRunner,
        workspace: Path,
        env: dict[str, str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://api.z.ai/api/anthropic")
        monkeypatch.setenv("ANTHROPIC_MODEL", "glm-5.2[1m]")
        monkeypatch.setenv("ZAI_API_KEY", "zai-test-key")
        monkeypatch.setenv("DATABASE_URL", "postgres://should-not-forward")

        r = runner.invoke(cli, ["init", "--workspace-dir", str(workspace), "--agent", "claude"])
        assert r.exit_code == 0, r.output

        mcp = json.loads((workspace / ".mcp.json").read_text())
        mcp_env = mcp["mcpServers"]["zenith"]["env"]
        assert mcp_env["ANTHROPIC_BASE_URL"] == "https://api.z.ai/api/anthropic"
        assert mcp_env["ANTHROPIC_MODEL"] == "glm-5.2[1m]"
        assert mcp_env["ZAI_API_KEY"] == "zai-test-key"
        assert "DATABASE_URL" not in mcp_env


class TestRefreshPrompts:
    def test_init_preserves_custom_prompt_and_still_succeeds(
        self, runner: CliRunner, workspace: Path, env: dict[str, str]
    ) -> None:
        path = workspace / ".codex" / "orchestrator_prompt.md"
        path.parent.mkdir(parents=True)
        path.write_text("custom prompt\n")

        result = runner.invoke(
            cli, ["init", "--workspace-dir", str(workspace), "--agent", "codex"]
        )

        assert result.exit_code == 0, result.output
        assert "Prompt skipped" in result.output
        assert path.read_text() == "custom prompt\n"

    def test_refreshes_every_existing_provider_prompt(
        self, runner: CliRunner, workspace: Path, env: dict[str, str]
    ) -> None:
        for provider in ("claude", "codex", "hermes"):
            result = runner.invoke(
                cli,
                ["init", "--workspace-dir", str(workspace), "--agent", provider],
            )
            assert result.exit_code == 0, result.output

        result = runner.invoke(
            cli, ["refresh-prompts", "--workspace-dir", str(workspace)]
        )

        assert result.exit_code == 0, result.output
        assert result.output.count("Prompt unchanged") == 3
        for provider in ("claude", "codex", "hermes"):
            prompt = (workspace / f".{provider}" / "orchestrator_prompt.md").read_text()
            assert MANAGED_BEGIN_PREFIX in prompt
            assert "deliverable_roots" in prompt

    def test_unknown_prompt_is_preserved_and_returns_nonzero(
        self, runner: CliRunner, workspace: Path, env: dict[str, str]
    ) -> None:
        path = workspace / ".codex" / "orchestrator_prompt.md"
        path.parent.mkdir(parents=True)
        path.write_text("custom prompt\n")

        result = runner.invoke(
            cli, ["refresh-prompts", "--workspace-dir", str(workspace)]
        )

        assert result.exit_code == 1
        assert "Prompt skipped" in result.output
        assert path.read_text() == "custom prompt\n"

    def test_force_backs_up_and_replaces_unknown_prompt(
        self, runner: CliRunner, workspace: Path, env: dict[str, str]
    ) -> None:
        path = workspace / ".codex" / "orchestrator_prompt.md"
        path.parent.mkdir(parents=True)
        path.write_text("custom prompt\n")

        result = runner.invoke(
            cli,
            ["refresh-prompts", "--workspace-dir", str(workspace), "--force"],
        )

        assert result.exit_code == 0, result.output
        assert "Prompt updated" in result.output
        backups = list(path.parent.glob("orchestrator_prompt.md.bak.*"))
        assert len(backups) == 1
        assert backups[0].read_text() == "custom prompt\n"
        assert MANAGED_BEGIN_PREFIX in path.read_text()

    def test_no_existing_prompt_explains_init_requirement(
        self, runner: CliRunner, workspace: Path, env: dict[str, str]
    ) -> None:
        result = runner.invoke(
            cli, ["refresh-prompts", "--workspace-dir", str(workspace)]
        )

        assert result.exit_code != 0
        assert "run `zenith init` first" in result.output

    def test_exact_pre_managed_prompt_migrates_then_is_unchanged(
        self, runner: CliRunner, workspace: Path, env: dict[str, str]
    ) -> None:
        bundled_path = (
            Path(__file__).resolve().parents[1]
            / "src"
            / "zenith_harness"
            / "bundled"
            / "prompts"
            / "orchestrator"
            / "system_prompt.md"
        )
        current = bundled_path.read_text()
        legacy = current.replace(
            "`end_mission` requests the runtime closure path and terminal review. It is not a replacement for planning, validation, gates, evidence review, or attention handling. If the final product/report lives outside the normal workspace, pass only its exact file or narrow directory in `deliverable_roots`; never declare a mission root or history bucket.",
            "`end_mission` requests the runtime closure path and terminal review. It is not a replacement for planning, validation, gates, evidence review, or attention handling.",
        ).replace(
            "- `end_mission(project_id, deliverable_roots=None)`: request runtime closure and terminal review only after work is quiescent and evidence supports closure; declare exact final artifacts when needed.",
            "- `end_mission(project_id)`: request runtime closure and terminal review only after work is quiescent and evidence supports closure.",
        )
        assert prompt_sha256(legacy) == (
            "cbaa2abcf7974792ec7681704abeb557249becb72c090eadaa7c56a4c17ab62b"
        )
        path = workspace / ".codex" / "orchestrator_prompt.md"
        path.parent.mkdir(parents=True)
        path.write_text(legacy)

        migrated = runner.invoke(
            cli, ["refresh-prompts", "--workspace-dir", str(workspace)]
        )
        unchanged = runner.invoke(
            cli, ["refresh-prompts", "--workspace-dir", str(workspace)]
        )

        assert migrated.exit_code == 0, migrated.output
        assert "Prompt migrated" in migrated.output
        assert unchanged.exit_code == 0, unchanged.output
        assert "Prompt unchanged" in unchanged.output

    def test_mixed_provider_refresh_preserves_unrelated_state(
        self, runner: CliRunner, workspace: Path, env: dict[str, str]
    ) -> None:
        claude_prompt = workspace / ".claude" / "orchestrator_prompt.md"
        codex_prompt = workspace / ".codex" / "orchestrator_prompt.md"
        hermes_prompt = workspace / ".hermes" / "orchestrator_prompt.md"
        claude_prompt.parent.mkdir(parents=True)
        codex_prompt.parent.mkdir(parents=True)
        claude_prompt.write_text(render_managed_prompt("stale bundled prompt"))
        codex_prompt.write_text("custom prompt\n")

        sentinels = {
            workspace / ".mcp.json": b'{"mcpServers":{"keep":{}}}\n',
            workspace / ".codex" / "config.toml": b"model = 'keep'\n",
            workspace / ".claude" / "agents" / "keep.md": b"agent\n",
            workspace / ".agents" / "skills" / "keep" / "SKILL.md": b"skill\n",
            workspace / ".zenith-runtime" / "state.json": b'{"state":"keep"}\n',
        }
        for path, content in sentinels.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)

        result = runner.invoke(
            cli, ["refresh-prompts", "--workspace-dir", str(workspace)]
        )

        assert result.exit_code == 1
        assert "Prompt updated" in result.output
        assert "Prompt skipped" in result.output
        assert "stale bundled prompt" not in claude_prompt.read_text()
        assert codex_prompt.read_text() == "custom prompt\n"
        assert not hermes_prompt.exists()
        for path, content in sentinels.items():
            assert path.read_bytes() == content

    @pytest.mark.parametrize("dangling", [False, True])
    def test_refresh_skips_prompt_symlinks_even_with_force(
        self,
        runner: CliRunner,
        workspace: Path,
        env: dict[str, str],
        dangling: bool,
    ) -> None:
        target = workspace / "target.md"
        if not dangling:
            target.write_text("target prompt\n")
        path = workspace / ".codex" / "orchestrator_prompt.md"
        path.parent.mkdir(parents=True)
        path.symlink_to(target)

        result = runner.invoke(
            cli,
            ["refresh-prompts", "--workspace-dir", str(workspace), "--force"],
        )

        assert result.exit_code == 1
        assert "Prompt skipped" in result.output
        assert path.is_symlink()
        if not dangling:
            assert target.read_text() == "target prompt\n"


class TestListProjects:
    def test_empty(self, runner: CliRunner, env: dict[str, str]) -> None:
        r = runner.invoke(cli, ["list-projects"])
        assert r.exit_code == 0
        assert "No projects" in r.output

    def test_after_creation(
        self, runner: CliRunner, workspace: Path, harness_home: Path, env: dict[str, str]
    ) -> None:
        from zenith_harness.config import HarnessConfig
        from zenith_harness.storage import ProjectStore

        ProjectStore(HarnessConfig.discover()).create_project(
            "brief", workspace, project_id="proj-x"
        )
        r = runner.invoke(cli, ["list-projects"])
        assert "proj-x" in r.output


class TestShowProject:
    def test_unknown_id(self, runner: CliRunner, env: dict[str, str]) -> None:
        r = runner.invoke(cli, ["show-project", "ghost"])
        assert r.exit_code != 0
        assert "not found" in r.output.lower()
