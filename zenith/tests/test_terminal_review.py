"""Terminal review wiring tests — drive a mission to drain + verify outcomes.

See docs/v5/10-implementation-plan.md §2 Phase 7.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from zenith_harness.config import HarnessConfig
from zenith_harness.controller import ProjectController, ToolError
from zenith_harness.dispatcher import (
    DispatchRequest,
    MockDispatcher,
    MockTerminalReviewer,
    NodeHandoff,
)
from zenith_harness.models import (
    Decision,
    Task,
    TaskList,
    TerminalReviewConfig,
    TerminalReviewHandoff,
    ValidateHandoff,
    ValidationItem,
    WorkHandoff,
)
from zenith_harness.storage import ProjectStore


@pytest.fixture
def config(harness_home: Path) -> HarnessConfig:
    bundled = Path(__file__).resolve().parents[1] / "src" / "zenith_harness" / "bundled"
    return HarnessConfig(
        bundled_dir=bundled,
        harness_home=harness_home,
        projects_dir=harness_home / "projects",
        orchestrator_provider_name="claude",
        worker_provider_name="claude",
        worker_acp_command=None,
        validator_provider_name=None,
        validator_acp_command=None,
        terminal_reviewer_provider_name=None,
        terminal_reviewer_acp_command=None,
        max_parallel_nodes=1,
    )


def _task(tid: str, ttype: str, targets: list[str], skill: str | None = None,
          depends_on: list[str] | None = None) -> Task:
    if skill is None and ttype != "gate":
        skill = "s"
    return Task(
        id=tid,
        type=ttype,  # type: ignore[arg-type]
        body="" if ttype == "gate" else "b",
        targets=targets,
        skill=skill,
        depends_on=depends_on or [],
    )


def _simple_tl() -> TaskList:
    return TaskList(tasks=[
        _task("w1", "work", ["VAL-001"]),
        _task("v1", "validate", ["VAL-001"], skill="aud", depends_on=["w1"]),
        _task("g1", "gate", ["VAL-001"], depends_on=["v1"]),
    ])


def _start_and_seed_contract(
    controller: ProjectController, workspace: Path
) -> str:
    """Run start_project, then seed mission-001 contract VAL-001 inside the bucket."""
    controller.start_project("brief", str(workspace))
    pid = controller.store.list_projects()[0].id
    contract_dir = controller.store.ensure_contract_dir(pid, "mission-001")
    (contract_dir / "VAL-001.md").write_text("# VAL-001\n\nstatement\n")
    return pid


def _responder(req: DispatchRequest) -> NodeHandoff:
    if req.task.type == "work":
        return WorkHandoff(node_id=req.task.id, done=True, report="")
    return ValidateHandoff(
        node_id=req.task.id,
        done=True,
        report="",
        items=[ValidationItem(item_id="VAL-001", passed=True)],
        passed=True,
    )


def _advance_to_closure(controller: ProjectController, pid: str) -> None:
    controller.submit_plan(pid, _simple_tl())
    controller.advance_project(pid)
    items = controller.store.load_attention(pid)
    controller.decide_attention(
        pid, [Decision(item_id=items[0].id, action="continue")]
    )
    env = controller.advance_project(pid)
    assert env.state.state == "mission_running"


class TestCleanReview:
    def test_clean_review_seals_done(
        self, config: HarnessConfig, workspace: Path
    ) -> None:
        controller = ProjectController(
            config,
            MockDispatcher(_responder),
            MockTerminalReviewer(TerminalReviewHandoff(done=True, report="all clear")),
        )
        pid = _start_and_seed_contract(controller, workspace)
        controller.submit_plan(pid, _simple_tl())
        # First advance: gate_checkpoint
        env = controller.advance_project(pid)
        items = controller.store.load_attention(pid)
        controller.decide_attention(
            pid, [Decision(item_id=items[0].id, action="continue")]
        )
        env = controller.advance_project(pid)
        assert env.state.state == "mission_running"
        report = controller.store.mission_dir(pid, "mission-001") / "evidence" / "report.md"
        report.parent.mkdir(parents=True)
        report.write_text("final report")
        env = controller.end_mission(pid, [str(report)])
        assert env.state.state == "done"
        config = controller.store.load_terminal_review_config(pid, "mission-001")
        assert config.deliverable_roots == [str(report.resolve())]
        # Closeout written
        closeout = controller.store.mission_dir(pid, "mission-001") / "closeout.md"
        assert closeout.exists()
        assert "status: done" in closeout.read_text()

    def test_mixed_invalid_roots_are_atomic_and_do_not_dispatch_reviewer(
        self, config: HarnessConfig, workspace: Path
    ) -> None:
        reviewer = MockTerminalReviewer(
            TerminalReviewHandoff(done=True, report="all clear")
        )
        controller = ProjectController(config, MockDispatcher(_responder), reviewer)
        pid = _start_and_seed_contract(controller, workspace)
        _advance_to_closure(controller, pid)
        report = workspace / "report.md"
        report.write_text("final report")

        with pytest.raises(ToolError) as exc_info:
            controller.end_mission(pid, [str(report), str(workspace / "missing.md")])

        assert exc_info.value.code == "invalid_deliverable_roots"
        assert controller.store.load_state(pid).state == "mission_running"
        assert reviewer.calls == []
        assert not controller.store.terminal_review_config_path(
            pid, "mission-001"
        ).exists()

    def test_persisted_roots_are_revalidated_before_reviewer_dispatch(
        self, config: HarnessConfig, workspace: Path
    ) -> None:
        reviewer = MockTerminalReviewer(
            TerminalReviewHandoff(done=True, report="all clear")
        )
        controller = ProjectController(config, MockDispatcher(_responder), reviewer)
        pid = _start_and_seed_contract(controller, workspace)
        _advance_to_closure(controller, pid)
        report = workspace / "report.md"
        report.write_text("final report")
        roots = controller.store.resolve_terminal_review_roots(
            pid, "mission-001", [str(report)]
        )
        controller.store.save_terminal_review_config(
            pid, "mission-001", TerminalReviewConfig(deliverable_roots=roots)
        )
        report.unlink()

        with pytest.raises(ToolError) as exc_info:
            controller.end_mission(pid)

        assert exc_info.value.code == "invalid_deliverable_roots"
        assert controller.store.load_state(pid).state == "mission_running"
        assert reviewer.calls == []

    def test_same_second_reviews_create_distinct_immutable_artifacts(
        self,
        config: HarnessConfig,
        workspace: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fixed_ts = "2026-07-20T12-00-00Z"
        monkeypatch.setattr(
            "zenith_harness.coordinator.utc_now_filesafe", lambda: fixed_ts
        )
        reviewer = MockTerminalReviewer(
            TerminalReviewHandoff(done=False, report="blocking gap")
        )
        controller = ProjectController(config, MockDispatcher(_responder), reviewer)
        pid = _start_and_seed_contract(controller, workspace)
        _advance_to_closure(controller, pid)

        controller.end_mission(pid)
        first_json = controller.store.terminal_review_path(
            pid, "mission-001", fixed_ts
        )
        first_md = controller.store.terminal_review_report_path(
            pid, "mission-001", fixed_ts
        )
        first_json_bytes = first_json.read_bytes()
        first_md_bytes = first_md.read_bytes()
        item = controller.store.load_attention(pid)[0]
        controller.decide_attention(
            pid, [Decision(item_id=item.id, action="continue")]
        )
        controller.end_mission(pid)

        second_ts = f"{fixed_ts}-0001"
        second_json = controller.store.terminal_review_path(
            pid, "mission-001", second_ts
        )
        second_md = controller.store.terminal_review_report_path(
            pid, "mission-001", second_ts
        )
        assert reviewer.calls == [
            (pid, "mission-001", fixed_ts),
            (pid, "mission-001", second_ts),
        ]
        assert first_json.read_bytes() == first_json_bytes
        assert first_md.read_bytes() == first_md_bytes
        assert second_json.exists() and second_json.read_text()
        assert second_md.exists() and second_md.read_text()


class TestGapsTransition:
    def test_terminal_review_report_then_next_mission_seals(
        self, config: HarnessConfig, workspace: Path
    ) -> None:
        reviewer = MockTerminalReviewer(
            TerminalReviewHandoff(
                done=False,
                report=(
                    "Terminal review found a blocking gap.\n"
                    "- brief_reference: brief quote\n"
                    "- description: missing endpoint"
                ),
            )
        )
        controller = ProjectController(config, MockDispatcher(_responder), reviewer)
        pid = _start_and_seed_contract(controller, workspace)
        controller.submit_plan(pid, _simple_tl())
        env = controller.advance_project(pid)
        assert env.state.state == "attention_needed"
        items = controller.store.load_attention(pid)
        controller.decide_attention(
            pid, [Decision(item_id=items[0].id, action="continue")]
        )
        env = controller.advance_project(pid)
        assert env.state.state == "mission_running"
        controller.end_mission(pid)
        review_dir = controller.store.terminal_reviews_dir(pid, "mission-001")
        assert review_dir.exists() and any(review_dir.iterdir())
        # Resolve via next_mission
        items = controller.store.load_attention(pid)
        controller.decide_attention(
            pid, [Decision(item_id=items[0].id, action="next_mission")]
        )
        # mission-002 should be the new current mission
        record = ProjectStore(config).load_project(pid)
        assert record.current_mission_id == "mission-002"


class TestAbortRoundtripFromTerminalReview:
    def test_abort_via_decision(
        self, config: HarnessConfig, workspace: Path
    ) -> None:
        reviewer = MockTerminalReviewer(
            TerminalReviewHandoff(done=False, report="blocking gap: x\nbrief: y")
        )
        controller = ProjectController(config, MockDispatcher(_responder), reviewer)
        pid = _start_and_seed_contract(controller, workspace)
        controller.submit_plan(pid, _simple_tl())
        env = controller.advance_project(pid)
        assert env.state.state == "attention_needed"
        items = controller.store.load_attention(pid)
        controller.decide_attention(
            pid, [Decision(item_id=items[0].id, action="continue")]
        )
        env = controller.advance_project(pid)
        assert env.state.state == "mission_running"
        controller.end_mission(pid)
        items = controller.store.load_attention(pid)
        env = controller.decide_attention(
            pid,
            [
                Decision(
                    item_id=items[0].id,
                    action="abort",
                    justification="user decision",
                )
            ],
        )
        assert env.state.state == "aborted"
