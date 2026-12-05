"""Tests for RunConfig.validate() branches and resolved_model()."""

from __future__ import annotations

import pytest
from pyrunir_mcp.defaults import (
    STRUCTURAL_TERMINATION_USE_INCOMPLETE_PREPROCESSING,
)

from lmp import model_profiles
from lmp.runtime import config as config_mod
from lmp.runtime.config import (
    CODEX_REASONING_EFFORTS,
    DEFAULT_CLAUDE_MODEL,
    DEFAULT_CODEX_MODEL,
    DEFAULT_CODEX_REASONING_EFFORT,
    RunConfig,
)
from lmp.runtime.main import parse_args


class TestResolvedModel:
    def test_explicit_model_wins(self):
        assert RunConfig("d", model="my-model").resolved_model() == "my-model"

    def test_claude_default(self):
        assert RunConfig("d", backend="claude").resolved_model() == DEFAULT_CLAUDE_MODEL

    def test_codex_default(self):
        assert RunConfig("d", backend="codex").resolved_model() == DEFAULT_CODEX_MODEL

    def test_codex_default_reasoning_effort(self):
        config = RunConfig("d", backend="codex")
        assert config.resolved_reasoning_effort() == DEFAULT_CODEX_REASONING_EFFORT

    @pytest.mark.parametrize("effort", CODEX_REASONING_EFFORTS)
    def test_explicit_codex_reasoning_effort(self, effort):
        config = RunConfig("d", backend="codex", reasoning_effort=effort)
        assert config.resolved_reasoning_effort() == effort

    def test_custom_model_has_no_implicit_reasoning_effort(self):
        config = RunConfig("d", backend="codex", model="custom")
        assert config.resolved_reasoning_effort() is None

    def test_claude_has_no_reasoning_effort(self):
        assert RunConfig("d", backend="claude").resolved_reasoning_effort() is None


def test_runtime_config_reexports_model_profiles():
    assert config_mod.DEFAULT_CLAUDE_MODEL == model_profiles.DEFAULT_CLAUDE_MODEL
    assert config_mod.DEFAULT_CODEX_MODEL == model_profiles.DEFAULT_CODEX_MODEL
    assert config_mod.CODEX_REASONING_EFFORTS is model_profiles.CODEX_REASONING_EFFORTS
    assert (
        config_mod.DEFAULT_CODEX_REASONING_EFFORT
        == model_profiles.DEFAULT_CODEX_REASONING_EFFORT
    )


def test_default_runir_budgets():
    for config in (RunConfig("d"), parse_args(["--domain_name", "d"])):
        assert config.backend == "codex"
        assert config.resolved_model() == DEFAULT_CODEX_MODEL
        assert config.resolved_reasoning_effort() == DEFAULT_CODEX_REASONING_EFFORT
        assert config.validation_max_num_states == 1_000_000
        assert config.execute_max_time_s == 60.0
        assert config.prove_max_time_s == 60.0
        assert config.validation_num_rollouts == 1
        assert config.solution_witness is False
        assert config.witness_trace is False
        assert config.successors is False
        assert config.plan_trace is False
        assert config.termination_witness is False
        assert config.adversary_batch_size == 1
        assert config.adversary_num_configs == 3
        assert (
            config.adversary_max_unverifiable_tasks
            == config.adversary_max_seed_attempts
        )
        assert config.adversary_max_rounds == 3
        assert config.generator_max_iters == 10
        assert config.adversary_max_iters == 50
        assert config.generator_max_repeat_failures == 3
        assert config.test_data_target_tasks == 100
        assert config.test_data_batch_size == 10
        assert config.test_data_max_iters == 20
        assert config.run_watchdog_s == 0.0
        assert config.agent_workspace_timeout_s == 1800.0
        assert config.agent_timeout_s == 1800.0
        assert config.termination_timeout_s == 300.0
        assert config.output_format == "psv"
        assert config.termination_max_features == 10
        assert (
            config.termination_use_incomplete_preprocessing
            is STRUCTURAL_TERMINATION_USE_INCOMPLETE_PREPROCESSING
        )


@pytest.mark.parametrize(
    ("timeout_flag", "features_flag", "preprocessing_flag", "expected_preprocessing"),
    (
        (
            "--termination_timeout_s",
            "--termination_max_features",
            "--termination_use_incomplete_preprocessing",
            True,
        ),
        (
            "--termination-timeout-s",
            "--termination-max-features",
            "--termination-use-incomplete-preprocessing",
            True,
        ),
        (
            "--termination_timeout_s",
            "--termination_max_features",
            "--no-termination_use_incomplete_preprocessing",
            False,
        ),
        (
            "--termination-timeout-s",
            "--termination-max-features",
            "--no-termination-use-incomplete-preprocessing",
            False,
        ),
    ),
)
def test_structural_termination_cli_overrides(
    timeout_flag,
    features_flag,
    preprocessing_flag,
    expected_preprocessing,
):
    config = parse_args(
        [
            "--domain_name",
            "d",
            timeout_flag,
            "12",
            features_flag,
            "8",
            preprocessing_flag,
        ]
    )

    assert config.termination_timeout_s == 12
    assert config.termination_max_features == 8
    assert config.termination_use_incomplete_preprocessing is expected_preprocessing


def test_phase_limit_and_artifact_cli_overrides():
    config = parse_args(
        [
            "--domain_name",
            "d",
            "--python",
            "/custom/python",
            "--generator_max_iters",
            "7",
            "--adversary_max_iters",
            "8",
            "--termination_timeout_s",
            "12",
            "--output_format",
            "md",
        ]
    )

    assert config.python == "/custom/python"
    assert config.generator_max_iters == 7
    assert config.adversary_max_iters == 8
    assert config.termination_timeout_s == 12
    assert config.output_format == "md"


@pytest.mark.parametrize("separator", ("-", "_"))
@pytest.mark.parametrize("prefix", ("", "no-"))
def test_ablation_cli_overrides(prefix: str, separator: str):
    config = parse_args(
        [
            "--domain_name",
            "d",
            f"--{prefix}solution{separator}witness",
            f"--{prefix}witness{separator}trace",
            f"--{prefix}plan{separator}trace",
            f"--{prefix}successors",
            f"--{prefix}termination{separator}witness",
        ]
    )

    expected = not prefix
    assert config.solution_witness is expected
    assert config.witness_trace is expected
    assert config.plan_trace is expected
    assert config.successors is expected
    assert config.termination_witness is expected


def test_phase_limit_cli_accepts_kebab_case():
    config = parse_args(
        [
            "--domain_name",
            "d",
            "--generator-max-iters",
            "7",
            "--adversary-max-iters",
            "8",
        ]
    )

    assert config.generator_max_iters == 7
    assert config.adversary_max_iters == 8


@pytest.mark.parametrize("separator", ("_", "-"))
def test_renamed_cli_settings_use_canonical_names(separator: str):
    values = {
        "validation_max_num_states": 10,
        "validation_num_rollouts": 2,
        "execute_max_time_s": 3,
        "prove_max_time_s": 4,
        "solvability_max_time_s": 5,
        "termination_timeout_s": 6,
        "generator_max_iters": 7,
        "generator_max_repeat_failures": 8,
        "generator_max_redesign_escalations": 9,
        "adversary_batch_size": 10,
        "adversary_max_unverifiable_tasks": 11,
        "adversary_max_iters": 12,
        "adversary_max_rounds": 13,
        "adversary_max_unverifiable_rounds": 14,
        "gan_max_rounds": 15,
        "run_watchdog_s": 16,
        "run_max_node_steps": 17,
        "agent_workspace_timeout_s": 18,
        "agent_max_retries": 19,
        "syntax_repair_max_attempts": 20,
    }
    argv = ["--domain_name", "d"]
    for name, value in values.items():
        argv.extend((f"--{name.replace('_', separator)}", str(value)))
    argv.extend((f"--agent{separator}dry{separator}run{separator}dir", "/tmp"))

    config = parse_args(argv)

    for name, value in values.items():
        assert getattr(config, name) == value
    assert config.agent_dry_run_dir == "/tmp"


@pytest.mark.parametrize("separator", ("_", "-"))
def test_agent_session_cli_uses_boolean_optional_action(separator: str):
    flag = f"agent{separator}session"
    assert parse_args(["--domain_name", "d", f"--{flag}"]).agent_session is True
    assert parse_args(["--domain_name", "d", f"--no-{flag}"]).agent_session is False


@pytest.mark.parametrize(
    ("flag", "value"),
    (
        ("--max_num_states", "1"),
        ("--num_rollouts", "1"),
        ("--execute_max_time", "1"),
        ("--prove_wall_s", "1"),
        ("--solvability_max_time", "1"),
        ("--terminate_timeout_s", "1"),
        ("--terminate-timeout-s", "1"),
        ("--max_generator_iters", "1"),
        ("--max-generator-iters", "1"),
        ("--max_repeat_failures", "1"),
        ("--max_redesign_escalations", "1"),
        ("--batch_size", "1"),
        ("--max_adversary_iters", "1"),
        ("--max-adversary-iters", "1"),
        ("--max_adversary_rounds", "1"),
        ("--max_unverifiable_rounds", "1"),
        ("--generate-test-data", None),
        ("--test-data-generation", None),
        ("--test-data-target-tasks", "1"),
        ("--test-data-batch-size", "1"),
        ("--test-data-max-iters", "1"),
        ("--max_test_data_iters", "1"),
        ("--max-test-data-iters", "1"),
        ("--max_gan_rounds", "1"),
        ("--max_run_seconds", "1"),
        ("--max_node_steps", "1"),
        ("--agentic_workspace_timeout_s", "1"),
        ("--agent_retries", "1"),
        ("--no_session", None),
        ("--syntax_repair_attempts", "1"),
        ("--dry-run-agent", "/tmp"),
    ),
)
def test_legacy_config_cli_names_are_removed(flag: str, value: str | None):
    argv = ["--domain_name", "d", flag]
    if value is not None:
        argv.append(value)
    with pytest.raises(SystemExit):
        parse_args(argv)


@pytest.mark.parametrize("flag", ("--resource_bump_factor", "--max_resource_bumps"))
def test_resource_bump_options_are_removed(flag):
    with pytest.raises(SystemExit):
        parse_args(["--domain_name", "d", flag, "2"])


class TestValidate:
    def test_zero_watchdog_timeouts_are_valid_sentinels(self, tmp_path):
        RunConfig(
            "gripper",
            agent_dry_run_dir=str(tmp_path),
            run_watchdog_s=0,
            agent_workspace_timeout_s=0,
        ).validate()

    def test_negative_watchdog_timeouts_are_rejected(self, tmp_path):
        configs = (
            (
                RunConfig(
                    "d",
                    agent_dry_run_dir=str(tmp_path),
                    run_watchdog_s=-1,
                ),
                "run_watchdog_s",
            ),
            (
                RunConfig(
                    "d",
                    agent_dry_run_dir=str(tmp_path),
                    agent_workspace_timeout_s=-1,
                ),
                "agent_workspace_timeout_s",
            ),
        )
        for config, message in configs:
            with pytest.raises(ValueError, match=message):
                config.validate()

    def test_nonpositive_termination_feature_limit(self, tmp_path):
        with pytest.raises(ValueError, match="termination_max_features must be positive"):
            RunConfig(
                "d",
                termination_max_features=0,
                agent_dry_run_dir=str(tmp_path),
            ).validate()

    def test_unknown_backend(self):
        with pytest.raises(ValueError):
            RunConfig("d", backend="banana").validate()

    def test_unknown_reasoning_effort(self, tmp_path):
        with pytest.raises(ValueError, match="unknown Codex reasoning effort"):
            RunConfig(
                "d", backend="codex", reasoning_effort="tiny",
                agent_dry_run_dir=str(tmp_path),
            ).validate()

    def test_reasoning_effort_is_codex_only(self, tmp_path):
        with pytest.raises(ValueError, match="only supported by the codex backend"):
            RunConfig(
                "d", backend="claude", reasoning_effort="low",
                agent_dry_run_dir=str(tmp_path),
            ).validate()

    def test_missing_backend_executable(self, monkeypatch):
        monkeypatch.setattr(config_mod.shutil, "which", lambda _x: None)
        with pytest.raises(FileNotFoundError):
            RunConfig("d", backend="claude").validate()

    def test_missing_dry_run_dir(self):
        with pytest.raises(FileNotFoundError):
            RunConfig("d", agent_dry_run_dir="/no/such/dir").validate()

    def test_batch_size_out_of_range(self, tmp_path):
        with pytest.raises(ValueError):
            RunConfig("d", agent_dry_run_dir=str(tmp_path), adversary_batch_size=0).validate()
        with pytest.raises(ValueError):
            RunConfig("d", agent_dry_run_dir=str(tmp_path), adversary_batch_size=51).validate()
        with pytest.raises(ValueError):
            RunConfig(
                "d",
                agent_dry_run_dir=str(tmp_path),
                adversary_max_unverifiable_tasks=0,
            ).validate()

    def test_nonpositive_budgets(self, tmp_path):
        with pytest.raises(ValueError):
            RunConfig("d", agent_dry_run_dir=str(tmp_path), validation_max_num_states=0).validate()

    def test_missing_domain_files(self, tmp_path):
        # a real but non-existent domain trips the domain.pddl file check last
        with pytest.raises(FileNotFoundError):
            RunConfig("definitely_not_a_domain", agent_dry_run_dir=str(tmp_path)).validate()
