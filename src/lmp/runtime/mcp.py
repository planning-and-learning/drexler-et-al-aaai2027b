"""MCP subprocess client used by the orchestration runtime."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, cast
from pyrunir_mcp.enums import ExecutionStatus
from pyrunir_mcp.keys import Keys as RunirKeys

from lmp.enums import ToolCategory
from lmp.keys import Keys



from .config import RunConfig
from .paths import make_paths, repo_root

_RESOURCE_TOKENS = {
    ExecutionStatus.OUT_OF_MEMORY,
    ExecutionStatus.OUT_OF_STATES,
    ExecutionStatus.OUT_OF_TIME,
    ToolCategory.RESOURCE_LIMIT,
}


def is_state_limit(status: str | None) -> bool:
    return bool(status) and ExecutionStatus.OUT_OF_STATES in status.casefold()


def is_time_limit(status: str | None) -> bool:
    return bool(status) and ExecutionStatus.OUT_OF_TIME in status.casefold()


def is_resource_status(status: str | None) -> bool:
    return bool(status) and any(tok in status.casefold() for tok in _RESOURCE_TOKENS)


class ToolError(RuntimeError):
    def __init__(self, cmd: list[str], returncode: int, stderr: str, artifact_dir: Path | None = None):
        self.cmd = cmd
        self.returncode = returncode
        self.stderr = stderr
        self.artifact_dir = artifact_dir
        artifact_note = f"\nartifact_dir={artifact_dir}" if artifact_dir is not None else ""
        super().__init__(f"tool failed (exit {returncode}): {' '.join(cmd[-4:])}{artifact_note}\n{stderr[-2000:]}")


def _mcp_python(repo_name: str, config: RunConfig) -> str:
    root = repo_root()
    candidate = root.parent / repo_name / ".venv" / "bin" / "python"
    return str(candidate) if candidate.exists() else config.python


def _mcp_invoke_script(repo_name: str, module: str) -> Path | None:
    scripts = {
        "pytyr_mcp.invoke": "pytyr-mcp-invoke",
    }
    script = scripts.get(module)
    if script is None:
        return None
    return repo_root().parent / repo_name / ".venv" / "bin" / script


def _mcp_command_prefix(repo_name: str, module: str, config: RunConfig) -> tuple[list[str], str | None]:
    script = _mcp_invoke_script(repo_name, module)
    if script is not None and script.exists():
        return [str(script)], None
    repo = repo_root().parent / repo_name
    return [_mcp_python(repo_name, config), "-m", module], str(repo / "src")


def _display_cmd(cmd: list[str]) -> list[str]:
    displayed = list(cmd)
    if displayed:
        first = Path(displayed[0])
        if first.is_absolute():
            displayed[0] = first.name
    return displayed


def _mcp_role_env() -> dict[str, str]:
    return {
        "PYTYR_MCP_ROLE": "planning",
    }


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_") or "tool"


def _run_output_dir(config: RunConfig) -> Path:
    return make_paths(
        config.domain_name,
        run_root=Path(config.run_root) if config.run_root else None,
        run_id=config.run_id,
    ).output_dir


def _is_relative_to(path: Path, base: Path) -> bool:
    try:
        path.resolve().relative_to(base.resolve())
    except ValueError:
        return False
    return True


def _invocation_base(args: dict[str, Any], config: RunConfig) -> Path:
    run_output_dir = _run_output_dir(config).resolve()
    output_dir = args.get(RunirKeys.OUTPUT_DIR)
    if not output_dir:
        raise ValueError("MCP calls must provide a node-local output_dir")
    requested = Path(str(output_dir)).resolve()
    if not _is_relative_to(requested, run_output_dir):
        raise ValueError(
            "MCP output_dir must stay under the active run output directory: "
            f"{requested} (run output {run_output_dir})"
        )
    return requested


def _new_invocation_dir(tool: str, args: dict[str, Any], config: RunConfig) -> Path:
    parent = _invocation_base(args, config) / "_mcp_invocations"
    parent.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    prefix = f"{stamp}-{os.getpid()}-{_slug(tool)}"
    candidate = parent / prefix
    for index in range(1, 10000):
        path = candidate if index == 1 else parent / f"{prefix}-{index:03d}"
        try:
            path.mkdir()
            return path
        except FileExistsError:
            continue
    raise RuntimeError(f"could not allocate MCP invocation directory under {parent}")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fh:
        fh.write(text)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fh:
        fh.write(json.dumps(data, indent=2, default=str, sort_keys=True) + "\n")


def _replace_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str, sort_keys=True) + "\n", encoding="utf-8")


def _result_output_dir(data: dict[str, Any]) -> Path | None:
    output_dir = data.get(RunirKeys.OUTPUT_DIR)
    if output_dir is None:
        artifacts_value = data.get(RunirKeys.ARTIFACTS)
        if isinstance(artifacts_value, dict):
            artifacts = cast(dict[str, Any], artifacts_value)
            output_dir = artifacts.get(RunirKeys.OUTPUT_DIR)
    return Path(str(output_dir)).resolve() if output_dir else None


def _relocate_invocation_dir(invocation_dir: Path, data: dict[str, Any]) -> Path:
    output_dir = _result_output_dir(data)
    if output_dir is None:
        return invocation_dir
    current_parent = invocation_dir.parent.parent.resolve()
    if output_dir == current_parent:
        return invocation_dir
    parent = output_dir / "_mcp_invocations"
    parent.mkdir(parents=True, exist_ok=True)
    target = parent / invocation_dir.name
    for index in range(1, 10000):
        candidate = target if index == 1 else parent / f"{invocation_dir.name}-{index:03d}"
        executed_result_json = (invocation_dir / "result.json").as_posix()
        source_parent = invocation_dir.parent
        try:
            invocation_dir.rename(candidate)
        except OSError:
            if candidate.exists():
                continue
            raise
        try:
            source_parent.rmdir()
        except OSError:
            pass
        cmd_path = candidate / "cmd.json"
        try:
            cmd = json.loads(cmd_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cmd = {}
        cmd[Keys.EXECUTED_RESULT_JSON] = executed_result_json
        cmd[Keys.RESULT_JSON] = (candidate / "result.json").as_posix()
        cmd[Keys.ARTIFACT_DIR] = candidate.as_posix()
        _replace_json(cmd_path, cmd)
        return candidate
    raise RuntimeError(f"could not relocate MCP invocation directory under {parent}")


def invoke_mcp(
    *,
    repo_name: str,
    module: str,
    tool: str,
    args: dict[str, Any],
    config: RunConfig,
    timeout: float | None,
) -> dict[str, Any]:
    from .console import console

    root = repo_root()
    invocation_dir = _new_invocation_dir(tool, args, config)
    result_path = invocation_dir / "result.json"
    cmd_prefix, pythonpath = _mcp_command_prefix(repo_name, module, config)
    cmd = [
        *cmd_prefix,
        tool,
        "--args-json",
        json.dumps(args),
        "--result-json",
        str(result_path),
    ]
    role_env = _mcp_role_env()
    _write_json(
        invocation_dir / "cmd.json",
        {
            Keys.REPO_NAME: repo_name,
            Keys.MODULE: module,
            RunirKeys.TOOL: tool,
            Keys.ARGS: args,
            Keys.TIMEOUT: timeout,
            Keys.CMD: _display_cmd(cmd),
            Keys.CWD: root.as_posix(),
            Keys.RESULT_JSON: result_path.as_posix(),
            Keys.ARTIFACT_DIR: invocation_dir.as_posix(),
            Keys.MCP_ROLES: role_env,
        },
    )
    env = {
        **os.environ,
        **role_env,
    }
    if pythonpath is not None:
        existing_pythonpath = env.get("PYTHONPATH")
        env["PYTHONPATH"] = pythonpath if not existing_pythonpath else f"{pythonpath}{os.pathsep}{existing_pythonpath}"
    start = time.monotonic()
    console(f"    $ {tool} (timeout {timeout})")
    try:
        cp = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        _write_text(invocation_dir / "stdout.txt", "")
        _write_text(invocation_dir / "stderr.txt", f"timed out after {timeout}s")
        console(f"    ! {tool} TIMEOUT after {timeout}s")
        raise ToolError([tool], -1, f"timed out after {timeout}s", invocation_dir)
    _write_text(invocation_dir / "stdout.txt", cp.stdout)
    _write_text(invocation_dir / "stderr.txt", cp.stderr)
    console(f"    = {tool} exit {cp.returncode} ({time.monotonic() - start:.1f}s)")
    if cp.returncode != 0:
        raise ToolError([tool], cp.returncode, (cp.stderr or cp.stdout).strip(), invocation_dir)
    try:
        raw = result_path.read_text(encoding="utf-8")
        loaded: object = json.loads(raw)
    except (json.JSONDecodeError, OSError) as exc:
        detail = (
            f"invalid JSON result file: {exc}\n"
            f"result_json={result_path}\n"
            f"stdout={cp.stdout[-1000:]}\n"
            f"stderr={cp.stderr[-1000:]}"
        )
        raise ToolError([tool], cp.returncode, detail, invocation_dir) from exc
    if not isinstance(loaded, dict):
        raise ToolError([tool], cp.returncode, "tool result must be a JSON object", invocation_dir)
    data = cast(dict[str, Any], loaded)
    result_output_dir = _result_output_dir(data)
    invocation_base = _invocation_base(args, config)
    if result_output_dir is not None and not _is_relative_to(result_output_dir, invocation_base):
        raise ToolError(
            [tool],
            cp.returncode,
            (
                "tool returned output_dir outside requested output tree: "
                f"{result_output_dir} (base {invocation_base})"
            ),
            invocation_dir,
        )
    _relocate_invocation_dir(invocation_dir, data)
    return data
