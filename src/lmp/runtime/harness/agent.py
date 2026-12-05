"""Run a single reasoning step on the configured LLM backend (claude | codex).

Proposal agents may inspect explicitly named files and emit text; syntax-repair
sessions may edit only their scratch candidate. The orchestrator owns durable
artifacts and all validation/tool calls.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from ..config import RunConfig
from ..paths import repo_root


class AgentError(RuntimeError):
    pass


@dataclass
class AgentResult:
    text: str
    raw: str
    prompt: str
    backend: str
    model: str | None
    returncode: int
    duration_s: float
    session_id: str | None = None   # claude session for --resume continuation
    stderr: str = ""


def _extract_claude_session(stdout: str) -> str | None:
    try:
        obj = json.loads(stdout)
    except json.JSONDecodeError:
        return None
    return obj.get("session_id") if isinstance(obj, dict) else None


def _extract_codex_session(stdout: str) -> str | None:
    """Recover the codex session id (``thread_id``) from the JSONL event stream."""
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            tid = obj.get("thread_id") or obj.get("session_id") or obj.get("conversation_id")
            if tid:
                return str(tid)
    return None



def _codex_error_detail(stdout: str) -> str | None:
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        typ = str(obj.get("type", ""))
        if typ not in {"error", "turn.failed", "stream.error"} and "error" not in typ:
            continue
        value = obj.get("message") or obj.get("error")
        if isinstance(value, dict):
            nested = value.get("message") or value.get("error")
            return str(nested if nested is not None else value)
        if isinstance(value, str):
            try:
                nested_obj = json.loads(value)
            except json.JSONDecodeError:
                return value
            if isinstance(nested_obj, dict):
                error = nested_obj.get("error")
                if isinstance(error, dict) and error.get("message"):
                    return str(error["message"])
                if nested_obj.get("message"):
                    return str(nested_obj["message"])
            return value
        return json.dumps(obj)[:1000]
    return None


def _read_codex_text(last_msg_file: str, stdout: str) -> str:
    """Prefer the clean ``-o`` final message; fall back to the last
    ``agent_message`` item in the JSONL stream, then to raw stdout."""
    try:
        t = Path(last_msg_file).read_text(encoding="utf-8").strip()
        if t:
            return t
    except OSError:
        pass
    msgs: list[str] = []
    for line in stdout.splitlines():
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        item = obj.get("item") if isinstance(obj, dict) else None
        if isinstance(item, dict) and item.get("type") == "agent_message" and item.get("text"):
            msgs.append(item["text"])
    return (msgs[-1] if msgs else stdout).strip()


class AgentTransientError(AgentError):
    """A transient backend error (rate limit / overload) worth retrying."""


def _exclusive_scratch_file(directory: Path, prefix: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"{prefix}_{time.time_ns()}_{os.getpid()}"
    for index in range(1, 10000):
        suffix = "" if index == 1 else f"_{index:03d}"
        candidate = directory / f"{stem}{suffix}.txt"
        try:
            with candidate.open("x", encoding="utf-8"):
                pass
            return candidate
        except FileExistsError:
            continue
    raise RuntimeError(f"could not allocate scratch file under {directory}")


def _codex_last_message_file() -> Path:
    return _exclusive_scratch_file(Path(tempfile.gettempdir()) / "learning-module-programs-codex", "last_message")


def _append_session_output(workspace: Path, stdout: str, stderr: str) -> None:
    try:
        with (workspace / "session.jsonl").open("a", encoding="utf-8") as fh:
            if stdout:
                fh.write(stdout if stdout.endswith("\n") else stdout + "\n")
            if stderr:
                fh.write(json.dumps({"type": "process.stderr", "text": stderr}) + "\n")
    except OSError:
        pass


def _workspace_agent_env() -> dict[str, str]:
    env = os.environ.copy()
    root = repo_root()
    bin_dir = root / ".venv" / "bin"
    env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")
    env["PYTYR_MCP_ROLE"] = "planning"
    return env


def _extract_claude_text(stdout: str) -> str:
    """Return claude's result text, raising AgentTransientError on an API error.

    ``claude -p --output-format json`` reports API problems via ``is_error`` /
    ``subtype`` / ``api_error_status`` while still exiting 0; surfacing them as a
    transient error lets the node retry with backoff instead of mis-reading an
    error string as "the model returned no JSON/module program".
    """
    try:
        obj = json.loads(stdout)
    except json.JSONDecodeError:
        return stdout
    if isinstance(obj, dict):
        if obj.get("is_error") or (obj.get("subtype") not in (None, "success")):
            raise AgentTransientError(
                f"claude API error: subtype={obj.get('subtype')} "
                f"api_error_status={obj.get('api_error_status')} "
                f"result={str(obj.get('result'))[:200]}"
            )
        if isinstance(obj.get("result"), str):
            return obj["result"]
    return stdout


def _codex_model_args(config: RunConfig) -> list[str]:
    model = config.resolved_model()
    args = ["-m", model] if model else []
    effort = config.resolved_reasoning_effort()
    if effort:
        args += ["-c", f'model_reasoning_effort="{effort}"']
    return args


def run_read_only_agent(
    prompt: str,
    config: RunConfig,
    timeout: float | None = None,
) -> AgentResult:
    """Run one fresh text-only proposal call outside the learning workspace."""
    from ..console import console

    model = config.resolved_model()
    wall = timeout if timeout is not None else config.agent_timeout_s
    if config.agent_dry_run_dir is not None:
        response_path = Path(config.agent_dry_run_dir) / "test_data.txt"
        if not response_path.exists():
            raise AgentError(f"dry-run response missing: {response_path}")
        text = response_path.read_text(encoding="utf-8")
        return AgentResult(text.strip(), text, prompt, "dry-run", model, 0, 0.0)

    last: str | None = None
    if config.backend == "codex":
        last = str(_codex_last_message_file())
        cmd = [
            "codex",
            "exec",
            "--json",
            "--ephemeral",
            "--ignore-user-config",
            "-o",
            last,
            "--sandbox",
            "read-only",
            "--skip-git-repo-check",
            *_codex_model_args(config),
        ]
    else:
        cmd = ["claude", "-p", "--output-format", "json", "--tools", ""]
        if model:
            cmd += ["--model", model]

    cwd = Path(tempfile.gettempdir()) / "learning-module-programs-agent"
    cwd.mkdir(parents=True, exist_ok=True)
    console(
        f"  agent[test_data] {config.backend} model={model} "
        f"(new, read-only, timeout {wall:.0f}s) ..."
    )
    start = time.monotonic()
    try:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=wall,
            input=prompt,
            cwd=str(cwd),
        )
    except subprocess.TimeoutExpired as exc:
        raise AgentError(
            f"{config.backend} read-only proposal timed out after {wall:.0f}s"
        ) from exc
    finally:
        duration = time.monotonic() - start

    if config.backend == "codex":
        assert last is not None
        text = _read_codex_text(last, completed.stdout)
        try:
            Path(last).unlink()
        except OSError:
            pass
    else:
        text = _extract_claude_text(completed.stdout)
    codex_detail = (
        _codex_error_detail(completed.stdout) if config.backend == "codex" else None
    )
    if completed.returncode != 0 and codex_detail:
        text = ""
    console(f"  agent[test_data] -> exit {completed.returncode} ({duration:.1f}s)")
    if completed.returncode != 0:
        detail = codex_detail or (completed.stderr or completed.stdout or text or "").strip()
        if detail:
            console(f"  agent[test_data] error: {detail[-500:]}")
        raise AgentError(
            f"{config.backend} read-only proposal exited {completed.returncode}: "
            f"{detail[-2000:]}"
        )
    return AgentResult(
        text.strip(),
        completed.stdout,
        prompt,
        config.backend,
        model,
        completed.returncode,
        duration,
        stderr=completed.stderr,
    )


def run_workspace_agent(workspace: Path, prompt: str, config: RunConfig,
                        timeout: float | None, session_id: str | None = None) -> AgentResult:
    """Run ONE autonomous agent session in an isolated workspace (agentic propose).

    The agent may edit files and run shell commands (unlike a text-only reasoning
    call). codex is confined by ``--sandbox workspace-write -C <ws>``; claude runs
    with ``--permission-mode bypassPermissions`` (no FS sandbox -- relies on
    ``cwd=workspace`` + the training-only workspace; the held-out test set doesn't
    exist on disk during the loop). The agent edits ``module_program.txt`` and runs the
    ``./check.sh`` / ``./prove.sh`` wrappers; the orchestrator reads ``module_program.txt`` back.

    Session mode: if ``session_id`` is given, RESUME that conversation (codex
    ``exec resume``; claude ``--resume``) so design reasoning + the workspace's
    ``trials/`` accumulate across propose turns -- ``prompt`` is then just the new
    delta (fresh counterexample / "the batch grew"), not the whole task. The new
    session id is returned on the result for the next turn. The workspace itself is
    stable (the orchestrator reuses one dir), so the resumed agent still sees its own
    prior edits even if backend session memory degrades."""
    from ..console import console

    workspace = Path(workspace).resolve()
    model = config.resolved_model()
    resuming = bool(session_id)

    if config.agent_dry_run_dir is not None:
        dry_dir = Path(config.agent_dry_run_dir)
        response_path = dry_dir / "propose-ws.txt"
        if not response_path.exists():
            response_path = dry_dir / "workspace.txt"
        if not response_path.exists():
            response_path = dry_dir / "propose.txt"
        if not response_path.exists():
            raise AgentError(f"dry-run workspace response missing: {response_path}")
        text = response_path.read_text(encoding="utf-8")
        artifact_path = dry_dir / "module_program.txt"
        if artifact_path.exists():
            (Path(workspace) / "module_program.txt").write_text(artifact_path.read_text(encoding="utf-8"), encoding="utf-8")
        with (Path(workspace) / "session.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"backend": "dry-run", "prompt": prompt, "response": text}) + "\n")
        console(f"  agent[propose-ws] dry-run (workspace {workspace.name}) -> {len(text)} chars")
        return AgentResult(text.strip(), text, prompt, "dry-run", model, 0, 0.0, session_id or "dry-run")
    last: str | None = None
    if config.backend == "codex":
        last = str(_codex_last_message_file())
        if resuming:
            # `exec resume` inherits the original session's sandbox -> no --sandbox flag.
            cmd = ["codex", "exec", "resume", session_id, "--json", "-o", last,
                   "--skip-git-repo-check"]
        else:
            cmd = ["codex", "exec", "--json", "-o", last,
                   "--sandbox", "workspace-write", "-C", str(workspace), "--skip-git-repo-check"]
        cmd += _codex_model_args(config)
    else:  # claude: autonomous file edits + bash, non-interactive
        cmd = ["claude", "-p", "--output-format", "json", "--permission-mode", "bypassPermissions"]
        if resuming:
            cmd += ["--resume", session_id]
        if model:
            cmd += ["--model", model]
    # `<= 0` (or None) = no wall limit: let the agent work until it stops on its own;
    # the state-bounded outer prove + run_max_node_steps are the safeguards.
    wall = timeout if (timeout and timeout > 0) else None
    console(f"  agent[propose-ws] {config.backend} model={model} (workspace {workspace.name}, "
            f"{'resume' if resuming else 'new'}, "
            f"timeout {'unbounded' if wall is None else f'{wall:.0f}s'}) ...")
    start = time.monotonic()
    try:
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=wall,
                            input=prompt, cwd=str(workspace), env=_workspace_agent_env())
    except subprocess.TimeoutExpired as exc:
        console("  agent[propose-ws] TIMEOUT")
        raise AgentError(f"{config.backend} workspace session timed out after {wall:.0f}s") from exc
    finally:
        duration = time.monotonic() - start
    if config.backend == "codex":
        assert last is not None
        text = _read_codex_text(last, cp.stdout)
        new_session = _extract_codex_session(cp.stdout) or session_id
        if last:
            try:
                Path(last).unlink()
            except OSError:
                pass
    else:
        text = _extract_claude_text(cp.stdout)
        new_session = _extract_claude_session(cp.stdout) or session_id
    _append_session_output(workspace, cp.stdout, cp.stderr)
    codex_detail = _codex_error_detail(cp.stdout) if config.backend == "codex" else None
    if cp.returncode != 0 and codex_detail:
        text = ""
    console(f"  agent[propose-ws] -> exit {cp.returncode} ({duration:.1f}s)")
    if cp.returncode != 0:
        detail = codex_detail or (cp.stderr or cp.stdout or text or "").strip()
        if detail:
            console(f"  agent[propose-ws] error: {detail[-500:]}")
        raise AgentError(f"{config.backend} workspace session exited {cp.returncode}: {detail[-2000:]}")
    return AgentResult(text.strip(), cp.stdout, prompt, config.backend, model, cp.returncode,
                       duration, new_session, cp.stderr)
