"""Filesystem paths used by the flow, derived from the repo root + domain name.

Everything for one run lives under a SINGLE output dir, with all per-side
artifacts consolidated under ``generator/`` and ``adversary/`` subdirs:

    pypddl-datasets generator resources                              (input)
    <run_root>/<domain>/<run_id>/   (default; output_<domain>/ only if run_root is unset)
        run.log                      (the single live, timestamped log: timeline + narrative)
        initialize/
        generator/
        adversary/
        finalize/ or failure/
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace
import re
from pathlib import Path

from pyrunir_mcp import get_generator_domain_path, get_generator_path


_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _validate_identifier(kind: str, value: str | None) -> None:
    if value is None:
        return
    if not _IDENTIFIER_RE.fullmatch(value):
        raise ValueError(f"{kind} must contain only letters, digits, '_' and '-': {value!r}")


def repo_root() -> Path:
    # paths.py lives at src/lmp/flow/paths.py -> repo root is 4 up.
    return Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Paths:
    root: Path
    domain_name: str
    # The CLI defaults run_root to "runs", so normal runs are isolated under
    # <run_root>/<domain>/<run_id>/ and never clobber each other.
    run_root: Path | None = None
    run_id: str | None = None

    def __post_init__(self) -> None:
        _validate_identifier("domain_name", self.domain_name)
        _validate_identifier("run_id", self.run_id)

    @property
    def domain_pddl(self) -> Path:
        return get_generator_domain_path(self.domain_name)

    @property
    def generator_py(self) -> Path:
        return get_generator_path(self.domain_name)

    @property
    def dl_docs(self) -> Path:
        return self.root.parent / "runir/docs/description_logic_syntax_semantics.tex"

    @property
    def output_dir(self) -> Path:
        if self.run_root is not None:
            return self.run_root / self.domain_name / (self.run_id or "run")
        suffix = f"_{self.run_id}" if self.run_id else ""
        return self.root / f"output_{self.domain_name}{suffix}"

    def reserve_output_dir(self) -> "Paths":
        """Create and return a paths object for a fresh, non-overwriting run dir."""
        base = self.output_dir
        for i in range(1, 10_000):
            if i == 1:
                candidate = base
            elif self.run_root is not None:
                candidate = base.with_name(f"{base.name}-{i:03d}")
            else:
                candidate = base.with_name(f"{base.name}_{i:03d}")
            try:
                candidate.mkdir(parents=True, exist_ok=False)
            except FileExistsError:
                continue
            if self.run_root is not None:
                return replace(self, run_id=candidate.name)
            prefix = f"output_{self.domain_name}_"
            run_id = candidate.name.removeprefix(prefix) if candidate.name.startswith(prefix) else None
            return replace(self, run_id=run_id)
        raise RuntimeError(f"could not allocate fresh run directory under {base.parent}")

    def side_dir(self, side: str) -> Path:
        """Per-side subdir holding the live workspace and node-local artifacts."""
        return self.output_dir / side

    def workspace_dir(self, side: str) -> Path:
        return self.side_dir(side) / "workspace"

    def cycle_dir(self, side: str, index: int) -> Path:
        return self.side_dir(side) / f"cycle_{index:03d}"

    def refinement_dir(self, side: str, cycle_index: int, refinement_index: int) -> Path:
        return self.cycle_dir(side, cycle_index) / f"refinement_{refinement_index:03d}"

    @property
    def initialize_dir(self) -> Path:
        return self.output_dir / "initialize"

    @property
    def finalize_dir(self) -> Path:
        return self.output_dir / "finalize"

    @property
    def test_data_dir(self) -> Path:
        return self.finalize_dir / "test_data"

    @property
    def failure_dir(self) -> Path:
        return self.output_dir / "failure"

    @property
    def result_json(self) -> Path:
        return self.finalize_dir / "result.json"

    @property
    def failure_result_json(self) -> Path:
        return self.failure_dir / "result.json"

    @property
    def run_log(self) -> Path:
        """The single live, timestamped log (phase/tool/agent timeline + narrative)."""
        return self.output_dir / "run.log"

    def agent_side_log(self, side: str) -> Path:
        return self.output_dir / f"agent.{side}.log"

    @property
    def final_module_program(self) -> Path:
        return self.finalize_dir / "winner_module_program.txt"

    def ensure_dirs(self) -> None:
        for d in (
            self.output_dir,
            self.initialize_dir,
            self.workspace_dir("generator"),
            self.workspace_dir("adversary"),
        ):
            d.mkdir(parents=True, exist_ok=True)


def make_paths(domain_name: str, run_root: Path | None = None, run_id: str | None = None) -> Paths:
    return Paths(root=repo_root(), domain_name=domain_name, run_root=run_root, run_id=run_id)
