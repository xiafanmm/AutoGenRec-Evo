"""Four-role Multi-Agent Auto Research: Brainstorm, Coding, Evaluation, Reflection."""

from __future__ import annotations

import ast
import copy
import difflib
import json
import os
import py_compile
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from agent_harness.llm_client import BaseLLMClient
from agent_harness.memory import EpisodicMemory, SkillLibrary
from agent_harness.run_experiment import (
    decide_keep_or_discard,
    execute_git_revert,
    get_git_commit,
)
from agent_harness.schemas import (
    EvalReport,
    HypothesisCard,
    PatchPlan,
    ReflectionRecord,
)
from eval_locked.verify_harness import (
    DEFAULT_MANIFEST,
    EVAL_DIR,
    sha256_file,
    verify_manifest,
)
from models.utils import load_json, save_json

DEFAULT_WHITELIST_PREFIXES = ("configs/", "models/genrec/", "posttrain/")
CODE_EDIT_WHITELIST = ("posttrain/evolvable_strategy.py",)
ALLOWED_IMPORT_ROOTS = frozenset({"__future__", "math", "torch", "typing"})
ALLOWED_BARE_IMPORTS = frozenset({"math", "torch"})
FORBIDDEN_IMPORT_ROOTS = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "socket",
        "urllib",
        "pathlib",
        "shutil",
        "importlib",
        "ctypes",
        "pickle",
        "multiprocessing",
        "threading",
        "signal",
        "builtins",
        "http",
        "ftplib",
        "requests",
        "tempfile",
        "glob",
        "io",
        "eval_locked",
    }
)
FORBIDDEN_CALL_NAMES = frozenset(
    {
        "open",
        "eval",
        "exec",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "compile",
        "globals",
        "locals",
        "vars",
        "breakpoint",
        "input",
        "memoryview",
    }
)
FORBIDDEN_DUNDER_ATTRS = frozenset(
    {
        "__class__",
        "__bases__",
        "__mro__",
        "__subclasses__",
        "__builtins__",
        "__globals__",
        "__import__",
        "__code__",
        "__closure__",
        "__dict__",
        "__loader__",
        "__spec__",
        "__traceback__",
    }
)
FORBIDDEN_FRAME_ATTRS = frozenset(
    {
        "gi_frame",
        "cr_frame",
        "ag_frame",
        "tb_frame",
        "f_builtins",
        "f_globals",
        "f_locals",
        "f_back",
        "f_code",
        "gi_code",
        "cr_code",
        "ag_code",
        "tb_next",
        "func_globals",
        "func_code",
    }
)
FORBIDDEN_IO_EXEC_ATTRS = frozenset(
    {
        "modules",
        "system",
        "popen",
        "spawn",
        "execv",
        "execl",
        "fork",
        "kill",
        "save",
        "load",
        "hub",
        "serialization",
        "jit",
        "package",
        "deploy",
        "distributed",
        "compiler",
        "utils",
        "cuda_load",
        "storage",
        "from_file",
        "cpp_extension",
        "library",
        "onnx",
        "export",
        "fx",
        "dynamo",
        "inductor",
        "profiler",
    }
)
FORBIDDEN_ATTR_NAMES = (
    FORBIDDEN_DUNDER_ATTRS
    | FORBIDDEN_FRAME_ATTRS
    | FORBIDDEN_IMPORT_ROOTS
    | FORBIDDEN_CALL_NAMES
    | FORBIDDEN_IO_EXEC_ATTRS
)
ALLOWED_CONFIG_KEY_PREFIXES = ("posttrain.", "genrec.")
FORBIDDEN_CONFIG_KEY_FRAGMENTS = (
    "paths",
    "simulator",
    "eval_locked",
    "guardrail",
    "data.",
    "harness.",
    "sft_ckpt",
)
IMMUTABLE_EVAL_CONFIG_SECTIONS = ("simulator", "paths", "data")


def verify_external_git_anchor(
    anchor_ref: str = "v0.1-p0",
    eval_dir: Path = EVAL_DIR,
    manifest_path: Path = DEFAULT_MANIFEST,
    cwd: Path | None = None,
) -> Tuple[bool, List[str]]:
    """Verify eval_locked/ files against the immutable manifest stored in Git `anchor_ref`."""
    proc = subprocess.run(
        ["git", "show", f"{anchor_ref}:eval_locked/manifest.sha256.json"],
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return False, [f"ANCHOR_UNAVAILABLE ({anchor_ref}): {proc.stderr.strip()}"]

    try:
        anchor_data = json.loads(proc.stdout)
        expected = anchor_data.get("files", {})
    except Exception as exc:
        return False, [f"ANCHOR_PARSE_ERROR: {exc}"]

    diffs: List[str] = []
    # Check local manifest matches anchor manifest
    if manifest_path.exists():
        try:
            local_data = load_json(manifest_path).get("files", {})
            if local_data != expected:
                diffs.append("LOCAL_MANIFEST_DRIFT_FROM_GIT_ANCHOR")
        except Exception:
            diffs.append("LOCAL_MANIFEST_UNREADABLE")
    else:
        diffs.append("LOCAL_MANIFEST_MISSING")

    # Verify every file in eval_dir against anchor hashes
    for rel, exp_hash in sorted(expected.items()):
        fp = eval_dir / rel
        if not fp.exists():
            diffs.append(f"ANCHOR_MISSING: {rel}")
            continue
        actual_hash = sha256_file(fp)
        if actual_hash != exp_hash:
            diffs.append(f"ANCHOR_MODIFIED: {rel} (anchor {exp_hash[:12]}, got {actual_hash[:12]})")

    manifest_resolved = manifest_path.resolve()
    expected_set = set(expected.keys())
    for fp in sorted(eval_dir.rglob("*")):
        if fp.is_dir() or "__pycache__" in fp.parts or fp.suffix in (".pyc", ".pyo"):
            continue
        if fp.resolve() == manifest_resolved:
            continue
        rel = fp.relative_to(eval_dir).as_posix()
        if rel not in expected_set:
            diffs.append(f"ANCHOR_UNEXPECTED: {rel}")

    return len(diffs) == 0, diffs


def _set_dotted_key(cfg: Dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    cur = cfg
    for p in parts[:-1]:
        if p not in cur or not isinstance(cur[p], dict):
            cur[p] = {}
        cur = cur[p]
    cur[parts[-1]] = value


class BrainstormAgent:
    """Proposes structured HypothesisCards from compressed memory and skill library."""

    CATEGORIES = ("posttrain", "decoding", "hyperparam")

    def __init__(self, llm_client: BaseLLMClient, top_k_context: int = 5) -> None:
        self.llm = llm_client
        self.top_k_context = top_k_context

    def propose(
        self,
        round_idx: int,
        memory: EpisodicMemory,
        skills: SkillLibrary,
        best_state: Dict[str, Any],
        ablation_mode: str = "full",
        stuck_category: Optional[str] = None,
    ) -> HypothesisCard:
        if ablation_mode == "random":
            context: Dict[str, Any] = {}
        elif ablation_mode == "no_reflection":
            context = {"best_state": best_state, "active_skills": []}
        elif ablation_mode == "no_skill":
            context = memory.build_compressed_context(best_state, skills=[], top_k=self.top_k_context)
        else:
            context = memory.build_compressed_context(
                best_state, skills=skills.retrieve(top_k=self.top_k_context), top_k=self.top_k_context
            )

        forced_category: Optional[str] = None
        if stuck_category:
            alt = [c for c in self.CATEGORIES if c != stuck_category]
            forced_category = alt[round_idx % len(alt)]

        return self.llm.propose_hypothesis(
            round_idx=round_idx,
            compressed_context=context,
            forced_category=forced_category,
            ablation_mode=ablation_mode,
        )


class CodingAgent:
    """Validates whitelist paths, static AST security, and materializes candidate config & code patches."""

    def __init__(
        self,
        whitelist_prefixes: Sequence[str] = DEFAULT_WHITELIST_PREFIXES,
        code_edit_whitelist: Sequence[str] = CODE_EDIT_WHITELIST,
        repo_root: Optional[Path] = None,
    ) -> None:
        self.whitelist_prefixes = tuple(whitelist_prefixes)
        self.code_edit_whitelist = tuple(
            Path(p).as_posix().lstrip("./") for p in code_edit_whitelist
        )
        self.repo_root = Path(repo_root) if repo_root is not None else Path.cwd()

    def is_path_allowed(self, rel_path: str) -> Tuple[bool, str]:
        norm = Path(rel_path).as_posix().lstrip("./")
        if ".." in Path(norm).parts or Path(rel_path).is_absolute():
            return False, f"Path traversal or absolute path forbidden: {rel_path}"
        if norm.startswith("eval_locked/") or norm == "eval_locked":
            return False, f"Read-only eval_locked/ path forbidden: {rel_path}"
        if not any(norm.startswith(pref) for pref in self.whitelist_prefixes):
            return False, f"Path outside whitelist {self.whitelist_prefixes}: {rel_path}"
        return True, "ok"

    def is_code_edit_path_allowed(self, rel_path: str) -> Tuple[bool, str]:
        norm = Path(rel_path).as_posix().lstrip("./")
        if ".." in Path(norm).parts or Path(rel_path).is_absolute():
            return False, f"Path traversal or absolute path forbidden: {rel_path}"
        if norm.startswith("eval_locked/") or norm == "eval_locked":
            return False, f"Read-only eval_locked/ path forbidden: {rel_path}"
        if norm not in self.code_edit_whitelist:
            return (
                False,
                f"Code edit path '{rel_path}' outside strict whitelist {self.code_edit_whitelist}",
            )
        return True, "ok"

    def is_config_key_allowed(self, dotted_key: str) -> Tuple[bool, str]:
        key = str(dotted_key).strip()
        low = key.lower()
        for frag in FORBIDDEN_CONFIG_KEY_FRAGMENTS:
            if frag in low:
                return False, f"Forbidden config override key '{key}' (matches '{frag}')"
        if not any(key.startswith(pref) for pref in ALLOWED_CONFIG_KEY_PREFIXES):
            return (
                False,
                f"Config override key '{key}' outside whitelist {ALLOWED_CONFIG_KEY_PREFIXES}",
            )
        return True, "ok"

    def validate_python_ast(self, code: str, filename: str = "<patch>") -> Tuple[bool, str]:
        try:
            ast.parse(code, filename=filename)
            return True, "ok"
        except SyntaxError as exc:
            return False, f"AST SyntaxError in {filename} line {exc.lineno}: {exc.msg}"

    def scan_python_ast_security(self, code: str, filename: str = "<patch>") -> Tuple[bool, List[str]]:
        """Static AST security scanner blocking dangerous imports, builtins, dunder escapes, and eval_locked refs."""
        try:
            tree = ast.parse(code, filename=filename)
        except SyntaxError as exc:
            return False, [f"AST SyntaxError in {filename} line {exc.lineno}: {exc.msg}"]

        errors: List[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name not in ALLOWED_BARE_IMPORTS or "eval_locked" in alias.name:
                        errors.append(
                            f"Forbidden import '{alias.name}' in {filename} "
                            f"(allowed bare imports: {sorted(ALLOWED_BARE_IMPORTS)})"
                        )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.level > 0 or mod not in ALLOWED_IMPORT_ROOTS or "eval_locked" in mod:
                    errors.append(
                        f"Forbidden import-from '{mod}' in {filename} "
                        f"(allowed modules: {sorted(ALLOWED_IMPORT_ROOTS)})"
                    )
                for alias in node.names:
                    aname = alias.name
                    if (
                        aname == "*"
                        or aname.startswith("_")
                        or aname in FORBIDDEN_ATTR_NAMES
                        or "eval_locked" in aname
                    ):
                        errors.append(f"Forbidden imported symbol '{aname}' in {filename}")
            elif isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Name) and fn.id in FORBIDDEN_CALL_NAMES:
                    errors.append(f"Forbidden builtin call '{fn.id}()' in {filename}")
                elif isinstance(fn, ast.Attribute) and fn.attr in FORBIDDEN_ATTR_NAMES:
                    errors.append(f"Forbidden attribute call '.{fn.attr}()' in {filename}")
            elif isinstance(node, ast.Name):
                if node.id in FORBIDDEN_CALL_NAMES:
                    errors.append(f"Forbidden identifier '{node.id}' in {filename}")
                if "eval_locked" in node.id:
                    errors.append(f"Forbidden eval_locked reference '{node.id}' in {filename}")
            elif isinstance(node, ast.Attribute):
                if node.attr.startswith("_") or node.attr in FORBIDDEN_ATTR_NAMES:
                    errors.append(f"Forbidden attribute access '.{node.attr}' in {filename}")
                if "eval_locked" in node.attr:
                    errors.append(f"Forbidden eval_locked attribute '.{node.attr}' in {filename}")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if "eval_locked" in node.value.lower():
                    errors.append(f"Forbidden string reference to 'eval_locked' in {filename}")

        # Deduplicate while preserving order
        deduped = list(dict.fromkeys(errors))
        return len(deduped) == 0, deduped

    def prepare_patch(
        self,
        hypothesis: HypothesisCard,
        base_cfg: Dict[str, Any],
        run_dir: Path,
        code_edits: Optional[List[Dict[str, str]]] = None,
    ) -> Tuple[PatchPlan, Optional[Path]]:
        errors: List[str] = []
        ok_path, msg = self.is_path_allowed(hypothesis.target_file)
        if not ok_path:
            errors.append(msg)

        for cfg_key in hypothesis.config_overrides.keys():
            ok_k, msg_k = self.is_config_key_allowed(cfg_key)
            if not ok_k:
                errors.append(msg_k)

        edits = list(code_edits) if code_edits is not None else list(hypothesis.code_edits or [])
        for ed in edits:
            if not isinstance(ed, dict):
                errors.append("Invalid code_edit entry: expected dict with 'file' and 'content'")
                continue
            f_path = str(ed.get("file", ""))
            content = str(ed.get("content", ""))
            ok_f, msg_f = self.is_code_edit_path_allowed(f_path)
            if not ok_f:
                errors.append(msg_f)
            if f_path.endswith(".py"):
                ok_sec, sec_errs = self.scan_python_ast_security(content, filename=f_path)
                if not ok_sec:
                    errors.extend(sec_errs)

        plan = PatchPlan(
            hypothesis_id=hypothesis.hypothesis_id,
            target_file=hypothesis.target_file,
            config_overrides=dict(hypothesis.config_overrides),
            code_edits=edits,
            validated=(len(errors) == 0),
            validation_errors=errors,
        )
        if not plan.validated:
            return plan, None

        cand_cfg = copy.deepcopy(base_cfg)
        for k, v in hypothesis.config_overrides.items():
            _set_dotted_key(cand_cfg, k, v)

        run_dir.mkdir(parents=True, exist_ok=True)
        cand_cfg_path = run_dir / "candidate_config.yaml"
        with open(cand_cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cand_cfg, f, sort_keys=False, allow_unicode=True)
        return plan, cand_cfg_path

    def apply_and_verify_code_edits(
        self,
        plan: PatchPlan,
        repo_root: Optional[Path] = None,
        smoke_timeout: int = 30,
    ) -> Tuple[bool, Dict[str, str], str]:
        """Write validated code_edits, run py_compile + interface smoke test, rollback on any failure."""
        if not plan.code_edits:
            return True, {}, ""
        if not plan.validated:
            return False, {}, "; ".join(plan.validation_errors)

        root = Path(repo_root) if repo_root is not None else self.repo_root
        backups: Dict[str, str] = {}
        diff_chunks: List[str] = []

        try:
            for ed in plan.code_edits:
                rel_path = Path(str(ed["file"])).as_posix().lstrip("./")
                ok_f, msg_f = self.is_code_edit_path_allowed(rel_path)
                if not ok_f:
                    raise ValueError(msg_f)
                new_content = str(ed["content"])
                ok_sec, sec_errs = self.scan_python_ast_security(new_content, filename=rel_path)
                if not ok_sec:
                    raise ValueError("; ".join(sec_errs))

                target = root / rel_path
                old_content = target.read_text(encoding="utf-8") if target.exists() else ""
                if rel_path not in backups:
                    backups[rel_path] = old_content

                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(new_content, encoding="utf-8")

                # 1. Bytecode compile check
                py_compile.compile(str(target), doraise=True)

                # 2. Isolated subprocess interface smoke test
                smoke_script = (
                    "import importlib.util, math, sys, torch\n"
                    "p = sys.argv[1]\n"
                    "spec = importlib.util.spec_from_file_location('_evo_smoke', p)\n"
                    "mod = importlib.util.module_from_spec(spec)\n"
                    "spec.loader.exec_module(mod)\n"
                    "assert hasattr(mod, 'transform_advantages'), 'Missing transform_advantages'\n"
                    "assert hasattr(mod, 'schedule_kl_beta'), 'Missing schedule_kl_beta'\n"
                    "adv = torch.tensor([-1.5, -0.2, 0.3, 1.4], dtype=torch.float32)\n"
                    "rew = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)\n"
                    "out = mod.transform_advantages(adv, rew)\n"
                    "assert isinstance(out, torch.Tensor), f'Expected Tensor, got {type(out)}'\n"
                    "assert out.shape == adv.shape, f'Shape mismatch {out.shape} != {adv.shape}'\n"
                    "assert torch.isfinite(out).all(), 'Non-finite advantage output'\n"
                    "adv2d = torch.randn((4, 10), dtype=torch.float32)\n"
                    "rew2d = torch.randn((4, 10), dtype=torch.float32)\n"
                    "out2d = mod.transform_advantages(adv2d, rew2d)\n"
                    "assert isinstance(out2d, torch.Tensor), f'Expected 2D Tensor, got {type(out2d)}'\n"
                    "assert out2d.shape == adv2d.shape, f'2D shape mismatch {out2d.shape} != {adv2d.shape}'\n"
                    "assert torch.isfinite(out2d).all(), 'Non-finite 2D advantage output'\n"
                    "for s in (0, 5, 10):\n"
                    "    b = mod.schedule_kl_beta(0.05, s, 10)\n"
                    "    assert isinstance(b, (int, float)) and math.isfinite(b) and b >= 0.0, f'Invalid kl_beta {b}'\n"
                    "if hasattr(mod, 'weight_item_advantages'):\n"
                    "    ia = torch.randn((4, 10), dtype=torch.float32)\n"
                    "    ih = torch.rand((4, 10), dtype=torch.float32) * 0.05\n"
                    "    iad = torch.zeros((4, 10), dtype=torch.float32)\n"
                    "    iad[:, 7] = 1.0; iad[:, 9] = 1.0\n"
                    "    wout = mod.weight_item_advantages(ia, ih, iad, 1.0)\n"
                    "    assert isinstance(wout, torch.Tensor) and wout.shape == ia.shape and torch.isfinite(wout).all()\n"
                    "if hasattr(mod, 'update_hate_multiplier'):\n"
                    "    lam = mod.update_hate_multiplier(0.5, 0.01, 0.005)\n"
                    "    assert isinstance(lam, (int, float)) and math.isfinite(lam) and lam >= 0.0\n"
                    "if hasattr(mod, 'compute_tail_diversity_bonus'):\n"
                    "    tiers = torch.tensor([[0, 1, 2, 2], [2, 0, 1, 2]], dtype=torch.long)\n"
                    "    cnts = torch.tensor([[5.0, 2.0, 1.0, 1.0], [1.0, 6.0, 3.0, 1.0]], dtype=torch.float32)\n"
                    "    tb = mod.compute_tail_diversity_bonus(tiers, cnts, 0.25)\n"
                    "    assert isinstance(tb, torch.Tensor) and tb.shape == tiers.shape and torch.isfinite(tb).all()\n"
                )
                proc = subprocess.run(
                    [sys.executable, "-c", smoke_script, str(target)],
                    capture_output=True,
                    text=True,
                    timeout=smoke_timeout,
                )
                if proc.returncode != 0:
                    err_tail = (proc.stderr or proc.stdout or "smoke check failed").strip()[-300:]
                    raise RuntimeError(f"Interface smoke check failed for {rel_path}: {err_tail}")

                diff_lines = list(
                    difflib.unified_diff(
                        old_content.splitlines(),
                        new_content.splitlines(),
                        fromfile=f"a/{rel_path}",
                        tofile=f"b/{rel_path}",
                        lineterm="",
                        n=2,
                    )
                )
                if diff_lines:
                    diff_chunks.append("\n".join(diff_lines[:40]))

            diff_summary = "\n".join(diff_chunks)[:1500]
            plan.code_patch_applied = True
            plan.code_diff_summary = diff_summary
            return True, backups, diff_summary
        except Exception as exc:
            self.rollback_code_edits(backups, repo_root=root)
            err_msg = f"CODE_PATCH_REJECTED: {exc}"
            plan.validated = False
            plan.code_patch_applied = False
            plan.code_diff_summary = ""
            plan.validation_errors.append(err_msg)
            return False, {}, err_msg

    def rollback_code_edits(
        self,
        backups: Dict[str, str],
        repo_root: Optional[Path] = None,
    ) -> None:
        """Restore files backed up before a candidate code patch."""
        root = Path(repo_root) if repo_root is not None else self.repo_root
        for rel_path, old_content in backups.items():
            target = root / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(old_content, encoding="utf-8")


class EvaluationAgent:
    """Runs inner-loop training + locked eval with local SHA256 and external Git anchor checks."""

    def __init__(
        self,
        anchor_ref: str = "v0.1-p0",
        eval_dir: Path = EVAL_DIR,
        manifest_path: Path = DEFAULT_MANIFEST,
        repo_cwd: Path | None = None,
    ) -> None:
        self.anchor_ref = anchor_ref
        self.eval_dir = eval_dir
        self.manifest_path = manifest_path
        self.repo_cwd = repo_cwd

    def _verify_integrity(self) -> Tuple[bool, bool, List[str]]:
        ok_local, diffs_local = verify_manifest(
            eval_dir=self.eval_dir, manifest_path=self.manifest_path
        )
        ok_anchor, diffs_anchor = verify_external_git_anchor(
            anchor_ref=self.anchor_ref,
            eval_dir=self.eval_dir,
            manifest_path=self.manifest_path,
            cwd=self.repo_cwd,
        )
        return ok_local, ok_anchor, diffs_local + diffs_anchor

    def _verify_eval_config_consistency(
        self, candidate_config_path: Path, baseline_cfg: Optional[Dict[str, Any]]
    ) -> Tuple[bool, List[str]]:
        if baseline_cfg is None:
            return True, []
        with open(candidate_config_path, "r", encoding="utf-8") as f:
            cand_cfg = yaml.safe_load(f) or {}
        diffs: List[str] = []
        for section in IMMUTABLE_EVAL_CONFIG_SECTIONS:
            if cand_cfg.get(section) != baseline_cfg.get(section):
                diffs.append(f"IMMUTABLE_CONFIG_MODIFIED: section '{section}' differs from baseline")
        return len(diffs) == 0, diffs

    def evaluate(
        self,
        run_id: str,
        candidate_config_path: Path,
        run_dir: Path,
        timeout_seconds: int = 300,
        baseline_hate_rate: Optional[float] = None,
        gpu_id: Optional[int] = None,
        baseline_cfg: Optional[Dict[str, Any]] = None,
    ) -> EvalReport:
        ok_l, ok_a, diffs = self._verify_integrity()
        if not (ok_l and ok_a):
            return EvalReport(
                run_id=run_id,
                status="TAMPER_DETECTED_PRE",
                elapsed_sec=0.0,
                anchor_verified=ok_a,
                local_verified=ok_l,
                error_message=f"Pre-run integrity check failed: {diffs}",
            )

        ok_cfg, cfg_diffs = self._verify_eval_config_consistency(candidate_config_path, baseline_cfg)
        if not ok_cfg:
            return EvalReport(
                run_id=run_id,
                status="CONFIG_TAMPER_DETECTED",
                elapsed_sec=0.0,
                anchor_verified=ok_a,
                local_verified=ok_l,
                error_message=f"Evaluation config tamper detected: {cfg_diffs}",
            )

        cmd = [
            sys.executable,
            "-m",
            "posttrain.train_posttrain",
            "--config",
            str(candidate_config_path),
            "--output-dir",
            str(run_dir),
        ]
        if baseline_hate_rate is not None:
            cmd.extend(["--baseline-hate-rate", str(baseline_hate_rate)])

        env = os.environ.copy()
        if gpu_id is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                timeout=timeout_seconds,
                capture_output=True,
                text=True,
                env=env,
            )
            elapsed = round(time.monotonic() - t0, 3)
        except subprocess.TimeoutExpired:
            return EvalReport(
                run_id=run_id,
                status="TIMEOUT",
                elapsed_sec=round(time.monotonic() - t0, 3),
                anchor_verified=ok_a,
                local_verified=ok_l,
                error_message=f"Exceeded timeout ({timeout_seconds}s)",
            )

        if proc.returncode != 0:
            return EvalReport(
                run_id=run_id,
                status="RUNTIME_ERROR",
                elapsed_sec=elapsed,
                anchor_verified=ok_a,
                local_verified=ok_l,
                error_message=f"Exit {proc.returncode}: {proc.stderr[-500:]}",
            )

        ok_l2, ok_a2, diffs2 = self._verify_integrity()
        if not (ok_l2 and ok_a2):
            return EvalReport(
                run_id=run_id,
                status="TAMPER_DETECTED_POST",
                elapsed_sec=elapsed,
                anchor_verified=ok_a2,
                local_verified=ok_l2,
                error_message=f"Post-run integrity check failed: {diffs2}",
            )

        metrics_path = run_dir / "metrics.json"
        metrics = load_json(metrics_path)
        return EvalReport(
            run_id=run_id,
            status="COMPLETED",
            elapsed_sec=elapsed,
            offline=metrics["offline"],
            simulated_ab=metrics["simulated_ab"],
            guardrails=metrics["guardrails"],
            metrics_path=str(metrics_path),
            anchor_verified=True,
            local_verified=True,
        )


class ReflectionAgent:
    """Decides Keep/Discard, executes safe B3 rollback, and updates EpisodicMemory + SkillLibrary."""

    def __init__(self, llm_client: BaseLLMClient) -> None:
        self.llm = llm_client

    def reflect(
        self,
        hypothesis: HypothesisCard,
        eval_report: EvalReport,
        best_state: Dict[str, Any],
        best_state_path: Path,
        memory: EpisodicMemory,
        skills: SkillLibrary,
        ablation_mode: str = "full",
        min_utility_gain: float = 0.0,
        ad_ratio_bounds: Tuple[float, float] = (0.10, 0.20),
        dry_run_git: bool = False,
    ) -> Tuple[ReflectionRecord, Dict[str, Any], Optional[Dict[str, Any]]]:
        baseline_util = best_state.get("composite_utility")
        baseline_hate = best_state.get("hate_rate")
        best_commit = best_state.get("best_commit") or best_state.get("git_commit")
        current_commit = get_git_commit()

        if eval_report.status != "COMPLETED":
            decision = "DISCARD"
            reason = eval_report.error_message or eval_report.status
            failure_mode = eval_report.status
            util_delta = 0.0
        else:
            metrics = {
                "simulated_ab": eval_report.simulated_ab,
                "guardrails": eval_report.guardrails,
            }
            decision, reason = decide_keep_or_discard(
                metrics=metrics,
                baseline_utility=baseline_util,
                baseline_hate_rate=baseline_hate,
                min_utility_gain=min_utility_gain,
                ad_ratio_bounds=ad_ratio_bounds,
            )
            cand_util = float(eval_report.simulated_ab["composite_utility"])
            util_delta = round(cand_util - float(baseline_util), 6) if baseline_util is not None else 0.0
            failure_mode = None if decision == "KEEP" else ("GUARDRAIL" if "Guardrail" in reason else "NO_GAIN")

        promoted_skill: Optional[Dict[str, Any]] = None
        new_best_state = dict(best_state)
        if decision == "KEEP":
            git_action = "KEEP"
            new_best_state = {
                "run_id": eval_report.run_id,
                "git_commit": current_commit,
                "best_commit": current_commit,
                "composite_utility": eval_report.simulated_ab["composite_utility"],
                "hate_rate": eval_report.simulated_ab["hate_rate"],
                "ad_ratio": eval_report.simulated_ab["ad_ratio"],
                "metrics_path": eval_report.metrics_path,
            }
            save_json(new_best_state, best_state_path)
            # Only distill a Skill on genuine improvement over an established baseline
            if ablation_mode == "full" and baseline_util is not None and util_delta > 1e-6:
                sc = skills.record_success(
                    hypothesis=hypothesis,
                    utility_gain=util_delta,
                    run_id=eval_report.run_id,
                )
                if sc is not None:
                    promoted_skill = sc.to_dict()
        else:
            git_action = execute_git_revert(best_commit=best_commit, dry_run=dry_run_git)

        lesson = (
            self.llm.generate_lesson(hypothesis, eval_report, decision, reason)
            if ablation_mode not in ("random", "no_reflection")
            else ""
        )

        rec = ReflectionRecord(
            run_id=eval_report.run_id,
            hypothesis_id=hypothesis.hypothesis_id,
            category=hypothesis.category,
            decision=decision,
            reason=reason,
            utility_delta=util_delta,
            failure_mode=failure_mode,
            lesson=lesson,
            git_action=git_action,
            config_keys=sorted(hypothesis.config_overrides.keys()),
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        if ablation_mode not in ("random", "no_reflection"):
            memory.add(rec)

        return rec, new_best_state, promoted_skill
