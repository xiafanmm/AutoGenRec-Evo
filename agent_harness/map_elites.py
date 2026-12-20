"""Pillar A — Recommended AlphaEvolve: 2D MAP-Elites Archive & Structured Code Evolution.

Maintains a 5x5 Quality-Diversity elite grid over (Tail Coverage@10, Composite Utility),
an Infeasible Buffer for near-guardrail crossover repair, exact 2D Pareto & Hypervolume
computation, and a zero-API deterministic AST code crossover/mutation engine strictly
guarded by CodingAgent's W1 AST whitelist and isolated subprocess smoke checks.
"""

from __future__ import annotations

import ast
import copy
import difflib
import json
import py_compile
import random
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from agent_harness.llm_client import OpenAICompatibleLLMClient
from agent_harness.roles import CODE_EDIT_WHITELIST, CodingAgent

DEFAULT_TAIL_COV_BINS: Tuple[float, ...] = (0.0, 0.005, 0.015, 0.03, 0.06, 1.000001)
DEFAULT_UTILITY_BINS: Tuple[float, ...] = (10.0, 22.0, 27.0, 30.0, 32.0, float("inf"))


@dataclass
class Genome:
    """Immutable/serializable individual in the 2D MAP-Elites population."""

    genome_id: str
    parent_ids: Tuple[str, ...]
    generation: int
    config_overrides: Dict[str, Any]
    strategy_code: str
    utility: float
    tail_cov: float
    hate_rate: float
    ad_ratio: float
    guardrails_passed: bool
    cell_xy: Optional[Tuple[int, int]] = None
    mutation_op: str = "seed"
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "genome_id": self.genome_id,
            "parent_ids": list(self.parent_ids),
            "generation": int(self.generation),
            "config_overrides": dict(self.config_overrides),
            "strategy_code": self.strategy_code,
            "utility": round(float(self.utility), 6),
            "tail_cov": round(float(self.tail_cov), 6),
            "hate_rate": round(float(self.hate_rate), 6),
            "ad_ratio": round(float(self.ad_ratio), 6),
            "guardrails_passed": bool(self.guardrails_passed),
            "cell_xy": list(self.cell_xy) if self.cell_xy is not None else None,
            "mutation_op": self.mutation_op,
            "metrics": dict(self.metrics),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Genome":
        xy = data.get("cell_xy")
        return cls(
            genome_id=str(data["genome_id"]),
            parent_ids=tuple(str(p) for p in data.get("parent_ids", ())),
            generation=int(data.get("generation", 0)),
            config_overrides=dict(data.get("config_overrides", {})),
            strategy_code=str(data.get("strategy_code", "")),
            utility=float(data.get("utility", 0.0)),
            tail_cov=float(data.get("tail_cov", 0.0)),
            hate_rate=float(data.get("hate_rate", 0.0)),
            ad_ratio=float(data.get("ad_ratio", 0.0)),
            guardrails_passed=bool(data.get("guardrails_passed", False)),
            cell_xy=(int(xy[0]), int(xy[1])) if xy is not None else None,
            mutation_op=str(data.get("mutation_op", "seed")),
            metrics=dict(data.get("metrics", {})),
        )


def _bin_index(val: float, edges: Sequence[float]) -> int:
    n_bins = len(edges) - 1
    for i in range(n_bins):
        if val < edges[i + 1]:
            return i
    return n_bins - 1


class MAPElitesArchive:
    """5x5 2D Quality-Diversity Archive over (TailCov@10, Utility) + Infeasible Buffer."""

    def __init__(
        self,
        tail_cov_bins: Sequence[float] = DEFAULT_TAIL_COV_BINS,
        utility_bins: Sequence[float] = DEFAULT_UTILITY_BINS,
        eta: float = 10.0,
        max_infeasible: int = 16,
    ) -> None:
        self.tail_cov_bins = tuple(float(x) for x in tail_cov_bins)
        self.utility_bins = tuple(float(x) for x in utility_bins)
        self.nx = len(self.tail_cov_bins) - 1
        self.ny = len(self.utility_bins) - 1
        self.eta = float(eta)
        self.max_infeasible = max(1, int(max_infeasible))
        self.grid: Dict[Tuple[int, int], Genome] = {}
        self.infeasible_buffer: List[Genome] = []
        self.history: List[Genome] = []

    def fitness(self, genome: Genome) -> float:
        return float(genome.utility) + self.eta * float(genome.tail_cov)

    def cell_for(self, tail_cov: float, utility: float) -> Tuple[int, int]:
        return (_bin_index(float(tail_cov), self.tail_cov_bins), _bin_index(float(utility), self.utility_bins))

    def insert(self, genome: Genome) -> Tuple[bool, str]:
        self.history.append(genome)
        if not genome.guardrails_passed:
            self.infeasible_buffer.append(genome)
            self.infeasible_buffer.sort(key=lambda g: (abs(g.ad_ratio - 0.15) + max(0.0, g.hate_rate), -g.utility))
            self.infeasible_buffer = self.infeasible_buffer[: self.max_infeasible]
            return False, "infeasible_buffered"

        xy = self.cell_for(genome.tail_cov, genome.utility)
        genome.cell_xy = xy
        existing = self.grid.get(xy)
        if existing is None:
            self.grid[xy] = genome
            return True, f"inserted_new_cell_{xy}"
        if self.fitness(genome) > self.fitness(existing) + 1e-9:
            self.grid[xy] = genome
            return True, f"replaced_elite_{xy}"
        return False, f"dominated_in_cell_{xy}"

    def elites(self) -> List[Genome]:
        return list(self.grid.values())

    def _empty_neighbor_count(self, xy: Tuple[int, int]) -> int:
        x, y = xy
        cnt = 0
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nx_i, ny_i = x + dx, y + dy
            if 0 <= nx_i < self.nx and 0 <= ny_i < self.ny and (nx_i, ny_i) not in self.grid:
                cnt += 1
        return cnt

    def sample_parents(
        self, rng: random.Random, num_parents: int = 2, allow_infeasible_repair: bool = True
    ) -> List[Genome]:
        elites = self.elites()
        if not elites:
            return list(self.infeasible_buffer[:num_parents])

        # Novelty-weighted parent sampling: favor elites bordering empty cells
        weights = [1.0 + 1.5 * self._empty_neighbor_count(g.cell_xy or (0, 0)) for g in elites]
        chosen: List[Genome] = []
        pool = list(elites)
        w_pool = list(weights)

        if allow_infeasible_repair and self.infeasible_buffer and num_parents >= 2 and rng.random() < 0.2:
            # Pair 1 feasible elite with 1 near-feasible individual for crossover repair
            p1 = rng.choices(pool, weights=w_pool, k=1)[0]
            p2 = self.infeasible_buffer[0]
            return [p1, p2]

        while len(chosen) < num_parents and pool:
            pick_idx = rng.choices(range(len(pool)), weights=w_pool, k=1)[0]
            chosen.append(pool.pop(pick_idx))
            w_pool.pop(pick_idx)
        while len(chosen) < num_parents:
            chosen.append(elites[rng.randrange(len(elites))])
        return chosen

    def select_target_empty_cell(self, rng: random.Random) -> Tuple[int, int]:
        empties = [
            (x, y)
            for x in range(self.nx)
            for y in range(self.ny)
            if (x, y) not in self.grid
        ]
        if not empties:
            return (self.nx - 1, self.ny - 1)
        # Prefer high-tail-cov & high-utility frontier empty cells
        empties.sort(key=lambda xy: (xy[0] + xy[1], xy[0]), reverse=True)
        top_slice = empties[: max(1, min(4, len(empties)))]
        return rng.choice(top_slice)

    def compute_pareto_frontier(self) -> List[Genome]:
        """Return non-dominated feasible genomes maximizing (utility, tail_cov), sorted by utility asc."""
        feasible = [g for g in self.history if g.guardrails_passed]
        if not feasible:
            return []
        # Sort by utility desc, then tail_cov desc
        ordered = sorted(feasible, key=lambda g: (g.utility, g.tail_cov), reverse=True)
        frontier: List[Genome] = []
        best_tc = -1.0
        for g in ordered:
            if g.tail_cov > best_tc + 1e-12:
                frontier.append(g)
                best_tc = g.tail_cov
        frontier.sort(key=lambda g: g.utility)
        return frontier

    def compute_hypervolume(self, ref_point: Tuple[float, float] = (0.0, 0.0)) -> float:
        """Exact 2D Hypervolume dominated by feasible Pareto frontier above ref_point=(ref_u, ref_tc)."""
        ref_u, ref_tc = float(ref_point[0]), float(ref_point[1])
        frontier = self.compute_pareto_frontier()
        valid = [g for g in frontier if g.utility > ref_u and g.tail_cov > ref_tc]
        if not valid:
            return 0.0
        # `valid` is sorted by utility ascending; tail_cov is strictly descending
        hv = 0.0
        prev_u = ref_u
        for g in valid:
            hv += (float(g.utility) - prev_u) * (float(g.tail_cov) - ref_tc)
            prev_u = float(g.utility)
        return round(float(hv), 6)

    def to_summary_dict(self, ref_point: Tuple[float, float] = (0.0, 0.0)) -> Dict[str, Any]:
        frontier = self.compute_pareto_frontier()
        matrix: List[List[Optional[Dict[str, Any]]]] = [
            [None for _ in range(self.nx)] for _ in range(self.ny)
        ]
        for (ix, iy), g in self.grid.items():
            matrix[iy][ix] = {
                "genome_id": g.genome_id,
                "utility": round(g.utility, 4),
                "tail_cov": round(g.tail_cov, 4),
                "hate_rate": round(g.hate_rate, 5),
            }
        feasible = [g for g in self.history if g.guardrails_passed]
        return {
            "grid_shape": [self.ny, self.nx],
            "occupied_cells": len(self.grid),
            "total_cells": self.nx * self.ny,
            "occupancy_ratio": round(len(self.grid) / max(1, self.nx * self.ny), 4),
            "total_evaluated": len(self.history),
            "feasible_count": len(feasible),
            "infeasible_buffered": len(self.infeasible_buffer),
            "max_utility": round(max((g.utility for g in feasible), default=0.0), 6),
            "max_tail_cov": round(max((g.tail_cov for g in feasible), default=0.0), 6),
            "ref_point": [float(ref_point[0]), float(ref_point[1])],
            "hypervolume": self.compute_hypervolume(ref_point=ref_point),
            "pareto_frontier": [g.to_dict() for g in frontier],
            "grid_matrix": matrix,
        }

    def render_grid_markdown(self) -> str:
        x_headers = [f"TC[{self.tail_cov_bins[i]:.3f},{self.tail_cov_bins[i+1]:.3f})" for i in range(self.nx)]
        lines = ["| Utility \\\\ TailCov | " + " | ".join(x_headers) + " |"]
        lines.append("|:---" + "|---:" * self.nx + "|")
        for iy in range(self.ny - 1, -1, -1):
            y_hi = "inf" if self.utility_bins[iy + 1] == float("inf") else f"{self.utility_bins[iy + 1]:.1f}"
            row_label = f"U[{self.utility_bins[iy]:.1f},{y_hi})"
            cells = []
            for ix in range(self.nx):
                g = self.grid.get((ix, iy))
                cells.append(f"{g.utility:.2f} / {g.tail_cov:.3f}" if g is not None else "-")
            lines.append(f"| {row_label} | " + " | ".join(cells) + " |")
        return "\n".join(lines)


STRATEGY_HOOK_NAMES: Tuple[str, ...] = (
    "transform_advantages",
    "schedule_kl_beta",
    "weight_item_advantages",
    "update_hate_multiplier",
    "compute_tail_diversity_bonus",
)

MUTATION_TEMPLATES: Dict[str, Dict[str, List[str]]] = {
    "M1_adv_clip_rank": {
        "transform_advantages": [
            (
                "def transform_advantages(advantages: torch.Tensor, rewards: torch.Tensor) -> torch.Tensor:\n"
                "    _ = rewards\n"
                "    clipped = torch.clamp(advantages, min=-2.2, max=2.5)\n"
                "    return torch.where(clipped >= 0.0, clipped * 1.05, clipped * 0.85)\n"
            ),
            (
                "def transform_advantages(advantages: torch.Tensor, rewards: torch.Tensor) -> torch.Tensor:\n"
                "    _ = rewards\n"
                "    return 0.65 * torch.clamp(advantages, min=-2.5, max=2.5) + 0.35 * torch.tanh(advantages)\n"
            ),
            (
                "def transform_advantages(advantages: torch.Tensor, rewards: torch.Tensor) -> torch.Tensor:\n"
                "    _ = rewards\n"
                "    centered = advantages - advantages.mean()\n"
                "    scale = centered.std(unbiased=False).clamp_min(1e-6)\n"
                "    return torch.clamp(centered / scale, min=-2.0, max=2.0)\n"
            ),
        ]
    },
    "M2_kl_anneal": {
        "schedule_kl_beta": [
            (
                "def schedule_kl_beta(base_beta: float, step: int, total_steps: int) -> float:\n"
                "    progress = min(1.0, max(0.0, float(step) / float(max(1, total_steps))))\n"
                "    return max(0.0, float(base_beta) * (0.55 + 0.45 * math.cos(math.pi * progress)))\n"
            ),
            (
                "def schedule_kl_beta(base_beta: float, step: int, total_steps: int) -> float:\n"
                "    progress = min(1.0, max(0.0, float(step) / float(max(1, total_steps))))\n"
                "    return max(0.0, float(base_beta) * math.exp(-0.5 * progress))\n"
            ),
            (
                "def schedule_kl_beta(base_beta: float, step: int, total_steps: int) -> float:\n"
                "    progress = min(1.0, max(0.0, float(step) / float(max(1, total_steps))))\n"
                "    return max(0.0, float(base_beta) * (1.10 - 0.35 * progress))\n"
            ),
        ]
    },
    "M3_slot_hate_weight": {
        "weight_item_advantages": [
            (
                "def weight_item_advantages(\n"
                "    item_advantages: torch.Tensor,\n"
                "    item_hates: torch.Tensor,\n"
                "    is_ad: torch.Tensor,\n"
                "    hate_multiplier: float = 0.0,\n"
                ") -> torch.Tensor:\n"
                "    lam = max(0.0, float(hate_multiplier))\n"
                "    centered_hate = item_hates - item_hates.mean(dim=0, keepdim=True)\n"
                "    return item_advantages * (1.0 + 0.12 * is_ad) - lam * centered_hate * (1.0 + 0.6 * is_ad)\n"
            ),
            (
                "def weight_item_advantages(\n"
                "    item_advantages: torch.Tensor,\n"
                "    item_hates: torch.Tensor,\n"
                "    is_ad: torch.Tensor,\n"
                "    hate_multiplier: float = 0.0,\n"
                ") -> torch.Tensor:\n"
                "    lam = max(0.0, float(hate_multiplier))\n"
                "    centered_hate = item_hates - item_hates.mean(dim=0, keepdim=True)\n"
                "    org_boost = 1.0 + 0.08 * (1.0 - is_ad)\n"
                "    return item_advantages * org_boost - lam * torch.clamp(centered_hate, min=-0.2, max=0.5)\n"
            ),
        ]
    },
    "M4_dual_momentum": {
        "update_hate_multiplier": [
            (
                "def update_hate_multiplier(\n"
                "    lam: float,\n"
                "    batch_hate: float,\n"
                "    target_hate: float,\n"
                "    lr: float = 5.0,\n"
                "    max_lam: float = 20.0,\n"
                ") -> float:\n"
                "    gap = float(batch_hate) - float(target_hate)\n"
                "    step = float(lr) * (1.4 * gap if gap > 0.0 else 0.5 * gap)\n"
                "    return max(0.0, min(float(max_lam), float(lam) + step))\n"
            ),
            (
                "def update_hate_multiplier(\n"
                "    lam: float,\n"
                "    batch_hate: float,\n"
                "    target_hate: float,\n"
                "    lr: float = 5.0,\n"
                "    max_lam: float = 20.0,\n"
                ") -> float:\n"
                "    gap = float(batch_hate) - float(target_hate)\n"
                "    damped = 0.92 * float(lam) + float(lr) * max(-0.02, min(0.05, gap))\n"
                "    return max(0.0, min(float(max_lam), damped))\n"
            ),
        ]
    },
    "M5_tail_diversity": {
        "compute_tail_diversity_bonus": [
            (
                "def compute_tail_diversity_bonus(\n"
                "    item_tiers: torch.Tensor,\n"
                "    batch_exposure_counts: torch.Tensor,\n"
                "    tail_lambda: float = 0.0,\n"
                ") -> torch.Tensor:\n"
                "    lam = max(0.0, float(tail_lambda))\n"
                "    if lam == 0.0:\n"
                "        return torch.zeros_like(item_tiers, dtype=torch.float32)\n"
                "    is_tail = (item_tiers == 2).to(dtype=torch.float32)\n"
                "    inv_pop = torch.rsqrt(batch_exposure_counts.to(dtype=torch.float32).clamp_min(1.0))\n"
                "    return lam * is_tail * inv_pop\n"
            ),
            (
                "def compute_tail_diversity_bonus(\n"
                "    item_tiers: torch.Tensor,\n"
                "    batch_exposure_counts: torch.Tensor,\n"
                "    tail_lambda: float = 0.0,\n"
                ") -> torch.Tensor:\n"
                "    lam = max(0.0, float(tail_lambda))\n"
                "    if lam == 0.0:\n"
                "        return torch.zeros_like(item_tiers, dtype=torch.float32)\n"
                "    is_tail = (item_tiers == 2).to(dtype=torch.float32)\n"
                "    is_mid = (item_tiers == 1).to(dtype=torch.float32)\n"
                "    inv_log = 1.0 / torch.log1p(batch_exposure_counts.to(dtype=torch.float32).clamp_min(1.0))\n"
                "    return lam * (is_tail + 0.25 * is_mid) * inv_log\n"
            ),
        ]
    },
}


def _extract_ast_functions(code: str) -> Dict[str, str]:
    tree = ast.parse(code)
    lines = code.splitlines()
    funcs: Dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in STRATEGY_HOOK_NAMES:
            seg = "\n".join(lines[node.lineno - 1 : node.end_lineno]) + "\n"
            funcs[node.name] = seg
    return funcs


def _assemble_strategy_module(funcs: Dict[str, str], header_note: str = "MAP-Elites evolved strategy") -> str:
    defaults = {
        "transform_advantages": MUTATION_TEMPLATES["M1_adv_clip_rank"]["transform_advantages"][0],
        "schedule_kl_beta": MUTATION_TEMPLATES["M2_kl_anneal"]["schedule_kl_beta"][0],
        "weight_item_advantages": MUTATION_TEMPLATES["M3_slot_hate_weight"]["weight_item_advantages"][0],
        "update_hate_multiplier": MUTATION_TEMPLATES["M4_dual_momentum"]["update_hate_multiplier"][0],
        "compute_tail_diversity_bonus": MUTATION_TEMPLATES["M5_tail_diversity"]["compute_tail_diversity_bonus"][0],
    }
    body_parts = [f'"""{header_note}."""\n\nfrom __future__ import annotations\n\nimport math\n\nimport torch\n']
    for name in STRATEGY_HOOK_NAMES:
        body_parts.append(funcs.get(name, defaults[name]).rstrip() + "\n")
    return "\n\n".join(body_parts)


class StructuredCodeMutator:
    """Zero-API AST crossover & mutation engine + optional Real LLM compatibility layer."""

    CONFIG_SEARCH_SPACE: Dict[str, Sequence[Any]] = {
        "posttrain.grpo_kl_beta": (0.02, 0.04, 0.06, 0.09),
        "posttrain.lr": (1.5e-4, 2.5e-4, 3.5e-4),
        "posttrain.grpo_clip_eps": (0.15, 0.20, 0.25),
        "posttrain.reward_weights.hate_penalty": (4.0, 5.5, 7.0),
        "posttrain.tail_lambda": (0.0, 0.15, 0.35, 0.65, 1.0),
        "genrec.tail_boost": (0.0, 0.35, 0.80, 1.40, 2.20),
        "genrec.ad_slot_strategy": ("fatigue_aware", "late_nonconsec"),
        "genrec.temperature": (0.90, 1.00, 1.10),
    }

    def __init__(
        self,
        coding_agent: Optional[CodingAgent] = None,
        llm_client: Optional[OpenAICompatibleLLMClient] = None,
        smoke_timeout: int = 20,
    ) -> None:
        self.coding = coding_agent or CodingAgent(code_edit_whitelist=CODE_EDIT_WHITELIST)
        self.llm_client = llm_client
        self.smoke_timeout = int(smoke_timeout)

    def validate_strategy_code(self, code: str, filename: str = "posttrain/evolvable_strategy.py") -> Tuple[bool, List[str]]:
        """Enforce W1 AST whitelist security + py_compile + isolated subprocess 5-hook smoke test."""
        ok_path, msg_path = self.coding.is_code_edit_path_allowed(filename)
        if not ok_path:
            return False, [msg_path]
        ok_sec, sec_errs = self.coding.scan_python_ast_security(code, filename=filename)
        if not ok_sec:
            return False, sec_errs

        with tempfile.TemporaryDirectory(prefix="map_elites_ast_") as tmp:
            tmp_py = Path(tmp) / "evolvable_strategy.py"
            tmp_py.write_text(code, encoding="utf-8")
            try:
                py_compile.compile(str(tmp_py), doraise=True)
            except Exception as exc:
                return False, [f"py_compile failed: {exc}"]

            smoke_code = (
                "import importlib.util, math, sys, torch\n"
                "spec = importlib.util.spec_from_file_location('_me_smoke', sys.argv[1])\n"
                "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)\n"
                "a1 = torch.tensor([-1.5, -0.1, 0.4, 1.2]); r1 = torch.tensor([1.0, 2.0, 3.0, 4.0])\n"
                "o1 = mod.transform_advantages(a1, r1); assert o1.shape == a1.shape and torch.isfinite(o1).all()\n"
                "a2 = torch.randn(4, 10); r2 = torch.randn(4, 10)\n"
                "o2 = mod.transform_advantages(a2, r2); assert o2.shape == a2.shape and torch.isfinite(o2).all()\n"
                "b = mod.schedule_kl_beta(0.05, 3, 10); assert math.isfinite(b) and b >= 0.0\n"
                "if hasattr(mod, 'weight_item_advantages'):\n"
                "    w = mod.weight_item_advantages(a2, torch.rand(4, 10)*0.05, torch.zeros(4, 10), 1.0)\n"
                "    assert w.shape == a2.shape and torch.isfinite(w).all()\n"
                "if hasattr(mod, 'update_hate_multiplier'):\n"
                "    l = mod.update_hate_multiplier(0.5, 0.02, 0.01); assert math.isfinite(l) and l >= 0.0\n"
                "if hasattr(mod, 'compute_tail_diversity_bonus'):\n"
                "    t = mod.compute_tail_diversity_bonus(torch.tensor([[0,1,2,2]]), torch.tensor([[5.,2.,1.,1.]]), 0.5)\n"
                "    assert t.shape == (1, 4) and torch.isfinite(t).all()\n"
            )
            proc = subprocess.run(
                [sys.executable, "-c", smoke_code, str(tmp_py)],
                capture_output=True,
                text=True,
                timeout=self.smoke_timeout,
            )
            if proc.returncode != 0:
                return False, [(proc.stderr or proc.stdout or "smoke check failed").strip()[-300:]]
        return True, []

    def crossover_code(self, code_a: str, code_b: str) -> str:
        """AST function-level crossover: A provides advantage/KL hooks, B provides slot/dual/tail hooks."""
        fa = _extract_ast_functions(code_a)
        fb = _extract_ast_functions(code_b)
        merged: Dict[str, str] = {}
        for k in ("transform_advantages", "schedule_kl_beta"):
            if k in fa:
                merged[k] = fa[k]
            elif k in fb:
                merged[k] = fb[k]
        for k in ("weight_item_advantages", "update_hate_multiplier", "compute_tail_diversity_bonus"):
            if k in fb:
                merged[k] = fb[k]
            elif k in fa:
                merged[k] = fa[k]
        return _assemble_strategy_module(merged, header_note="MAP-Elites AST crossover offspring")

    def mutate_code(self, base_code: str, operator: str, rng: random.Random) -> str:
        """Apply one of M1..M5 structured AST template mutations to `base_code`."""
        if operator not in MUTATION_TEMPLATES:
            raise ValueError(f"Unknown mutation operator={operator!r}; expected one of {tuple(MUTATION_TEMPLATES)}")
        funcs = _extract_ast_functions(base_code)
        for fn_name, variants in MUTATION_TEMPLATES[operator].items():
            cur = funcs.get(fn_name, "").strip()
            alts = [v for v in variants if v.strip() != cur]
            funcs[fn_name] = rng.choice(alts if alts else variants)
        return _assemble_strategy_module(funcs, header_note=f"MAP-Elites mutated ({operator})")

    def _mutate_config(
        self,
        parent_a: Genome,
        parent_b: Optional[Genome],
        target_cell: Tuple[int, int],
        rng: random.Random,
    ) -> Dict[str, Any]:
        cfg_a = dict(parent_a.config_overrides)
        cfg_b = dict(parent_b.config_overrides) if parent_b is not None else {}
        merged: Dict[str, Any] = {}
        for k in set(cfg_a) | set(cfg_b):
            merged[k] = cfg_a[k] if (k in cfg_a and (k not in cfg_b or rng.random() < 0.5)) else cfg_b[k]

        # Steer tail exploration according to target_cell x-coordinate (TailCov axis)
        tx, _ty = target_cell
        tail_lam_choices = self.CONFIG_SEARCH_SPACE["posttrain.tail_lambda"]
        tail_boost_choices = self.CONFIG_SEARCH_SPACE["genrec.tail_boost"]
        merged["posttrain.tail_lambda"] = tail_lam_choices[min(tx, len(tail_lam_choices) - 1)]
        merged["genrec.tail_boost"] = tail_boost_choices[min(tx, len(tail_boost_choices) - 1)]

        # Mutate 1-2 additional allowed hyperparameters
        extra_keys = [k for k in self.CONFIG_SEARCH_SPACE if k not in ("posttrain.tail_lambda", "genrec.tail_boost")]
        for k in rng.sample(extra_keys, k=min(2, len(extra_keys))):
            merged[k] = rng.choice(list(self.CONFIG_SEARCH_SPACE[k]))
        # Enforce CodingAgent config key whitelist
        return {k: v for k, v in merged.items() if self.coding.is_config_key_allowed(k)[0]}

    def _try_llm_offspring(
        self,
        parent_a: Genome,
        parent_b: Genome,
        target_cell: Tuple[int, int],
    ) -> Optional[Tuple[Dict[str, Any], str, str]]:
        if self.llm_client is None:
            return None
        diff_txt = "\n".join(
            list(
                difflib.unified_diff(
                    parent_a.strategy_code.splitlines(),
                    parent_b.strategy_code.splitlines(),
                    fromfile="parent_a.py",
                    tofile="parent_b.py",
                    lineterm="",
                )
            )[:45]
        )
        sys_p = (
            "You are AlphaEvolve Code Crossover & Mutation Agent for AutoGenRec-Evo MAP-Elites.\n"
            "Given Parent A and Parent B strategy code + target empty 5x5 cell (tail_cov_bin, utility_bin), "
            "return ONLY valid JSON with keys: config_overrides (dict of allowed posttrain.*/genrec.* keys) "
            "and strategy_code (complete Python source for posttrain/evolvable_strategy.py using ONLY "
            "__future__, math, torch, typing imports)."
        )
        usr_p = json.dumps(
            {
                "target_cell_xy": list(target_cell),
                "parent_a": {
                    "utility": parent_a.utility,
                    "tail_cov": parent_a.tail_cov,
                    "config_overrides": parent_a.config_overrides,
                },
                "parent_b": {
                    "utility": parent_b.utility,
                    "tail_cov": parent_b.tail_cov,
                    "config_overrides": parent_b.config_overrides,
                },
                "parent_code_diff": diff_txt,
                "parent_a_code": parent_a.strategy_code,
            },
            ensure_ascii=False,
        )
        try:
            resp = self.llm_client._chat_json(sys_p, usr_p, temperature=0.45)
            cand_code = str(resp.get("strategy_code", "")).strip()
            ok, _errs = self.validate_strategy_code(cand_code)
            if not ok:
                return None
            raw_ov = resp.get("config_overrides") or {}
            clean_ov = {
                str(k): v
                for k, v in raw_ov.items()
                if self.coding.is_config_key_allowed(str(k))[0]
            }
            return clean_ov, cand_code, "llm_crossover_mutation"
        except Exception:
            return None

    def propose_offspring(
        self,
        parents: Sequence[Genome],
        archive: MAPElitesArchive,
        rng: random.Random,
        target_cell: Optional[Tuple[int, int]] = None,
    ) -> Tuple[Dict[str, Any], str, str, Tuple[str, ...]]:
        """Generate a verified (config_overrides, strategy_code, op_name, parent_ids) offspring."""
        p_a = parents[0]
        p_b = parents[1] if len(parents) >= 2 else parents[0]
        t_cell = target_cell or archive.select_target_empty_cell(rng)
        p_ids = (p_a.genome_id, p_b.genome_id) if p_b.genome_id != p_a.genome_id else (p_a.genome_id,)

        llm_out = self._try_llm_offspring(p_a, p_b, t_cell)
        if llm_out is not None:
            ov, code, op = llm_out
            return ov, code, op, p_ids

        crossed = self.crossover_code(p_a.strategy_code, p_b.strategy_code)
        op_names = list(MUTATION_TEMPLATES.keys())
        # Favor M5_tail_diversity when targeting higher tail-coverage columns
        op = "M5_tail_diversity" if (t_cell[0] >= 2 and rng.random() < 0.5) else rng.choice(op_names)
        mutated = self.mutate_code(crossed, op, rng)
        ok, errs = self.validate_strategy_code(mutated)
        if not ok:
            raise RuntimeError(f"Structured mutation {op} failed W1 validation: {errs}")
        ov = self._mutate_config(p_a, p_b, t_cell, rng)
        return ov, mutated, f"crossover+{op}", p_ids


EvalFn = Callable[[str, Dict[str, Any], str], Dict[str, Any]]


class MAPElitesEvolutionRunner:
    """Runs MAP-Elites 2D population evolution vs Single-Chain Keep/Revert baseline."""

    def __init__(
        self,
        eval_fn: EvalFn,
        mutator: Optional[StructuredCodeMutator] = None,
        tail_cov_bins: Sequence[float] = DEFAULT_TAIL_COV_BINS,
        utility_bins: Sequence[float] = DEFAULT_UTILITY_BINS,
        ref_point: Tuple[float, float] = (0.0, 0.0),
        eta: float = 10.0,
    ) -> None:
        self.eval_fn = eval_fn
        self.mutator = mutator or StructuredCodeMutator()
        self.tail_cov_bins = tuple(tail_cov_bins)
        self.utility_bins = tuple(utility_bins)
        self.ref_point = (float(ref_point[0]), float(ref_point[1]))
        self.eta = float(eta)

    def _build_seed_proposals(self, base_code: str) -> List[Tuple[Dict[str, Any], str, str]]:
        return [
            (
                {"posttrain.grpo_kl_beta": 0.04, "posttrain.tail_lambda": 0.0, "genrec.tail_boost": 0.0},
                base_code,
                "seed_utility_anchor",
            ),
            (
                {"posttrain.grpo_kl_beta": 0.04, "posttrain.tail_lambda": 0.45, "genrec.tail_boost": 0.90},
                self.mutator.mutate_code(base_code, "M5_tail_diversity", random.Random(101)),
                "seed_balanced_tail",
            ),
            (
                {"posttrain.grpo_kl_beta": 0.03, "posttrain.tail_lambda": 0.90, "genrec.tail_boost": 1.80},
                self.mutator.mutate_code(
                    self.mutator.mutate_code(base_code, "M1_adv_clip_rank", random.Random(202)),
                    "M5_tail_diversity",
                    random.Random(203),
                ),
                "seed_high_tail_explore",
            ),
        ]

    def _eval_to_genome(
        self,
        genome_id: str,
        parent_ids: Tuple[str, ...],
        generation: int,
        overrides: Dict[str, Any],
        code: str,
        op_name: str,
    ) -> Genome:
        # W1 defense-in-depth: validate config keys & strategy AST/smoke at Runner entry
        val_errs: List[str] = []
        for k in overrides.keys():
            ok_k, msg_k = self.mutator.coding.is_config_key_allowed(k)
            if not ok_k:
                val_errs.append(msg_k)
        ok_code, code_errs = self.mutator.validate_strategy_code(code)
        if not ok_code:
            val_errs.extend(code_errs)
        if val_errs:
            return Genome(
                genome_id=genome_id,
                parent_ids=parent_ids,
                generation=generation,
                config_overrides=copy.deepcopy(overrides),
                strategy_code=code,
                utility=0.0,
                tail_cov=0.0,
                hate_rate=1.0,
                ad_ratio=0.0,
                guardrails_passed=False,
                mutation_op=op_name,
                metrics={"status": "CODE_PATCH_REJECTED", "validation_errors": val_errs},
            )
        res = self.eval_fn(genome_id, overrides, code)
        return Genome(
            genome_id=genome_id,
            parent_ids=parent_ids,
            generation=generation,
            config_overrides=copy.deepcopy(overrides),
            strategy_code=code,
            utility=float(res["utility"]),
            tail_cov=float(res["tail_cov"]),
            hate_rate=float(res.get("hate_rate", 0.0)),
            ad_ratio=float(res.get("ad_ratio", 0.15)),
            guardrails_passed=bool(res["guardrails_passed"]),
            mutation_op=op_name,
            metrics=dict(res),
        )

    def run_map_elites(
        self, base_code: str, budget: int = 8, seed: int = 42
    ) -> Tuple[MAPElitesArchive, List[Dict[str, Any]]]:
        rng = random.Random(int(seed))
        archive = MAPElitesArchive(
            tail_cov_bins=self.tail_cov_bins,
            utility_bins=self.utility_bins,
            eta=self.eta,
        )
        hv_curve: List[Dict[str, Any]] = []
        seeds = self._build_seed_proposals(base_code)
        n_budget = max(1, int(budget))

        for idx in range(1, n_budget + 1):
            gid = f"me_g{idx:03d}"
            if idx <= len(seeds):
                ov, code, op = seeds[idx - 1]
                p_ids: Tuple[str, ...] = ()
                gen = 0
            else:
                parents = archive.sample_parents(rng, num_parents=2, allow_infeasible_repair=True)
                ov, code, op, p_ids = self.mutator.propose_offspring(parents, archive, rng)
                gen = max((p.generation for p in parents), default=0) + 1
            genome = self._eval_to_genome(gid, p_ids, gen, ov, code, op)
            inserted, status = archive.insert(genome)
            hv_curve.append(
                {
                    "eval_idx": idx,
                    "genome_id": gid,
                    "op": op,
                    "inserted": inserted,
                    "status": status,
                    "utility": round(genome.utility, 6),
                    "tail_cov": round(genome.tail_cov, 6),
                    "guardrails_passed": genome.guardrails_passed,
                    "occupied_cells": len(archive.grid),
                    "hypervolume": archive.compute_hypervolume(self.ref_point),
                }
            )
        return archive, hv_curve

    def run_single_chain_baseline(
        self, base_code: str, budget: int = 8, seed: int = 42
    ) -> Tuple[MAPElitesArchive, List[Dict[str, Any]]]:
        """Single-chain Keep/Revert baseline optimizing scalar utility only (no 2D archive/crossover)."""
        rng = random.Random(int(seed) + 999)
        archive = MAPElitesArchive(
            tail_cov_bins=self.tail_cov_bins,
            utility_bins=self.utility_bins,
            eta=0.0,
        )
        hv_curve: List[Dict[str, Any]] = []
        n_budget = max(1, int(budget))
        best_genome: Optional[Genome] = None
        ops = ("M1_adv_clip_rank", "M2_kl_anneal", "M3_slot_hate_weight", "M4_dual_momentum")

        for idx in range(1, n_budget + 1):
            gid = f"sc_g{idx:03d}"
            if best_genome is None:
                ov: Dict[str, Any] = {"posttrain.grpo_kl_beta": 0.04, "posttrain.tail_lambda": 0.0, "genrec.tail_boost": 0.0}
                code = base_code
                op = "single_chain_init"
                p_ids: Tuple[str, ...] = ()
            else:
                op = ops[(idx - 2) % len(ops)]
                code = self.mutator.mutate_code(best_genome.strategy_code, op, rng)
                ov = dict(best_genome.config_overrides)
                ov["posttrain.grpo_kl_beta"] = rng.choice([0.02, 0.04, 0.06, 0.09])
                ov["posttrain.lr"] = rng.choice([1.5e-4, 2.5e-4, 3.5e-4])
                ov["posttrain.tail_lambda"] = 0.0
                ov["genrec.tail_boost"] = 0.0
                p_ids = (best_genome.genome_id,)
            genome = self._eval_to_genome(gid, p_ids, idx - 1, ov, code, op)
            kept = False
            if genome.guardrails_passed and (best_genome is None or genome.utility > best_genome.utility + 1e-9):
                best_genome = genome
                kept = True
            archive.insert(genome)
            hv_curve.append(
                {
                    "eval_idx": idx,
                    "genome_id": gid,
                    "op": op,
                    "kept": kept,
                    "utility": round(genome.utility, 6),
                    "tail_cov": round(genome.tail_cov, 6),
                    "guardrails_passed": genome.guardrails_passed,
                    "occupied_cells": len(archive.grid),
                    "hypervolume": archive.compute_hypervolume(self.ref_point),
                }
            )
        return archive, hv_curve
