"""Episodic Memory, Failure Memory, Hierarchical Context Compression, and Skill Library."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from agent_harness.schemas import HypothesisCard, ReflectionRecord, SkillCard
from models.utils import load_json, save_json


class EpisodicMemory:
    """Append-only episodic reflection store with failure-streak detection and Top-K compression."""

    def __init__(self, store_dir: Path) -> None:
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.memory_path = self.store_dir / "episodic_memory.jsonl"
        self.records: List[ReflectionRecord] = self._load()

    def _load(self) -> List[ReflectionRecord]:
        if not self.memory_path.exists():
            return []
        recs: List[ReflectionRecord] = []
        with open(self.memory_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    recs.append(ReflectionRecord.from_dict(json.loads(line)))
        return recs

    def add(self, record: ReflectionRecord) -> None:
        self.records.append(record)
        with open(self.memory_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")

    def recent_failures(self, k: int = 5) -> List[ReflectionRecord]:
        fails = [r for r in self.records if r.decision == "DISCARD"]
        return fails[-k:]

    def top_keeps(self, k: int = 5) -> List[ReflectionRecord]:
        keeps = [r for r in self.records if r.decision == "KEEP"]
        keeps.sort(key=lambda r: r.utility_delta, reverse=True)
        return keeps[:k]

    def detect_homogeneous_failure_loop(self, threshold: int = 3) -> Optional[str]:
        """Return stuck category if the last `threshold` runs all DISCARDed in the same category."""
        if len(self.records) < threshold:
            return None
        tail = self.records[-threshold:]
        if all(r.decision == "DISCARD" for r in tail):
            cats = {r.category for r in tail}
            if len(cats) == 1:
                return tail[-1].category
        return None

    def build_compressed_context(
        self,
        best_state: Dict[str, Any],
        skills: List[SkillCard],
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """Hierarchical context compression: inject only best state, Top-K keeps, recent failures, and skills."""
        return {
            "total_experiments": len(self.records),
            "keep_rate": round(
                sum(1 for r in self.records if r.decision == "KEEP") / max(1, len(self.records)), 4
            ),
            "best_state": {
                "composite_utility": best_state.get("composite_utility"),
                "hate_rate": best_state.get("hate_rate"),
                "ad_ratio": best_state.get("ad_ratio"),
            },
            "top_kept_summaries": [
                {
                    "run_id": r.run_id,
                    "category": r.category,
                    "utility_delta": r.utility_delta,
                    "lesson": r.lesson,
                }
                for r in self.top_keeps(top_k)
            ],
            "recent_failure_memory": [
                {
                    "run_id": r.run_id,
                    "category": r.category,
                    "failure_mode": r.failure_mode,
                    "lesson": r.lesson,
                }
                for r in self.recent_failures(top_k)
            ],
            "active_skills": [s.to_dict() for s in skills[:top_k]],
        }


class SkillLibrary:
    """Distills recurring successful modification patterns into reusable SkillCards."""

    def __init__(self, store_dir: Path, min_successes: int = 1) -> None:
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.skills_path = self.store_dir / "skill_library.json"
        self.min_successes = max(1, int(min_successes))
        self._candidates: Dict[str, Dict[str, Any]] = {}
        self.skills: Dict[str, SkillCard] = {}
        self._load()

    def _load(self) -> None:
        if not self.skills_path.exists():
            return
        data = load_json(self.skills_path)
        self._candidates = data.get("candidates", {})
        for sid, sdict in data.get("skills", {}).items():
            self.skills[sid] = SkillCard.from_dict(sdict)

    def _save(self) -> None:
        save_json(
            {
                "skills": {k: v.to_dict() for k, v in self.skills.items()},
                "candidates": self._candidates,
            },
            self.skills_path,
        )

    @staticmethod
    def _pattern_signature(category: str, config_overrides: Dict[str, Any]) -> str:
        keys = ",".join(sorted(config_overrides.keys()))
        raw = f"{category}:{keys}".encode("utf-8")
        return "skill_" + hashlib.sha256(raw).hexdigest()[:8]

    def record_success(
        self,
        hypothesis: HypothesisCard,
        utility_gain: float,
        run_id: str,
    ) -> Optional[SkillCard]:
        """Track a successful KEEP pattern and promote to SkillCard once min_successes is met."""
        sig = self._pattern_signature(hypothesis.category, hypothesis.config_overrides)
        if sig in self.skills:
            sc = self.skills[sig]
            new_cnt = sc.success_count + 1
            sc.avg_utility_gain = round(
                (sc.avg_utility_gain * sc.success_count + utility_gain) / new_cnt, 6
            )
            sc.success_count = new_cnt
            sc.config_pattern = dict(hypothesis.config_overrides)
            sc.last_used_run = run_id
            self._save()
            return sc

        cand = self._candidates.get(
            sig,
            {"count": 0, "gains": [], "title": hypothesis.title, "category": hypothesis.category},
        )
        cand["count"] += 1
        cand["gains"].append(float(utility_gain))
        cand["config_pattern"] = dict(hypothesis.config_overrides)
        self._candidates[sig] = cand

        promoted: Optional[SkillCard] = None
        if cand["count"] >= self.min_successes:
            avg_gain = round(sum(cand["gains"]) / len(cand["gains"]), 6)
            promoted = SkillCard(
                skill_id=sig,
                name=f"{hypothesis.category}_{'_'.join(k.split('.')[-1] for k in sorted(hypothesis.config_overrides.keys())[:2])}",
                category=hypothesis.category,
                description=hypothesis.title,
                config_pattern=dict(hypothesis.config_overrides),
                success_count=cand["count"],
                avg_utility_gain=avg_gain,
                last_used_run=run_id,
            )
            self.skills[sig] = promoted
        self._save()
        return promoted

    def retrieve(self, category: Optional[str] = None, top_k: int = 3) -> List[SkillCard]:
        items = list(self.skills.values())
        if category:
            items = [s for s in items if s.category == category]
        items.sort(key=lambda s: (s.success_count, s.avg_utility_gain), reverse=True)
        return items[:top_k]
