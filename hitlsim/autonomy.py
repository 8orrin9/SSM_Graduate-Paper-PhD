"""자율성 관리자(C4). 3.6절.

단계: L1 전수 검토 → L2 저위험 자동 → L3 예외만 검토 → L4 사후 감사
승급: 최근 N건의 평가 대상(사람 검토 + 감사)에서
      정확도 Wilson 95% 하한 ≥ 기준, 개입률 ≤ 기준, 치명 오류 0
강등: 감사 표본 오류율 > 기준 또는 치명 오류 1건 이상
"""
from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field

LEVELS = ["L1", "L2", "L3", "L4"]


def wilson_lower(k: int, n: int, z: float = 1.96) -> float:
    if n == 0:
        return 0.0
    p = k / n
    den = 1 + z * z / n
    centre = p + z * z / (2 * n)
    adj = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - adj) / den


@dataclass
class Outcome:
    correct: bool
    critical: bool
    source: str   # review | audit


@dataclass
class AutonomyManager:
    cfg: dict
    seed: int = 0
    level: str = "L1"
    window: deque = field(default_factory=deque)
    events: list = field(default_factory=list)

    def __post_init__(self):
        a = self.cfg["autonomy"]
        self.N = a["window"]
        self.z = a["z"]
        self.lb = a["accuracy_lower_bound"]
        self.max_int = a["max_intervention_rate"]
        self.agree_thr = a["agreement_threshold"]
        self.audit_rate = a["audit_rate"]
        self.demote_rate = a["demotion_error_rate"]
        self.small = a["amount_tiers"]["small"]
        self.large = a["amount_tiers"]["large"]
        self.rng = random.Random(self.seed)
        self.window = deque(maxlen=self.N)

    # ---------- 건별 라우팅 ----------
    def auto_eligible_by_amount(self, amount: float) -> bool:
        if self.level == "L1" or amount > self.large:
            return False
        if self.level == "L2":
            return amount <= self.small
        return True

    def needs_agreement(self, amount: float) -> bool:
        return self.level in ("L2", "L3") and self.auto_eligible_by_amount(amount)

    def route(self, amount: float, agreement: float | None, explicit_only_basis: bool,
              similar_corrected: bool) -> str:
        """반환: 'review' | 'auto'"""
        if not self.auto_eligible_by_amount(amount):
            return "review"
        if self.level == "L4":
            return "auto"
        if agreement is None or agreement < self.agree_thr:
            return "review"
        if self.level == "L2":
            return "auto" if explicit_only_basis else "review"
        # L3
        return "review" if similar_corrected else "auto"

    def audit(self) -> bool:
        return self.rng.random() < self.audit_rate

    # ---------- 성과 반영과 단계 전환 ----------
    def record(self, outcome: Outcome, step: int) -> None:
        self.window.append(outcome)
        if outcome.source == "audit" and (outcome.critical or not outcome.correct):
            self._maybe_demote(step)
        self._maybe_promote(step)

    def stats(self) -> dict:
        n = len(self.window)
        k = sum(o.correct for o in self.window)
        reviews = [o for o in self.window if o.source == "review"]
        inter = (sum(not o.correct for o in reviews) / len(reviews)) if reviews else 0.0
        crit = sum(o.critical for o in self.window)
        return dict(n=n, accuracy=(k / n if n else 0.0), wilson_lower=wilson_lower(k, n, self.z),
                    intervention_rate=inter, critical=crit)

    def _maybe_promote(self, step: int) -> None:
        if self.level == "L4" or len(self.window) < self.N:
            return
        s = self.stats()
        if s["wilson_lower"] >= self.lb[self.level] and s["intervention_rate"] <= self.max_int and s["critical"] == 0:
            old = self.level
            self.level = LEVELS[LEVELS.index(old) + 1]
            self.events.append(dict(step=step, kind="승급", from_level=old, to_level=self.level, **s))
            self.window.clear()

    def _maybe_demote(self, step: int) -> None:
        audits = [o for o in self.window if o.source == "audit"]
        err = sum(not o.correct for o in audits) / len(audits) if audits else 0.0
        if self.level != "L1" and (any(o.critical for o in audits) or err > self.demote_rate):
            old = self.level
            self.level = LEVELS[LEVELS.index(old) - 1]
            self.events.append(dict(step=step, kind="강등", from_level=old, to_level=self.level,
                                    audit_error_rate=err, **self.stats()))
            self.window.clear()
