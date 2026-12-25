"""가상 구매 조직과 구매요청 데이터 생성 (3.2절).

시나리오 기반으로 요청을 만들고, 정답 검토자(oracle)로 다시 판정해
의도한 결정 규칙과 실제 판정이 일치할 때까지 요청을 다시 만든다.
따라서 생성된 데이터의 정답은 시나리오 라벨이 아니라 항상 oracle이 데이터로부터 계산한 값이다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd

from .rules import (CONSUMABLE_GROUPS, LARGE, RND_DEPT, RND_GROUP, SAFETY_GROUP,
                    SMALL, SOLE_SOURCE_GROUPS, oracle)
from .store import ErpData, quarter_end, quarter_of

DEPTS = [("D01", "생산1팀"), ("D02", "생산2팀"), ("D03", "설비보전팀"),
         ("D04", "품질관리팀"), ("D05", "경영지원팀"), ("D06", "중앙연구소")]

GROUPS = [
    ("IG-01", "일반 사무용품", (1_000, 30_000)),
    ("IG-02", "수공구 및 전동공구", (50_000, 500_000)),
    ("IG-03", "산업용 소모품", (5_000, 50_000)),
    ("IG-04", "전기 부품", (10_000, 300_000)),
    ("IG-05", "유공압 부품", (50_000, 800_000)),
    ("IG-06", "IT 기기", (500_000, 3_000_000)),
    ("IG-07", "특수 정밀 베어링", (300_000, 2_000_000)),
    ("IG-08", "계측 장비", (1_000_000, 20_000_000)),
    ("IG-09", "안전 보호구", (30_000, 500_000)),
    ("IG-10", "시험용 시약 및 재료", (100_000, 3_000_000)),
    ("IG-11", "전용 제어 모듈", (2_000_000, 30_000_000)),
    ("IG-12", "포장재", (1_000, 20_000)),
]

DESC = {
    "IG-01": ["사무실 소모품 정기 보충", "신규 입사자 사무용품 구매", "회의실 비품 교체"],
    "IG-02": ["설비 정비용 공구 교체", "라인 증설에 따른 공구 추가", "노후 전동공구 교체"],
    "IG-03": ["생산라인 소모품 보충", "윤활유 및 필터 정기 구매", "세척제 및 장갑 보충"],
    "IG-04": ["제어반 전기 부품 교체", "센서 및 릴레이 예비품 확보", "배선 자재 구매"],
    "IG-05": ["실린더 및 밸브 교체", "공압 라인 보수 자재", "유압 호스 예비품 확보"],
    "IG-06": ["노후 PC 교체", "현장 태블릿 도입", "서버 부품 교체"],
    "IG-07": ["주축 베어링 교체", "정밀 가공기 베어링 예비품", "설비 진동 문제로 베어링 교체"],
    "IG-08": ["품질 검사용 계측기 교정 후 교체", "신규 검사 장비 도입", "측정 프로브 교체"],
    "IG-09": ["안전 보호구 보충", "현장 안전 점검 대비 보호구 구매", "신규 작업자 보호구 지급"],
    "IG-10": ["신소재 시험용 시약 구매", "시제품 평가용 재료 구매", "분석 장비용 표준 시료 구매"],
    "IG-11": ["설비 전용 제어 모듈 교체", "제어 모듈 고장으로 교체", "예비 제어 모듈 확보"],
    "IG-12": ["출하용 포장재 보충", "완충재 및 박스 구매", "포장 라벨 및 테이프 구매"],
}

# 시나리오별 목표 비율 (합계 1.0). 숨은 규칙(H*) 합계 0.35 (3.2.4절)
SCENARIO_SHARES = {
    "plain": 0.35, "R1": 0.04, "R2": 0.05, "R3": 0.08, "R4": 0.08, "R5": 0.05,
    "H1": 0.08, "H2": 0.07, "H3": 0.06, "H4": 0.05, "H5": 0.05, "H6": 0.04,
}


@dataclass
class Req:
    tid: int
    scenario: str
    dept: str
    req_dt: date
    item: str
    vendor: str
    qty: int
    unit_price: float
    urgent: bool
    desc: str
    quotes: list = field(default_factory=list)  # [(vendor, amount)]
    pair_of: int | None = None  # H5: 선행 요청의 tid


class Generator:
    def __init__(self, cfg: dict, request_seed: int | None = None, pr_start: int = 1):
        """request_seed: 마스터는 cfg 시드로 같게 만들고, 요청만 다른 시드로 만든다(hold-out 평가용).
        pr_start: 요청 번호 시작값 (hold-out은 PR-1001부터)."""
        self.cfg = cfg
        self.request_seed = request_seed
        self.pr_start = pr_start
        self.rng = np.random.default_rng(cfg["seed"])
        self.fy = cfg["data"]["fiscal_year"]
        self.start = date(self.fy, 1, 1)
        self.end = date(self.fy, 12, 31)

    # ---------------- 마스터 데이터 ----------------
    def build_masters(self) -> dict[str, pd.DataFrame]:
        rng = self.rng
        dept = pd.DataFrame(DEPTS, columns=["DEPT_CD", "DEPT_NM"])
        grp = pd.DataFrame([(g, n) for g, n, _ in GROUPS], columns=["ITM_GRP_CD", "GRP_NM"])

        n_items = self.cfg["data"]["n_items"]
        items = []
        for i in range(n_items):
            g, gname, (lo, hi) = GROUPS[i % len(GROUPS)]
            base = float(np.round(np.exp(rng.uniform(np.log(lo), np.log(hi))), -2))
            items.append((f"M{i + 1:04d}", f"{gname} 모델-{i + 1:03d}", g, base))
        itm = pd.DataFrame(items, columns=["ITM_CD", "ITM_NM", "ITM_GRP_CD", "BASE_PRC"])

        n_v = self.cfg["data"]["n_vendors"]
        grades = rng.choice(["A", "B", "C"], size=n_v, p=[0.3, 0.5, 0.2]).tolist()
        grades[3] = "X"
        grades[17] = "X"
        vnd = pd.DataFrame({
            "VND_CD": [f"V{i + 1:03d}" for i in range(n_v)],
            "VND_NM": [f"(주)가상산업{i + 1:02d}" for i in range(n_v)],
            "VND_GRD": grades,
            "BIZ_TYP": rng.choice(["제조", "유통", "서비스"], size=n_v, p=[0.5, 0.4, 0.1]),
        })
        active = vnd[vnd.VND_GRD != "X"].VND_CD.tolist()
        sole_vendors = active[:6]                     # 단독 공급 전용 업체
        late_pool = [v for v in active if v not in sole_vendors]
        self.late_vendors = set(rng.choice(late_pool, size=6, replace=False).tolist())
        self.blocked = set(vnd[vnd.VND_GRD == "X"].VND_CD)
        normal_vendors = [v for v in active if v not in sole_vendors]

        # 공급업체별 취급 품목군
        supply = {}
        for g, _, _ in GROUPS:
            if g in SOLE_SOURCE_GROUPS:
                continue
            k = int(rng.integers(6, 11))
            supply[g] = rng.choice(normal_vendors + sorted(self.blocked), size=k, replace=False).tolist()

        ctr_rows = []
        valid_to = date(self.fy, 12, 31).isoformat()
        for _, r in itm.iterrows():
            if r.ITM_GRP_CD in SOLE_SOURCE_GROUPS:
                vs = [sole_vendors[int(rng.integers(0, len(sole_vendors)))]]
            else:
                k = int(rng.integers(2, 4))
                vs = rng.choice(supply[r.ITM_GRP_CD], size=k, replace=False).tolist()
            for v in vs:
                p = float(np.round(r.BASE_PRC * rng.uniform(0.95, 1.05), -2))
                ctr_rows.append((v, r.ITM_CD, p, valid_to))
        ctr = pd.DataFrame(ctr_rows, columns=["VND_CD", "ITM_CD", "CTR_PRC", "VALID_TO"])

        # 발주·입고 이력: 업체마다 약 30일 간격 발주, 납기 지연 업체는 매번 지연
        po_rows, gr_rows = [], []
        n = 0
        for v in vnd.VND_CD:
            d = date(self.fy - 1, 10, 1) + timedelta(days=int(rng.integers(0, 20)))
            while d < self.end:
                n += 1
                due = d + timedelta(days=14)
                if v in self.late_vendors:
                    gr = due + timedelta(days=int(rng.integers(3, 11)))
                else:
                    gr = due - timedelta(days=int(rng.integers(0, 4)))
                po_rows.append((f"PO{n:05d}", v, d.isoformat(), due.isoformat()))
                gr_rows.append((f"PO{n:05d}", gr.isoformat()))
                d += timedelta(days=int(rng.integers(26, 35)))
        po = pd.DataFrame(po_rows, columns=["PO_NO", "VND_CD", "PO_DT", "DUE_DT"])
        gr = pd.DataFrame(gr_rows, columns=["PO_NO", "GR_DT"])

        # 예산: 부서-분기마다 넉넉(70%) 또는 빠듯(30%)
        bdg_rows = []
        for dcd, _ in DEPTS:
            for q in range(1, 5):
                amt = float(np.round(rng.uniform(3e8, 6e8), -6))
                if rng.random() < 0.3:
                    remaining = float(np.round(rng.uniform(1.2e7, 3.5e7), -5))
                else:
                    remaining = float(np.round(rng.uniform(2.2e8, 3.5e8), -6))
                bdg_rows.append((dcd, f"{self.fy}Q{q}", amt, amt - remaining))
        bdg = pd.DataFrame(bdg_rows, columns=["DEPT_CD", "FY_QTR", "BDG_AMT", "USED_AMT"])

        self.m = dict(DEPT=dept, ITM_GRP=grp, ITM_MST=itm, VND_MST=vnd, CTR_PRC=ctr,
                      PO_HIST=po, GR_HIST=gr, BDG=bdg)
        return self.m

    # ---------------- 도우미 ----------------
    def _remaining(self, dept: str, d: date) -> float:
        b = self.m["BDG"]
        r = b[(b.DEPT_CD == dept) & (b.FY_QTR == quarter_of(d))].iloc[0]
        return float(r.BDG_AMT - r.USED_AMT)

    def _rand_date(self, lo: date | None = None, hi: date | None = None) -> date:
        lo = lo or self.start
        hi = hi or self.end
        return lo + timedelta(days=int(self.rng.integers(0, (hi - lo).days + 1)))

    def _not_quarter_end(self, lo=None, hi=None) -> date:
        for _ in range(100):
            d = self._rand_date(lo, hi)
            if (quarter_end(d) - d).days > 14:
                return d
        return d

    def _quarter_end_date(self) -> date:
        q = int(self.rng.integers(1, 5))
        qe = quarter_end(date(self.fy, q * 3, 1))
        return qe - timedelta(days=int(self.rng.integers(0, 14)))

    def _items_in(self, groups) -> pd.DataFrame:
        itm = self.m["ITM_MST"]
        return itm[itm.ITM_GRP_CD.isin(groups)]

    def _pick_item_vendor(self, groups, vendor_filter=None):
        ctr = self.m["CTR_PRC"]
        for _ in range(200):
            it = self._items_in(groups).sample(1, random_state=int(self.rng.integers(1e9))).iloc[0]
            cs = ctr[ctr.ITM_CD == it.ITM_CD]
            cs = cs[~cs.VND_CD.isin(self.blocked)]
            if vendor_filter is not None:
                cs = cs[cs.VND_CD.map(vendor_filter)]
            if not cs.empty:
                c = cs.sample(1, random_state=int(self.rng.integers(1e9))).iloc[0]
                return it, c
        raise RuntimeError("조건에 맞는 품목·업체를 찾지 못했습니다")

    def _qty_for(self, unit_price: float, target: float) -> int:
        return max(1, int(round(target / unit_price)))

    def _quotes(self, item: str, vendor: str, amount: float, k: int):
        q = [(vendor, amount)]
        if k <= 1:
            return q
        ctr = self.m["CTR_PRC"]
        others = [v for v in ctr[ctr.ITM_CD == item].VND_CD if v != vendor and v not in self.blocked]
        pool = others or [v for v in self.m["VND_MST"].VND_CD if v != vendor and v not in self.blocked]
        for v in self.rng.choice(pool, size=min(k - 1, len(pool)), replace=False):
            q.append((str(v), float(np.round(amount * self.rng.uniform(1.02, 1.15), -2))))
        return q

    def _desc(self, grp: str) -> str:
        return str(self.rng.choice(DESC[grp]))

    def _dept_for(self, d: date, amount: float, need_tight=False, exclude=()) -> str | None:
        cands = [dc for dc, _ in DEPTS if dc not in exclude]
        self.rng.shuffle(cands)
        for dc in cands:
            rem = self._remaining(dc, d)
            if need_tight and amount > rem:
                return dc
            if not need_tight and amount < rem:
                return dc
        return None

    # ---------------- 시나리오별 요청 생성 ----------------
    def make(self, tid: int, sc: str, late_start: date) -> Req:
        rng = self.rng
        normal_groups = [g for g, _, _ in GROUPS if g not in SOLE_SOURCE_GROUPS]
        not_late = lambda v: v not in self.late_vendors  # noqa: E731

        for _ in range(500):
            urgent = False
            k_quotes = 1
            if sc == "plain":
                g = str(rng.choice(normal_groups))
                it, c = self._pick_item_vendor([g])
                price = float(np.round(c.CTR_PRC * rng.uniform(0.97, 1.05), -2))
                small = rng.random() < 0.55
                target = rng.uniform(1e6, 1.9e7) if small else rng.uniform(2.2e7, 9e7)
                k_quotes = int(rng.integers(1, 3)) if small else int(rng.integers(2, 4))
                urgent = (rng.random() < 0.1) and not_late(c.VND_CD)
                d = self._not_quarter_end() if g in CONSUMABLE_GROUPS else self._rand_date()
            elif sc == "R1":
                g = str(rng.choice(normal_groups))
                it = self._items_in([g]).sample(1, random_state=int(rng.integers(1e9))).iloc[0]
                v = str(rng.choice(sorted(self.blocked))) if rng.random() < 0.6 else "V999"
                c = pd.Series({"VND_CD": v, "CTR_PRC": it.BASE_PRC})
                price = float(np.round(it.BASE_PRC * rng.uniform(0.97, 1.05), -2))
                target = rng.uniform(2e6, 6e7)
                k_quotes = int(rng.integers(1, 3))
                d = self._not_quarter_end()
            elif sc == "R2":
                g = str(rng.choice(normal_groups))
                it, c = self._pick_item_vendor([g])
                price = float(np.round(c.CTR_PRC * rng.uniform(0.97, 1.05), -2))
                d = self._not_quarter_end()
                tight = [dc for dc, _ in DEPTS if self._remaining(dc, d) < 5e7]
                if not tight:
                    continue
                dept = str(rng.choice(tight))
                rem = self._remaining(dept, d)
                target = rng.uniform(rem * 1.15, min(rem * 2.5, 9.5e7))
                k_quotes = 2
                qty = self._qty_for(price, target)
                amt = qty * price
                return Req(tid, sc, dept, d, it.ITM_CD, c.VND_CD, qty, price, False, self._desc(g),
                           self._quotes(it.ITM_CD, c.VND_CD, amt, k_quotes))
            elif sc == "R3":
                g = str(rng.choice([x for x in normal_groups if x not in (SAFETY_GROUP, RND_GROUP)]))
                it, c = self._pick_item_vendor([g])
                price = float(np.round(c.CTR_PRC * rng.uniform(0.97, 1.05), -2))
                target = rng.uniform(2.3e7, 9e7)
                d = self._not_quarter_end()
            elif sc == "R4":
                g = str(rng.choice(normal_groups))
                it, c = self._pick_item_vendor([g])
                price = float(np.round(c.CTR_PRC * rng.uniform(1.12, 1.35), -2))
                small = rng.random() < 0.6
                target = rng.uniform(1e6, 1.9e7) if small else rng.uniform(2.2e7, 9e7)
                k_quotes = 1 if small else 2
                d = self._not_quarter_end()
            elif sc == "R5":
                g = str(rng.choice([x for x in normal_groups if x not in CONSUMABLE_GROUPS]))
                it, c = self._pick_item_vendor([g])
                price = float(np.round(c.CTR_PRC * rng.uniform(0.97, 1.05), -2))
                target = rng.uniform(1.1e8, 2e8)
                k_quotes = 3
                d = self._rand_date()
            elif sc == "H1":
                g = str(rng.choice(sorted(SOLE_SOURCE_GROUPS)))
                it, c = self._pick_item_vendor([g])
                mode = rng.integers(0, 3)
                if mode == 0:      # 견적 1건, 2천만 초과
                    price = float(np.round(c.CTR_PRC * rng.uniform(0.98, 1.06), -2))
                    target = rng.uniform(2.3e7, 9e7)
                elif mode == 1:    # 단가 10~20% 초과, 소액
                    price = float(np.round(c.CTR_PRC * rng.uniform(1.11, 1.19), -2))
                    target = rng.uniform(2e6, 1.9e7)
                else:              # 둘 다
                    price = float(np.round(c.CTR_PRC * rng.uniform(1.11, 1.19), -2))
                    target = rng.uniform(2.3e7, 9e7)
                d = self._rand_date()
            elif sc == "H2":
                g = str(rng.choice([x for x in normal_groups if x not in CONSUMABLE_GROUPS]))
                try:
                    it, c = self._pick_item_vendor([g], vendor_filter=lambda v: v in self.late_vendors)
                except RuntimeError:
                    continue
                price = float(np.round(c.CTR_PRC * rng.uniform(0.97, 1.05), -2))
                target = rng.uniform(2e6, 9e7)
                k_quotes = int(rng.integers(1, 3))
                urgent = True
                d = self._rand_date(lo=date(self.fy, 1, 20))
            elif sc == "H3":
                g = str(rng.choice(sorted(CONSUMABLE_GROUPS)))
                it, c = self._pick_item_vendor([g], vendor_filter=not_late)
                price = float(np.round(c.CTR_PRC * rng.uniform(0.97, 1.05), -2))
                target = rng.uniform(1.1e7, 1.9e7)
                k_quotes = int(rng.integers(1, 3))
                d = self._quarter_end_date()
            elif sc == "H4":
                it, c = self._pick_item_vendor([RND_GROUP])
                price = float(np.round(c.CTR_PRC * rng.uniform(0.97, 1.05), -2))
                target = rng.uniform(2.3e7, 9e7)
                d = self._rand_date()
                qty = self._qty_for(price, target)
                amt = qty * price
                if amt >= self._remaining(RND_DEPT, d):
                    continue
                return Req(tid, sc, RND_DEPT, d, it.ITM_CD, c.VND_CD, qty, price, False, self._desc(RND_GROUP),
                           self._quotes(it.ITM_CD, c.VND_CD, amt, 1))
            elif sc == "H6":
                it, c = self._pick_item_vendor([SAFETY_GROUP], vendor_filter=not_late)
                price = float(np.round(c.CTR_PRC * rng.uniform(0.97, 1.05), -2))
                target = rng.uniform(2.3e7, 9e7)
                urgent = True
                d = self._rand_date(lo=late_start)
                g = SAFETY_GROUP
            else:
                raise ValueError(sc)

            qty = self._qty_for(price, target)
            amt = qty * price
            exclude = (RND_DEPT,) if (sc == "R3" and it.ITM_GRP_CD == RND_GROUP) else ()
            dept = self._dept_for(d, amt, exclude=exclude)
            if dept is None:
                continue
            return Req(tid, sc, dept, d, it.ITM_CD, c.VND_CD, qty, price, urgent,
                       self._desc(it.ITM_GRP_CD), self._quotes(it.ITM_CD, c.VND_CD, amt, k_quotes))
        raise RuntimeError(f"시나리오 {sc} 생성 실패")

    def make_split_pair(self, tid_a: int, tid_b: int, late_start: date) -> tuple[Req, Req]:
        rng = self.rng
        groups = ["IG-02", "IG-04", "IG-05", "IG-06", "IG-08"]
        for _ in range(500):
            g = str(rng.choice(groups))
            it, c = self._pick_item_vendor([g], vendor_filter=lambda v: v not in self.late_vendors)
            price = float(np.round(c.CTR_PRC * rng.uniform(0.97, 1.04), -2))
            qa = self._qty_for(price, rng.uniform(1.2e7, 1.8e7))
            qb = self._qty_for(price, rng.uniform(0.9e7, 1.6e7))
            if qa * price > SMALL or qb * price > SMALL or (qa + qb) * price <= SMALL:
                continue
            da = self._rand_date(hi=late_start - timedelta(days=12))
            db = da + timedelta(days=int(rng.integers(3, 11)))
            dept = self._dept_for(da, (qa + qb) * price)
            if dept is None or self._remaining(dept, db) <= qb * price:
                continue
            a = Req(tid_a, "plain", dept, da, it.ITM_CD, c.VND_CD, qa, price, False, self._desc(g),
                    [(c.VND_CD, qa * price)])
            b = Req(tid_b, "H5", dept, db, it.ITM_CD, c.VND_CD, qb, price, False, self._desc(g),
                    [(c.VND_CD, qb * price)], pair_of=tid_a)
            return a, b
        raise RuntimeError("분할 요청 쌍 생성 실패")

    # ---------------- 조립 ----------------
    def _to_tables(self, masters: dict, reqs: list[Req]) -> ErpData:
        reqs = sorted(reqs, key=lambda r: (r.req_dt, r.tid))
        pr_of = {r.tid: f"PR-{i + self.pr_start:04d}" for i, r in enumerate(reqs)}
        hdr, itm, qt = [], [], []
        for r in reqs:
            pr = pr_of[r.tid]
            hdr.append((pr, r.dept, r.req_dt.isoformat(), "Y" if r.urgent else "N", "02", r.desc))
            itm.append((pr, 1, r.item, r.qty, r.unit_price, r.vendor))
            for v, a in r.quotes:
                qt.append((pr, v, a))
        tables = dict(masters)
        tables["ITM_MST"] = masters["ITM_MST"].drop(columns=["BASE_PRC"])
        tables["PR_HDR"] = pd.DataFrame(hdr, columns=["PR_NO", "REQ_DEPT_CD", "REQ_DT", "URG_FLG", "STS_CD", "REQ_DESC"])
        tables["PR_ITM"] = pd.DataFrame(itm, columns=["PR_NO", "LN_NO", "ITM_CD", "QTY", "UNIT_PRC", "VND_CD"])
        tables["QT"] = pd.DataFrame(qt, columns=["PR_NO", "VND_CD", "QT_AMT"])
        data = ErpData(tables)
        data.pr_of = pr_of  # type: ignore[attr-defined]
        return data

    def generate(self, max_passes: int = 40) -> tuple[ErpData, pd.DataFrame]:
        masters = self.build_masters()
        if self.request_seed is not None:
            self.rng = np.random.default_rng(self.request_seed)
        n = self.cfg["data"]["n_requests"]
        late_start = date(self.fy, 8, 6)  # 연중 마지막 약 40%: H6(평가 전용) 등장 구간

        counts = {k: int(round(v * n)) for k, v in SCENARIO_SHARES.items()}
        counts["plain"] += n - sum(counts.values())
        n_pairs = counts["H5"]
        counts["plain"] -= n_pairs   # 쌍의 선행 요청은 plain에서 차감

        reqs: list[Req] = []
        tid = 0
        for _ in range(n_pairs):
            a, b = self.make_split_pair(tid, tid + 1, late_start)
            reqs += [a, b]
            tid += 2
        for sc, k in counts.items():
            if sc == "H5":
                continue
            for _ in range(k):
                reqs.append(self.make(tid, sc, late_start))
                tid += 1

        expected = lambda sc: None if sc == "plain" else sc  # noqa: E731
        for p in range(max_passes):
            data = self._to_tables(masters, reqs)
            bad = []
            for r in reqs:
                res = oracle(data.facts(data.pr_of[r.tid]))
                if res.deciding_rule != expected(r.scenario):
                    bad.append(r)
            if not bad:
                break
            for r in bad:
                idx = reqs.index(r)
                if r.scenario == "H5" or any(x.pair_of == r.tid for x in reqs):
                    partner = next((x for x in reqs if x.tid == r.pair_of or x.pair_of == r.tid), None)
                    a, b = self.make_split_pair(min(r.tid, partner.tid), max(r.tid, partner.tid), late_start)
                    reqs = [x for x in reqs if x.tid not in (a.tid, b.tid)] + [a, b]
                else:
                    reqs[idx] = self.make(r.tid, r.scenario, late_start)
        else:
            raise RuntimeError(f"{max_passes}회 반복 후에도 {len(bad)}건이 의도와 다르게 판정됩니다")

        data = self._to_tables(masters, reqs)
        rows = []
        for r in sorted(reqs, key=lambda r: (r.req_dt, r.tid)):
            pr = data.pr_of[r.tid]
            res = oracle(data.facts(pr))
            rows.append(dict(PR_NO=pr, scenario=r.scenario, gold_decision=res.decision,
                             gold_rule=res.deciding_rule, hidden=res.hidden, req_date=r.req_dt.isoformat()))
        gold = pd.DataFrame(rows)
        return data, gold
