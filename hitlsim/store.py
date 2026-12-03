"""원천 데이터(가상 ERP 테이블) 접근과 판단에 필요한 사실(facts) 계산.

facts는 정답 검토자(rules.oracle)와 평가 코드가 쓰는 값이다.
AI에게는 facts를 그대로 주지 않는다. AI가 보는 것은 semantic_layer가 만든 맥락뿐이다.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

TABLES = [
    "DEPT", "ITM_GRP", "ITM_MST", "VND_MST", "CTR_PRC",
    "BDG", "PO_HIST", "GR_HIST", "PR_HDR", "PR_ITM", "QT",
]

SMALL = 20_000_000
LARGE = 100_000_000


def quarter_of(d: date) -> str:
    return f"{d.year}Q{(d.month - 1) // 3 + 1}"


def quarter_end(d: date) -> date:
    q = (d.month - 1) // 3 + 1
    end_month = q * 3
    if end_month == 12:
        return date(d.year, 12, 31)
    return date(d.year, end_month + 1, 1) - timedelta(days=1)


def to_date(s) -> date:
    if isinstance(s, date):
        return s
    return date.fromisoformat(str(s)[:10])


@dataclass
class ErpData:
    tables: dict[str, pd.DataFrame]

    @classmethod
    def from_sqlite(cls, path: str | Path) -> "ErpData":
        con = sqlite3.connect(str(path))
        try:
            tables = {t: pd.read_sql_query(f"SELECT * FROM {t}", con) for t in TABLES}
        finally:
            con.close()
        return cls(tables)

    def to_sqlite(self, path: str | Path) -> None:
        path = Path(path)
        if path.exists():
            path.unlink()
        con = sqlite3.connect(str(path))
        try:
            for name, df in self.tables.items():
                df.to_sql(name, con, index=False)
        finally:
            con.close()

    # ---------- 기본 조회 ----------
    def t(self, name: str) -> pd.DataFrame:
        return self.tables[name]

    def request_ids(self) -> list[str]:
        hdr = self.t("PR_HDR").sort_values(["REQ_DT", "PR_NO"])
        return hdr["PR_NO"].tolist()

    def hdr(self, pr: str) -> dict:
        return self.t("PR_HDR").set_index("PR_NO").loc[pr].to_dict() | {"PR_NO": pr}

    def line(self, pr: str) -> dict:
        df = self.t("PR_ITM")
        return df[df.PR_NO == pr].iloc[0].to_dict()

    def item(self, itm: str) -> dict:
        return self.t("ITM_MST").set_index("ITM_CD").loc[itm].to_dict() | {"ITM_CD": itm}

    def group(self, grp: str) -> dict:
        return self.t("ITM_GRP").set_index("ITM_GRP_CD").loc[grp].to_dict() | {"ITM_GRP_CD": grp}

    def vendor(self, vnd: str) -> dict | None:
        df = self.t("VND_MST")
        r = df[df.VND_CD == vnd]
        return None if r.empty else r.iloc[0].to_dict()

    def dept(self, d: str) -> dict:
        return self.t("DEPT").set_index("DEPT_CD").loc[d].to_dict() | {"DEPT_CD": d}

    def contract(self, vnd: str, itm: str, on: date) -> dict | None:
        df = self.t("CTR_PRC")
        r = df[(df.VND_CD == vnd) & (df.ITM_CD == itm)]
        r = r[r.VALID_TO.map(to_date) >= on]
        return None if r.empty else r.iloc[0].to_dict()

    def contracts_for_item(self, itm: str) -> pd.DataFrame:
        df = self.t("CTR_PRC")
        return df[df.ITM_CD == itm]

    def quotes(self, pr: str) -> pd.DataFrame:
        df = self.t("QT")
        return df[df.PR_NO == pr]

    def budget(self, dept: str, fy_qtr: str) -> dict:
        df = self.t("BDG")
        return df[(df.DEPT_CD == dept) & (df.FY_QTR == fy_qtr)].iloc[0].to_dict()

    def deliveries(self, vnd: str, start: date, end: date) -> pd.DataFrame:
        po = self.t("PO_HIST")
        gr = self.t("GR_HIST")
        m = po[po.VND_CD == vnd].merge(gr, on="PO_NO", how="left")
        dd = m.GR_DT.map(to_date)
        return m[(dd >= start) & (dd < end)]

    def recent_requests(self, dept: str, grp: str, before: date, days: int = 14) -> pd.DataFrame:
        """같은 부서·같은 품목군의 최근 요청 (요청일 기준 days일 이내, 해당 요청 이전)."""
        hdr = self.t("PR_HDR")
        itm = self.t("PR_ITM")
        mst = self.t("ITM_MST")
        m = hdr.merge(itm, on="PR_NO").merge(mst, on="ITM_CD")
        d = m.REQ_DT.map(to_date)
        sel = m[(m.REQ_DEPT_CD == dept) & (m.ITM_GRP_CD == grp) & (d < before) & (d >= before - timedelta(days=days))]
        return sel

    # ---------- 사실 계산 ----------
    def facts(self, pr: str) -> dict:
        cache = self.__dict__.setdefault("_facts_cache", {})
        if pr not in cache:
            cache[pr] = self._facts(pr)
        return dict(cache[pr])

    def _facts(self, pr: str) -> dict:
        h = self.hdr(pr)
        ln = self.line(pr)
        req_dt = to_date(h["REQ_DT"])
        itm = self.item(ln["ITM_CD"])
        grp = self.group(itm["ITM_GRP_CD"])
        vnd = self.vendor(ln["VND_CD"])
        amount = float(ln["QTY"]) * float(ln["UNIT_PRC"])
        ctr = self.contract(ln["VND_CD"], ln["ITM_CD"], req_dt)
        over = None
        if ctr is not None:
            over = round((float(ln["UNIT_PRC"]) - float(ctr["CTR_PRC"])) / float(ctr["CTR_PRC"]) * 100, 1)
        qts = self.quotes(pr)
        quote_count = int(qts.VND_CD.nunique())
        fyq = quarter_of(req_dt)
        bdg = self.budget(h["REQ_DEPT_CD"], fyq)
        remaining = float(bdg["BDG_AMT"]) - float(bdg["USED_AMT"])
        dl = self.deliveries(ln["VND_CD"], req_dt - timedelta(days=90), req_dt)
        late = int((dl.GR_DT.map(to_date) > dl.DUE_DT.map(to_date)).sum()) if not dl.empty else 0
        recent = self.recent_requests(h["REQ_DEPT_CD"], itm["ITM_GRP_CD"], req_dt)
        recent_amount = float((recent.QTY * recent.UNIT_PRC).sum()) if not recent.empty else 0.0
        return {
            "PR_NO": pr,
            "req_date": req_dt.isoformat(),
            "dept": h["REQ_DEPT_CD"],
            "dept_name": self.dept(h["REQ_DEPT_CD"])["DEPT_NM"],
            "urgent": h["URG_FLG"] == "Y",
            "description": h["REQ_DESC"],
            "item": ln["ITM_CD"],
            "item_name": itm["ITM_NM"],
            "item_group": itm["ITM_GRP_CD"],
            "group_name": grp["GRP_NM"],
            "vendor": ln["VND_CD"],
            "vendor_name": None if vnd is None else vnd["VND_NM"],
            "vendor_registered": vnd is not None,
            "vendor_grade": None if vnd is None else vnd["VND_GRD"],
            "qty": int(ln["QTY"]),
            "unit_price": float(ln["UNIT_PRC"]),
            "amount": amount,
            "contract_price": None if ctr is None else float(ctr["CTR_PRC"]),
            "price_over_pct": over,
            "quote_count": quote_count,
            "fiscal_quarter": fyq,
            "budget_remaining": remaining,
            "late_90d": late,
            "days_to_quarter_end": (quarter_end(req_dt) - req_dt).days,
            "recent_same_group_amount_14d": recent_amount,
            "recent_same_group_requests_14d": recent.PR_NO.tolist(),
        }
