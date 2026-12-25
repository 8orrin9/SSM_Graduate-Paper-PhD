"""의미 레이어(C1). 3.3절.

온톨로지(OWL 2)와 R2RML 매핑을 rdflib로 읽어,
- 원천 행을 그대로 나열한 "원천 맥락"(조건 A)과
- 개념·관계·코드 의미·파생 지표로 풀어 쓴 "의미 맥락"(조건 B~E)
을 같은 데이터로부터 만든다. 두 맥락에 담긴 원천 정보의 범위는 같고, 표현만 다르다.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from functools import cached_property

import pandas as pd
from rdflib import RDF, RDFS, Graph, Literal, Namespace, URIRef

from .config import PKG
from .store import ErpData, quarter_end, quarter_of, to_date

PR = Namespace("https://example.org/procurement#")
RR = Namespace("http://www.w3.org/ns/r2rml#")


def _ko(g: Graph, s, p) -> str | None:
    for o in g.objects(s, p):
        if isinstance(o, Literal) and (o.language in (None, "ko")):
            return str(o)
    return None


@dataclass
class Ontology:
    ttl_path: str = str(PKG / "ontology" / "procurement.ttl")
    map_path: str = str(PKG / "ontology" / "mapping.r2rml.ttl")

    @cached_property
    def graph(self) -> Graph:
        g = Graph()
        g.parse(self.ttl_path, format="turtle")
        return g

    @cached_property
    def mapping(self) -> dict:
        """{table: {"class": 라벨, "columns": {col: 속성 라벨}}}"""
        m = Graph()
        m.parse(self.map_path, format="turtle")
        out = {}
        for tm in m.subjects(RDF.type, RR.TriplesMap):
            lt = next(m.objects(tm, RR.logicalTable))
            table = str(next(m.objects(lt, RR.tableName)))
            sm = next(m.objects(tm, RR.subjectMap))
            cls = next(m.objects(sm, RR["class"]))
            cols = {}
            for pom in m.objects(tm, RR.predicateObjectMap):
                pred = next(m.objects(pom, RR.predicate))
                om = next(m.objects(pom, RR.objectMap))
                col = str(next(m.objects(om, RR.column)))
                cols[col] = self.label(pred)
            out[table] = {"class": self.label(cls), "columns": cols}
        return out

    def label(self, uri: URIRef) -> str:
        return _ko(self.graph, uri, RDFS.label) or str(uri).split("#")[-1]

    def comment(self, uri: URIRef) -> str | None:
        return _ko(self.graph, uri, RDFS.comment)

    @cached_property
    def codes(self) -> dict:
        """{속성 라벨: {코드: 의미}}"""
        out: dict[str, dict[str, str]] = {}
        for cv in self.graph.subjects(RDF.type, PR.CodeValue):
            prop = next(self.graph.objects(cv, PR.codeOf))
            code = str(next(self.graph.objects(cv, PR.codeValue)))
            out.setdefault(self.label(prop), {})[code] = self.label(cv)
        return out

    @cached_property
    def rules(self) -> dict:
        out = {}
        for r in self.graph.subjects(RDF.type, PR.PurchasingRule):
            out[self.label(r)] = _ko(self.graph, r, PR.ruleText)
        return dict(sorted(out.items()))

    def derived_desc(self, local: str) -> str:
        u = PR[local]
        c = self.comment(u)
        return f"{self.label(u)}" + (f" — {c}" if c else "")


def _fmt(v) -> str:
    if isinstance(v, float) and v.is_integer():
        return f"{int(v):,}"
    if isinstance(v, (int,)) and not isinstance(v, bool):
        return f"{v:,}"
    return str(v)


class SemanticLayer:
    def __init__(self, data: ErpData, onto: Ontology | None = None):
        self.data = data
        self.onto = onto or Ontology()

    # ---------- 공통: 요청과 관련된 원천 행 모으기 (1~2단계 관계) ----------
    def related_rows(self, pr: str) -> list[tuple[str, dict]]:
        d = self.data
        h = d.hdr(pr)
        ln = d.line(pr)
        dt = to_date(h["REQ_DT"])
        rows: list[tuple[str, dict]] = [("PR_HDR", {k: h[k] for k in ["PR_NO", "REQ_DEPT_CD", "REQ_DT", "URG_FLG", "STS_CD", "REQ_DESC"]}),
                                        ("PR_ITM", ln)]
        rows.append(("DEPT", d.dept(h["REQ_DEPT_CD"])))
        itm = d.item(ln["ITM_CD"])
        rows.append(("ITM_MST", itm))
        rows.append(("ITM_GRP", d.group(itm["ITM_GRP_CD"])))
        v = d.vendor(ln["VND_CD"])
        if v is not None:
            rows.append(("VND_MST", v))
        for _, r in d.contracts_for_item(ln["ITM_CD"]).iterrows():
            rows.append(("CTR_PRC", r.to_dict()))
        for _, r in d.quotes(pr).iterrows():
            rows.append(("QT", r.to_dict()))
        rows.append(("BDG", d.budget(h["REQ_DEPT_CD"], quarter_of(dt))))
        dl = d.deliveries(ln["VND_CD"], dt - timedelta(days=90), dt)
        for _, r in dl.iterrows():
            rows.append(("PO_HIST", {"PO_NO": r.PO_NO, "VND_CD": r.VND_CD, "DUE_DT": r.DUE_DT}))
            rows.append(("GR_HIST", {"PO_NO": r.PO_NO, "GR_DT": r.GR_DT}))
        # 같은 부서의 최근 14일 요청
        hdr = d.t("PR_HDR")
        rec = hdr[(hdr.REQ_DEPT_CD == h["REQ_DEPT_CD"])]
        rd = rec.REQ_DT.map(to_date)
        rec = rec[(rd < dt) & (rd >= dt - timedelta(days=14))]
        for p in rec.PR_NO:
            rows.append(("PR_HDR(최근)", {k: v for k, v in d.hdr(p).items() if k in ["PR_NO", "REQ_DEPT_CD", "REQ_DT"]}))
            rows.append(("PR_ITM(최근)", d.line(p)))
        return rows

    # ---------- 조건 A: 원천 맥락 ----------
    def raw_context(self, pr: str) -> str:
        lines = ["[원천 데이터] 테이블과 컬럼 이름은 시스템 원본 그대로이다."]
        for table, row in self.related_rows(pr):
            vals = ", ".join(f"{k}={v}" for k, v in row.items())
            lines.append(f"- {table}: {vals}")
        return "\n".join(lines)

    # ---------- 조건 B~E: 의미 맥락 ----------
    def semantic_context(self, pr: str) -> str:
        d = self.data
        o = self.onto
        f = d.facts(pr)
        h = d.hdr(pr)
        dt = to_date(h["REQ_DT"])
        codes = o.codes
        out = ["[의미 레이어] 원천 데이터를 구매 업무 개념으로 풀어 쓴 것이다."]

        def labeled(table: str, row: dict, skip=()) -> str:
            cols = o.mapping.get(table.split("(")[0], {}).get("columns", {})
            parts = []
            for k, v in row.items():
                if k in skip:
                    continue
                name = cols.get(k, k)
                meaning = codes.get(name, {}).get(str(v))
                parts.append(f"{name}: {_fmt(v)}" + (f" ({meaning})" if meaning else ""))
            return ", ".join(parts)

        out.append(f"■ 구매요청 {pr}")
        out.append("  " + labeled("PR_HDR", {k: h[k] for k in ["REQ_DT", "URG_FLG", "STS_CD", "REQ_DESC"]}))
        out.append(f"  요청 부서: {f['dept']} {f['dept_name']}")
        out.append(f"  요청 품목: {f['item']} {f['item_name']} (품목군 {f['item_group']} {f['group_name']}), "
                   f"수량 {f['qty']:,}, 요청 단가 {f['unit_price']:,.0f}원")
        if f["vendor_registered"]:
            g = codes.get(o.label(PR.vendorGrade), {}).get(f["vendor_grade"], f["vendor_grade"])
            out.append(f"  희망 공급업체: {f['vendor']} {f['vendor_name']} (공급업체 등급 {f['vendor_grade']}: {g})")
        else:
            out.append(f"  희망 공급업체: {f['vendor']} (공급업체 마스터에 등록되어 있지 않음)")

        out.append("■ 관련 계약")
        cs = d.contracts_for_item(f["item"])
        if cs.empty:
            out.append("  이 품목의 계약 없음")
        for _, c in cs.iterrows():
            mark = " ← 희망 공급업체" if c.VND_CD == f["vendor"] else ""
            out.append(f"  공급업체 {c.VND_CD}: 계약 단가 {c.CTR_PRC:,.0f}원, 유효 종료일 {c.VALID_TO}{mark}")

        out.append("■ 견적")
        for _, q in d.quotes(pr).iterrows():
            out.append(f"  공급업체 {q.VND_CD}: {q.QT_AMT:,.0f}원")

        out.append("■ 파생 지표 (의미 레이어가 계산한 값)")
        out.append(f"  {o.label(PR.estimatedAmount)}: {f['amount']:,.0f}")
        over = "계산 불가(희망 공급업체와 유효 계약 없음)" if f["price_over_pct"] is None else f"{f['price_over_pct']}"
        out.append(f"  {o.label(PR.priceOverContractPct)}: {over}")
        out.append(f"  {o.label(PR.quoteCount)}: {f['quote_count']}")
        out.append(f"  {o.label(PR.budgetRemaining)} ({f['fiscal_quarter']}): {f['budget_remaining']:,.0f}")
        out.append(f"  {o.label(PR.lateDeliveries90d)} (공급업체 {f['vendor']}): {f['late_90d']}")
        out.append(f"  {o.label(PR.daysToQuarterEnd)}: {f['days_to_quarter_end']} (분기 종료일 {quarter_end(dt).isoformat()})")

        out.append("■ 같은 부서의 최근 14일 요청")
        hdr = d.t("PR_HDR")
        rec = hdr[(hdr.REQ_DEPT_CD == f["dept"])]
        rd = rec.REQ_DT.map(to_date)
        rec = rec[(rd < dt) & (rd >= dt - timedelta(days=14))]
        if rec.empty:
            out.append("  없음")
        for p in rec.PR_NO:
            rf = d.facts(p)
            out.append(f"  {p} ({rf['req_date']}): 품목군 {rf['item_group']} {rf['group_name']}, 추정 금액 {rf['amount']:,.0f}원")
        return "\n".join(out)

    def explicit_rules_text(self) -> str:
        return "\n".join(f"- {k}: {v}" for k, v in self.onto.rules.items())

    def entity_keys(self, pr: str, raw: bool = False) -> dict:
        """판단 기록의 엔티티 연결과 엔티티 기반 검색에 쓰는 식별자.

        raw=True(조건 F)면 의미 레이어 식별자 대신 원천 테이블의 컬럼=코드 값으로 연결한다.
        """
        f = self.data.facts(pr)
        if raw:
            return {"vendor": f"VND_CD={f['vendor']}", "itemGroup": f"ITM_GRP_CD={f['item_group']}",
                    "dept": f"DEPT_CD={f['dept']}", "item": f"ITM_CD={f['item']}"}
        return {"vendor": f"vendor:{f['vendor']}", "itemGroup": f"itemGroup:{f['item_group']}",
                "dept": f"dept:{f['dept']}", "item": f"item:{f['item']}"}
