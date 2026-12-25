"""판단 기록 저장소(C2)와 검색. 3.4절, 3.5.2절.

기록 형태:
  F1 결과만          요청, AI 제안, 최종 결정
  F2 결과+자유 서술   F1 + 현장 메모 수준의 자유 서술 근거
  F3 구조화 근거      Toulmin/QOC 구조의 전체 필드 + 의미 레이어 엔티티 연결
  F2+ 정보량 보강 서술  F3와 같은 내용(기준, 적용 조건, 근거 값, 관련 엔티티)을 칸 없이 자유 서술로 (revision 조건 Dplus)

각 기록의 _gold_rule 필드는 평가용 정답(어떤 규칙이 결정을 이끌었는지)이며 AI에게 절대 보여주지 않는다.
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field

import numpy as np

from .rules import HIDDEN_RULES, OracleResult


@dataclass
class Trace:
    trace_id: str
    request: str
    fmt: str                      # F1 | F2 | F3
    ai_proposal: str
    final_decision: str
    review_type: str              # 승인 그대로 | 수정
    case_text: str                # 검색용 요청 요약 (모든 형태 공통)
    note: str | None = None       # F2
    evidence: dict | None = None  # F3
    criterion: str | None = None  # F3
    rationale_type: str | None = None
    overrides_rule: list = field(default_factory=list)
    entities: list = field(default_factory=list)
    applies_when: str | None = None
    _gold_rule: str | None = None

    def for_prompt(self) -> str:
        head = f"기록 {self.trace_id} | 요청 {self.request} | {self.case_text} | AI 제안: {self.ai_proposal} | 최종 결정: {self.final_decision} ({self.review_type})"
        if self.fmt == "F1":
            return head
        if self.fmt in ("F2", "F2+"):
            return head + (f" | 검토자 메모: \"{self.note}\"" if self.note else "")
        body = {
            "review_type": self.review_type,
            "final_decision": self.final_decision,
            "evidence": self.evidence,
            "criterion": self.criterion,
            "rationale_type": self.rationale_type,
            "overrides_rule": self.overrides_rule,
            "entities": self.entities,
            "applies_when": self.applies_when,
        }
        return head + " | 구조화 근거: " + json.dumps(body, ensure_ascii=False)

    def public_dict(self) -> dict:
        d = asdict(self)
        d.pop("_gold_rule", None)
        return d


def case_text(f: dict) -> str:
    urg = "긴급" if f["urgent"] else "일반"
    return (f"{f['dept_name']} {urg} 요청, {f['group_name']} {f['item_name']}, "
            f"공급업체 {f['vendor_name'] or f['vendor']}, 추정 금액 {f['amount']:,.0f}원, 사유: {f['description']}")


RULE_TYPE_EXPLICIT = "명시 규정"


def build_trace(trace_id: str, fmt: str, f: dict, ai_proposal: str, gold: OracleResult,
                entities: dict, omit_rationale: bool = False) -> Trace:
    """정답 검토자가 검토를 마치며 남기는 판단 기록."""
    review = "승인 그대로" if ai_proposal == gold.decision else "수정"
    t = Trace(trace_id=trace_id, request=f["PR_NO"], fmt=fmt, ai_proposal=ai_proposal,
              final_decision=gold.decision, review_type=review, case_text=case_text(f),
              _gold_rule=gold.deciding_rule)
    if fmt == "F1" or omit_rationale:
        return t
    rule = gold.deciding_rule
    if rule and rule.startswith("H"):
        meta = HIDDEN_RULES[rule]
        fill = dict(item_group=f["item_group"], vendor=f["vendor"], dept=f["dept"])
        if fmt == "F2":
            t.note = meta["note_f2"]
            return t
        t.criterion = meta["criterion"]
        t.rationale_type = meta["type"] if meta["type"] != "규정의 예외" else "규정의 예외"
        t.overrides_rule = list(gold.waived) or list(meta["overrides"])
        t.applies_when = meta["applies_when"].format(**fill)
        if rule in ("H1", "H3", "H4", "H6"):
            t.entities = [entities["itemGroup"]] + ([entities["dept"]] if rule == "H4" else [])
        elif rule == "H2":
            t.entities = [entities["vendor"]]
        elif rule == "H5":
            t.entities = [entities["dept"], entities["itemGroup"]]
    else:
        # 명시 규정 또는 특이사항 없는 승인
        if fmt == "F2":
            t.note = (f"{rule} 규정대로 처리" if rule else "특이사항 없어서 승인")
            return t
        t.criterion = (f"명시 규정 {rule} 적용" if rule else "적용되는 제한 규정 없음")
        t.rationale_type = RULE_TYPE_EXPLICIT
        t.entities = [entities["vendor"], entities["itemGroup"]]
        t.applies_when = None
    t.evidence = gold.evidence
    if fmt == "F2+":
        return _flatten(t)
    return t


def _flatten(t: Trace) -> Trace:
    """F3 필드를 같은 정보량의 자유 서술 메모로 바꾼다 (형식만 다르고 정보량은 F3와 같다)."""
    parts = [t.criterion or ""]
    if t.overrides_rule:
        parts.append(f"이 기준 때문에 {', '.join(t.overrides_rule)} 규정은 적용하지 않았다")
    if t.applies_when:
        parts.append(f"{t.applies_when} 이 기준을 적용한다")
    if t.entities:
        parts.append(f"관련 대상은 {', '.join(t.entities)}이다")
    if t.evidence:
        vals = ", ".join(f"{k} {v:,}" if isinstance(v, int) else f"{k} {v}" for k, v in t.evidence.items())
        parts.append(f"이번 요청의 값은 {vals}였다")
    t.note = ". ".join(x for x in parts if x) + "."
    t.criterion = t.rationale_type = t.applies_when = t.evidence = None
    t.overrides_rule, t.entities = [], []
    return t


class _Embedder:
    def __init__(self, kind: str, st_model: str):
        self.kind = kind
        self.model = None
        if kind == "sentence-transformers":
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(st_model)
            except Exception:  # 설치되지 않았거나 모델을 받을 수 없으면 TF-IDF로 대체
                self.kind = "tfidf"
        self._cache: dict[str, np.ndarray] = {}

    def sims(self, query: str, docs: list[str]) -> np.ndarray:
        if not docs:
            return np.zeros(0)
        if self.kind == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
            m = vec.fit_transform(docs + [query])
            q = m[-1]
            return (m[:-1] @ q.T).toarray().ravel()
        need = [d for d in docs if d not in self._cache]
        if need:
            embs = self.model.encode(need, normalize_embeddings=True)
            for d, e in zip(need, embs):
                self._cache[d] = e
        q = self.model.encode([query], normalize_embeddings=True)[0]
        return np.array([float(self._cache[d] @ q) for d in docs])


class TraceStore:
    def __init__(self, fmt: str | None, embedding: str = "tfidf", st_model: str = "",
                 top_k: int = 5, prioritize_corrected: bool = True, entity_filter: bool | None = None):
        self.fmt = fmt
        # 엔티티 기반 검색: 기본은 F3일 때만 (조건 E). 조건 Eminus는 F3이지만 끔
        self.entity_filter = (fmt == "F3") if entity_filter is None else entity_filter
        self.traces: list[Trace] = []
        self.top_k = top_k
        self.prioritize_corrected = prioritize_corrected
        self.emb = _Embedder(embedding, st_model)
        self.last_injected: str | None = None

    def add(self, t: Trace) -> None:
        self.traces.append(t)

    def next_id(self) -> str:
        return f"T-{len(self.traces) + 1:04d}"

    def retrieve(self, f: dict, entities: dict) -> list[Trace]:
        self.last_injected = None
        if not self.traces or self.fmt is None:
            return []
        q = case_text(f)
        pool = self.traces
        if self.entity_filter:
            keys = set(entities.values())
            linked = [t for t in pool if keys & set(t.entities)]
            ranked = self._rank(q, linked)
            if len(ranked) < self.top_k:
                rest = [t for t in self._rank(q, pool) if t not in ranked]
                ranked += rest
        else:
            ranked = self._rank(q, pool)
        top = ranked[: self.top_k]
        if self.prioritize_corrected:
            corrected = [t for t in ranked if t.review_type == "수정" and t not in top]
            # 상위 k 안에 수정 기록이 없으면 가장 유사한 수정 기록 1건을 마지막 자리에 넣는다
            if corrected and not any(t.review_type == "수정" for t in top):
                top = top[: self.top_k - 1] + [corrected[0]]
                self.last_injected = corrected[0].trace_id
        return top

    def _rank(self, q: str, pool: list[Trace]) -> list[Trace]:
        if not pool:
            return []
        s = self.emb.sims(q, [t.case_text + " " + (t.note or "") + " " + (t.criterion or "") for t in pool])
        order = np.argsort(-s, kind="stable")
        return [pool[i] for i in order]


def maybe_omit(rate: float, rng: random.Random) -> bool:
    return rate > 0 and rng.random() < rate
