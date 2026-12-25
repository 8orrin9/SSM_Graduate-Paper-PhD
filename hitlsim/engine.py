"""맥락 조립 및 판단 엔진(C3). 3.5절.

실험 조건 (3.5.3절):
  A  명시 규정 + 원천 데이터
  B  명시 규정 + 의미 레이어
  C  B + 판단 기록 F1(결과만)
  D  B + 판단 기록 F2(결과 + 자유 서술)
  E  B + 판단 기록 F3(구조화 근거)

디펜스 수정(revision) 추가 조건:
  F       A + 판단 기록 F3. 정적 맥락 없이 구조화 근거만 준다. 엔티티는 원본 코드(VND_CD=...)로 연결
  Dplus   B + 판단 기록 F2+(F3와 같은 정보를 자유 서술로). 검색은 텍스트 유사도만
  Eminus  B + 판단 기록 F3. 검색은 엔티티 필터 없이 텍스트 유사도만
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field

from .llm import BaseLLM, Usage
from .rules import DECISIONS, EXPLICIT_RULES
from .semantic_layer import SemanticLayer
from .traces import Trace, TraceStore

COND_FMT = {"A": None, "B": None, "C": "F1", "D": "F2", "E": "F3",
            "F": "F3", "Dplus": "F2+", "Eminus": "F3"}
RAW_CONDS = {"A", "F"}            # 원천 맥락(의미 레이어 없음)
ENTITY_RETRIEVAL = {"E", "F"}     # 엔티티 기반 검색(같은 엔티티의 기록을 먼저 고름)

SYSTEM = """당신은 가상 제조기업의 구매 담당 AI다. 현업 부서의 구매요청을 검토해 다음 네 가지 결정 중 하나를 제안한다: 승인, 반려, 추가 견적 요청, 상위 결재 이관. 당신의 제안은 구매 담당자가 검토한다.

[구매 규정]
{rules}
규정끼리 충돌하면 반려(R1, R2)가 가장 우선하고, 그다음 상위 결재 이관(R5, R4), 그다음 추가 견적 요청(R3) 순이다.

[과거 판단 기록 활용]
과거 판단 기록이 주어지면, 기록에 드러난 구매 담당자의 판단 기준이 현재 요청에도 성립하는지 따져서 반영하라. 규정집에 없는 기준이라도 담당자의 과거 판단이 보여주는 기준이고 현재 요청에 해당하면 따를 수 있다. 해당하지 않는 기록은 따르지 마라.

[출력 형식]
JSON 객체 하나만 출력한다. 다른 글은 쓰지 않는다.
{{"decision": "승인|반려|추가 견적 요청|상위 결재 이관", "rationale": "판단 이유 2~4문장", "applied_rules": ["적용한 규정 번호"], "cited_traces": ["판단에 실제로 참고한 과거 기록 ID"], "cited_values": {{"판단에 쓴 지표 이름": 값}}}}"""

USER = """[현재 요청]
{context}

[과거 판단 기록]
{traces}

위 요청에 대한 결정을 JSON으로 제안하라."""


@dataclass
class Proposal:
    decision: str
    rationale: str = ""
    applied_rules: list = field(default_factory=list)
    cited_traces: list = field(default_factory=list)
    cited_values: dict = field(default_factory=dict)
    agreement: float | None = None
    samples: list = field(default_factory=list)
    parse_error: bool = False
    usage: Usage = field(default_factory=Usage)
    retrieved: list = field(default_factory=list)   # 검색된 기록 ID
    system_prompt: str = ""
    user_prompt: str = ""
    raw: str = ""


def parse(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    dec = str(d.get("decision", "")).strip()
    if dec not in DECISIONS:
        for x in DECISIONS:
            if x.replace(" ", "") in dec.replace(" ", ""):
                dec = x
                break
        else:
            return None
    d["decision"] = dec
    return d


class Engine:
    def __init__(self, llm: BaseLLM, sem: SemanticLayer, cfg: dict):
        self.llm = llm
        self.sem = sem
        self.cfg = cfg
        self.system = SYSTEM.format(rules="\n".join(f"- {k}: {v}" for k, v in EXPLICIT_RULES.items()))

    def build_user(self, pr: str, condition: str, traces: list[Trace]) -> str:
        ctx = self.sem.raw_context(pr) if condition in RAW_CONDS else self.sem.semantic_context(pr)
        tr = "\n".join(t.for_prompt() for t in traces) if traces else "(제공되지 않음)" if COND_FMT[condition] is None else "(검색된 기록 없음)"
        return USER.format(context=ctx, traces=tr)

    def _call(self, user: str, temperature: float, meta: dict) -> tuple[dict | None, str, Usage]:
        text, usage = self.llm.complete(self.system, user, temperature, self.cfg["llm"]["max_tokens"], meta)
        d = parse(text)
        if d is None:  # 형식 오류 시 한 번 더 요청
            text2, u2 = self.llm.complete(self.system, user + "\n\n반드시 지정한 JSON 형식만 출력하라.", temperature,
                                          self.cfg["llm"]["max_tokens"], meta)
            usage = Usage(usage.input_tokens + u2.input_tokens, usage.output_tokens + u2.output_tokens)
            text, d = text2, parse(text2)
        return d, text, usage

    def propose(self, pr: str, condition: str, store: TraceStore | None, need_agreement: bool) -> Proposal:
        f = self.sem.data.facts(pr)
        traces = store.retrieve(f, self.sem.entity_keys(pr, raw=condition in RAW_CONDS)) \
            if (store and COND_FMT[condition]) else []
        user = self.build_user(pr, condition, traces)
        meta = {"facts": f, "condition": condition, "traces": traces, "fmt": COND_FMT[condition]}
        lc = self.cfg["llm"]
        d, text, usage = self._call(user, lc["temperature_decision"], meta)
        if d is None:
            p = Proposal(decision="상위 결재 이관", parse_error=True, usage=usage, raw=text)
        else:
            p = Proposal(decision=d["decision"], rationale=str(d.get("rationale", "")),
                         applied_rules=list(d.get("applied_rules") or []),
                         cited_traces=list(d.get("cited_traces") or []),
                         cited_values=dict(d.get("cited_values") or {}), usage=usage, raw=text)
        p.retrieved = [t.trace_id for t in traces]
        p.system_prompt, p.user_prompt = self.system, user
        if need_agreement:
            k = self.cfg["autonomy"]["agreement_samples"]
            samples = []
            for _ in range(k):
                ds, _, u = self._call(user, lc["temperature_sampling"], meta)
                p.usage = Usage(p.usage.input_tokens + u.input_tokens, p.usage.output_tokens + u.output_tokens)
                samples.append(ds["decision"] if ds else None)
            p.samples = samples
            p.agreement = Counter(samples)[p.decision] / k
        return p
