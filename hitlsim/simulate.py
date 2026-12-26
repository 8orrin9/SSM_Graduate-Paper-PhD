"""실험 조건 하나를 구매요청 흐름 전체에 대해 실행한다 (5장 평가, 4장 시연 공용)."""
from __future__ import annotations

import json
import random
import re
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .autonomy import AutonomyManager, Outcome
from .engine import COND_FMT, ENTITY_RETRIEVAL, RAW_CONDS, Engine
from .llm import BaseLLM
from .rules import OracleResult, explicit_only, is_critical_error, oracle
from .semantic_layer import SemanticLayer
from .store import ErpData
from .traces import TraceStore, build_trace, maybe_omit

# DO4 인용 값 검증: 현재 요청의 지표 이름과 정확히 대응하는 값만 비교한다.
# 다른 요청·기록의 값(PR-..., T-...), AI가 계산한 파생 값(합산, 초과액, 상한, 기준)은 제외한다.
VALUE_LABELS = {"추정 금액": "amount", "견적 건수": "quote_count", "계약 단가 대비 초과율": "price_over_pct",
                "분기 예산 잔액": "budget_remaining", "납기 지연 횟수": "late_90d"}
EXCLUDE = re.compile(r"PR-\d|T-\d|직전|이전|합산|상한|기준|초과액")


def _num(v) -> float | None:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    m = re.search(r"-?\d[\d,]*\.?\d*", str(v))
    return float(m.group(0).replace(",", "")) if m else None


def value_accuracy(cited: dict, f: dict) -> tuple[int, int]:
    """AI가 인용한 현재 요청의 지표 값 중 (일치 수, 확인 수)."""
    ok = n = 0
    for name, val in (cited or {}).items():
        name = str(name)
        if EXCLUDE.search(name):
            continue
        base = re.sub(r"\s*\(.*?\)\s*$", "", name).strip()
        key = next((k for lab, k in VALUE_LABELS.items() if base == lab or base.endswith(lab)), None)
        if key is None or f.get(key) is None:
            continue
        x = _num(val)
        if x is None:
            continue
        truth = float(f[key])
        n += 1
        if abs(x - truth) <= max(0.5, abs(truth) * 0.01):
            ok += 1
    return ok, n


def _hms(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def run_condition(data: ErpData, cfg: dict, llm: BaseLLM, condition: str, seed: int = 0,
                  limit: int | None = None, out_dir: str | Path | None = None, verbose: bool = True,
                  progress_every: int = 10) -> dict:
    sem = SemanticLayer(data)
    eng = Engine(llm, sem, cfg)
    r = cfg["retrieval"]
    store = TraceStore(COND_FMT[condition], r["embedding"], r["st_model"], r["top_k"], r["prioritize_corrected"],
                       entity_filter=condition in ENTITY_RETRIEVAL) \
        if COND_FMT[condition] else None
    am = AutonomyManager(cfg, seed=seed)
    rng = random.Random(seed + 7)
    omit_rate = cfg["reviewer"]["rationale_omission_rate"]
    # 검토자 오류(revision): AI 제안이 틀렸는데 검토자가 놓치고 그대로 승인할 확률
    miss_rate = cfg["reviewer"].get("decision_miss_rate", 0.0)
    raw_keys = condition in RAW_CONDS

    ids = data.request_ids()[: limit or None]
    rows, details = [], []
    jsonl = None
    if out_dir:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        jsonl = open(out_dir / f"{condition}_s{seed}_details.jsonl", "w", encoding="utf-8")

    t0 = time.time()
    n_events = 0
    tok_in = 0
    for step, pr in enumerate(ids, 1):
        f = data.facts(pr)
        gold = oracle(f)
        level_before = am.level
        p = eng.propose(pr, condition, store, am.needs_agreement(f["amount"]))
        retrieved = {t.trace_id: t for t in (store.traces if store else []) if t.trace_id in p.retrieved}
        # 유사 기록의 수정 이력: 우선 포함 규칙으로 끼워 넣은 기록은 '유사'로 보지 않는다
        injected = getattr(store, "last_injected", None) if store else None
        similar_corrected = any(t.review_type == "수정" and t.trace_id != injected for t in retrieved.values())
        route = am.route(f["amount"], p.agreement, explicit_only_basis=not p.cited_traces,
                         similar_corrected=similar_corrected)
        correct = p.decision == gold.decision
        critical = is_critical_error(p.decision, gold.decision)
        audited = False
        trace_id = None
        reviewer_missed = False
        if route == "review" or (route == "auto" and (audited := am.audit())):
            src = "review" if route == "review" else "audit"
            # 검토자가 AI의 오류를 놓치면, 검토자가 본 '정답'은 AI 제안이고 기록도 그 판단으로 남는다
            reviewer_missed = (not correct) and miss_rate > 0 and rng.random() < miss_rate
            seen = gold
            if reviewer_missed:
                dec, rule = explicit_only(f)
                seen = OracleResult(p.decision, rule if dec == p.decision else None, evidence=gold.evidence)
            if store is not None:
                t = build_trace(store.next_id(), store.fmt, f, p.decision, seen, sem.entity_keys(pr, raw=raw_keys),
                                omit_rationale=maybe_omit(omit_rate, rng))
                store.add(t)
                trace_id = t.trace_id
            am.record(Outcome(correct or reviewer_missed, critical and not reviewer_missed, src), step)
            final = seen.decision
        else:
            final = p.decision

        # DO4: 근거 인용의 정확성과 충실성
        valid_cites = [c for c in p.cited_traces if c in retrieved]
        rule_ok = None
        if gold.deciding_rule and gold.deciding_rule.startswith("R"):
            rule_ok = gold.deciding_rule in p.applied_rules
        faithful = None
        if gold.hidden and correct:
            faithful = any(retrieved[c]._gold_rule == gold.deciding_rule for c in valid_cites)
        v_ok, v_n = value_accuracy(p.cited_values, f)

        row = dict(step=step, PR_NO=pr, condition=condition, seed=seed, level=level_before, route=route,
                   audited=audited, ai_decision=p.decision, gold_decision=gold.decision, gold_rule=gold.deciding_rule,
                   hidden=gold.hidden, correct=correct, critical=critical, final_decision=final,
                   undetected_error=(route == "auto" and not audited and not correct) or reviewer_missed,
                   reviewer_missed=reviewer_missed,
                   agreement=p.agreement, n_retrieved=len(p.retrieved), n_cited=len(p.cited_traces),
                   n_valid_cited=len(valid_cites), rule_cite_ok=rule_ok, faithful=faithful,
                   value_ok=v_ok, value_n=v_n, parse_error=p.parse_error, trace_id=trace_id,
                   in_tok=p.usage.input_tokens, out_tok=p.usage.output_tokens, amount=f["amount"])
        rows.append(row)
        det = dict(row, rationale=p.rationale, applied_rules=p.applied_rules, cited_traces=p.cited_traces,
                   cited_values=p.cited_values, retrieved=p.retrieved, samples=p.samples)
        details.append(det)
        if jsonl:
            jsonl.write(json.dumps(det, ensure_ascii=False, default=str) + "\n")
            jsonl.flush()
        tok_in += p.usage.input_tokens
        if verbose:
            # 진척도: 단계 전환은 즉시, 나머지는 progress_every건마다
            for e in am.events[n_events:]:
                print(f"[{condition} s{seed}]   ▶ {e['kind']} {e['from_level']}→{e['to_level']} ({e['step']}번째 요청 후)", flush=True)
            n_events = len(am.events)
            if step % progress_every == 0 or step == len(ids):
                el = time.time() - t0
                eta = el / step * (len(ids) - step)
                acc_all = np.mean([x["correct"] for x in rows])
                acc_recent = np.mean([x["correct"] for x in rows[-progress_every:]])
                print(f"[{condition} s{seed}] {step}/{len(ids)} ({step / len(ids):.0%}) | 누적 정확도 {acc_all:.3f}"
                      f" | 최근 {progress_every}건 {acc_recent:.2f} | 단계 {am.level} | 경과 {_hms(el)}"
                      f" | 남은 시간 약 {_hms(eta)} | 입력 토큰 {tok_in / 1e6:.2f}M", flush=True)

    if jsonl:
        jsonl.close()
    df = pd.DataFrame(rows)
    res = dict(rows=df, events=am.events, traces=[t.public_dict() for t in (store.traces if store else [])],
               store=store, summary=summarize(df, am.events), llm=llm.name, is_mock=llm.is_mock)
    if out_dir:
        df.to_csv(out_dir / f"{condition}_s{seed}_rows.csv", index=False, encoding="utf-8-sig")
        with open(out_dir / f"{condition}_s{seed}_events.json", "w", encoding="utf-8") as fh:
            json.dump(am.events, fh, ensure_ascii=False, indent=1)
        with open(out_dir / f"{condition}_s{seed}_traces.json", "w", encoding="utf-8") as fh:
            json.dump(res["traces"], fh, ensure_ascii=False, indent=1)
        with open(out_dir / f"{condition}_s{seed}_summary.json", "w", encoding="utf-8") as fh:
            json.dump(res["summary"] | {"llm": llm.name, "is_mock": llm.is_mock}, fh, ensure_ascii=False, indent=1)
    return res


def summarize(df: pd.DataFrame, events: list) -> dict:
    rev = df[df.route == "review"]
    hid = df[df.hidden]
    windows = [round(float(w.correct.mean()), 3) for _, w in df.groupby((df.step - 1) // 50)]
    s = dict(
        n=len(df),
        accuracy=round(float(df.correct.mean()), 4),
        accuracy_hidden=round(float(hid.correct.mean()), 4) if len(hid) else None,
        accuracy_explicit=round(float(df[~df.hidden].correct.mean()), 4),
        accuracy_by_50=windows,
        intervention_rate=round(float((~rev.correct).mean()), 4) if len(rev) else None,
        auto_share=round(float((df.route == "auto").mean()), 4),
        undetected_errors=int(df.undetected_error.sum()),
        critical_errors=int(df.critical.sum()),
        final_level=df.level.iloc[-1] if len(df) else None,
        events=[{k: e[k] for k in ("step", "kind", "from_level", "to_level")} for e in events],
        cite_validity=_ratio(df.n_valid_cited.sum(), df.n_cited.sum()),
        rule_cite_accuracy=_ratio(df.rule_cite_ok.dropna().sum(), df.rule_cite_ok.dropna().count()),
        faithfulness_hidden=_ratio(df.faithful.dropna().sum(), df.faithful.dropna().count()),
        value_accuracy=_ratio(df.value_ok.sum(), df.value_n.sum()),
        tokens_in=int(df.in_tok.sum()), tokens_out=int(df.out_tok.sum()),
        parse_errors=int(df.parse_error.sum()),
    )
    return s


def _ratio(a, b):
    return round(float(a) / float(b), 4) if b else None