"""hold-out 평가 (revision): 판단 기록을 고정하고, 처음 보는 새 요청에서 판단 기록의 효과를 잰다.

1) 새 요청 생성:   python scripts/generate_data.py --holdout
2) 주 실험(results/experiment)과 추가 조건(results/revision)의 판단 기록을 그대로 쓴다. 각 조건·시드의 *_traces.json이 있어야 한다.
3) 실행:          python scripts/run_holdout.py --conditions B E F [--seeds 0 1 2] [--batch]

- 기록 저장소는 고정한다. hold-out 요청을 처리하는 동안 새 기록을 더하지 않는다.
- 자율성 단계와 합의도 없이, 요청마다 한 번 판단한 결정을 정답과 비교한다.
- 조건 B(기록 없음)는 '기록이 쌓이기 전', 기록이 있는 조건은 '500건을 처리한 뒤'의 판단이다.
- --batch: 요청이 서로 독립이므로 OpenAI Batch API(요금 절반, 최대 24시간)로 한 번에 보낸다.
  중간에 끊겨도 같은 명령을 다시 실행하면 저장된 배치 ID로 이어서 결과를 받는다.
  응답 형식이 깨진 몇 건만 일반 호출로 다시 판단한다.
결과: results/holdout/ 아래 요청별 holdout_rows.csv와 요약 csv
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hitlsim.config import ROOT, load_config  # noqa: E402
from hitlsim.engine import COND_FMT, ENTITY_RETRIEVAL, RAW_CONDS, Engine, parse  # noqa: E402
from hitlsim.llm import make_llm  # noqa: E402
from hitlsim.rules import oracle  # noqa: E402
from hitlsim.semantic_layer import SemanticLayer  # noqa: E402
from hitlsim.store import ErpData  # noqa: E402
from hitlsim.traces import Trace, TraceStore  # noqa: E402


def load_store(cfg: dict, condition: str, seed: int, traces_dirs: list, gold: pd.DataFrame) -> TraceStore:
    name = f"{condition}_s{seed}_traces.json"
    path = next((Path(d) / name for d in traces_dirs if (Path(d) / name).exists()), None)
    if path is None:
        raise SystemExit(f"{name}이 {traces_dirs}에 없습니다. 먼저 run_experiment.py로 조건 {condition}을 실행하세요.")
    rule_of = dict(zip(gold.PR_NO, gold.gold_rule.where(gold.gold_rule.notna(), None)))
    r = cfg["retrieval"]
    store = TraceStore(COND_FMT[condition], r["embedding"], r["st_model"], r["top_k"], r["prioritize_corrected"],
                       entity_filter=condition in ENTITY_RETRIEVAL)
    for d in json.loads(path.read_text(encoding="utf-8")):
        t = Trace(**d)
        t._gold_rule = rule_of.get(t.request)   # 근거 충실성 평가용. AI에게는 보이지 않는다
        store.add(t)
    return store


def make_row(pr, c, seed, store, g, decision, cited, rationale, parse_error, in_tok, out_tok, retrieved_ids):
    retrieved = {t.trace_id: t for t in (store.traces if store else []) if t.trace_id in retrieved_ids}
    cites = [x for x in cited if x in retrieved]
    correct = decision == g.decision
    return dict(
        PR_NO=pr, condition=c, seed=seed, n_traces=len(store.traces) if store else 0,
        gold_decision=g.decision, gold_rule=g.deciding_rule, hidden=g.hidden,
        ai_decision=decision, correct=correct,
        same_rule_retrieved=any(t._gold_rule == g.deciding_rule for t in retrieved.values()) if g.hidden else None,
        faithful=any(retrieved[x]._gold_rule == g.deciding_rule for x in cites) if (g.hidden and correct) else None,
        parse_error=parse_error, in_tok=in_tok, out_tok=out_tok, rationale=rationale, cited_traces=cited)


def run_sync(jobs, cfg, data, out):
    rows = []
    engines = {}
    sem = SemanticLayer(data)
    t0 = time.time()
    for k, (c, seed, pr, store) in enumerate(jobs, 1):
        eng = engines.setdefault(seed, Engine(make_llm(cfg, seed=seed), sem, cfg))
        g = oracle(data.facts(pr))
        p = eng.propose(pr, c, store, need_agreement=False)
        rows.append(make_row(pr, c, seed, store, g, p.decision, p.cited_traces, p.rationale, p.parse_error,
                             p.usage.input_tokens, p.usage.output_tokens, p.retrieved))
        if k % 10 == 0 or k == len(jobs):
            el = time.time() - t0
            acc = sum(r["correct"] for r in rows) / len(rows)
            print(f"[holdout] {k}/{len(jobs)} ({k / len(jobs):.0%}) | 조건 {c} 시드 {seed} | 누적 정확도 {acc:.3f}"
                  f" | 경과 {el / 60:.1f}분 | 남은 시간 약 {el / k * (len(jobs) - k) / 60:.0f}분", flush=True)
            pd.DataFrame(rows).to_csv(out / "holdout_rows_partial.csv", index=False, encoding="utf-8-sig")
    return rows


def build_batch_lines(jobs, cfg, data):
    """배치 입력 줄과, 요청별로 검색된 기록 ID(meta)를 만든다."""
    sem = SemanticLayer(data)
    eng = Engine(make_llm({**cfg, "llm": {**cfg["llm"], "provider": "mock"}}), sem, cfg)  # 프롬프트 조립만 사용
    budget = cfg["llm"]["max_tokens"] * 4   # 추론형 모델이 답을 비우지 않도록 넉넉히 (쓴 만큼만 과금)
    meta, lines = {}, []
    for c, seed, pr, store in jobs:
        f = data.facts(pr)
        traces = store.retrieve(f, sem.entity_keys(pr, raw=c in RAW_CONDS)) if store else []
        cid = f"{c}|{seed}|{pr}"
        meta[cid] = [t.trace_id for t in traces]
        body = {"model": cfg["llm"]["model"],
                "messages": [{"role": "system", "content": eng.system},
                             {"role": "user", "content": eng.build_user(pr, c, traces)}],
                "max_completion_tokens": budget}
        lines.append(json.dumps({"custom_id": cid, "method": "POST", "url": "/v1/chat/completions", "body": body},
                                ensure_ascii=False))
    return lines, meta


def rows_from_output(jobs, data, meta, results):
    """배치 결과를 행으로 바꾸고, 응답이 없거나 형식이 깨진 요청은 retry로 돌려준다."""
    rows, retry = [], []
    for c, seed, pr, store in jobs:
        cid = f"{c}|{seed}|{pr}"
        body = ((results.get(cid) or {}).get("response") or {}).get("body") or {}
        text = body["choices"][0]["message"].get("content") or "" if body.get("choices") else ""
        d = parse(text)
        if d is None:
            retry.append((c, seed, pr, store))
            continue
        u = body.get("usage", {})
        g = oracle(data.facts(pr))
        rows.append(make_row(pr, c, seed, store, g, d["decision"], list(d.get("cited_traces") or []),
                             str(d.get("rationale", "")), False, u.get("prompt_tokens", 0),
                             u.get("completion_tokens", 0), meta[cid]))
    return rows, retry


def run_batch(jobs, cfg, data, out, poll: int):
    from openai import OpenAI
    client = OpenAI()
    lines, meta = build_batch_lines(jobs, cfg, data)
    state_path = out / "batch_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    if state.get("n") != len(lines):
        inp = out / "batch_input.jsonl"
        inp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with open(inp, "rb") as fh:
            fobj = client.files.create(file=fh, purpose="batch")
        b = client.batches.create(input_file_id=fobj.id, endpoint="/v1/chat/completions", completion_window="24h",
                                  metadata={"description": "hitlsim holdout"})
        state = {"batch_id": b.id, "n": len(lines)}
        state_path.write_text(json.dumps(state), encoding="utf-8")
        print(f"배치 제출: {b.id} ({len(lines)}건). 끝날 때까지 기다립니다. 끊기면 같은 명령을 다시 실행하세요.", flush=True)

    t0 = time.time()
    while True:
        b = client.batches.retrieve(state["batch_id"])
        rc = b.request_counts
        pct = f"{rc.completed / rc.total:.0%}" if rc.total else "-"
        print(f"[batch {time.strftime('%H:%M:%S')}] 상태 {b.status} | 완료 {rc.completed}/{rc.total} ({pct}) | 실패 {rc.failed}"
              f" | 기다린 시간 {(time.time() - t0) / 60:.0f}분 (다음 확인 {poll}초 뒤)", flush=True)
        if b.status in ("completed", "expired", "failed", "cancelled"):
            break
        time.sleep(poll)
    if b.status == "failed":
        raise SystemExit(f"배치 실패: {b.errors}")

    results = {}
    if b.output_file_id:
        text = client.files.content(b.output_file_id).text
        (out / "batch_output.jsonl").write_text(text, encoding="utf-8")
        for ln in text.splitlines():
            if ln.strip():
                o = json.loads(ln)
                results[o["custom_id"]] = o
    rows, retry = rows_from_output(jobs, data, meta, results)
    if retry:
        print(f"응답이 없거나 형식이 깨진 {len(retry)}건을 일반 호출로 다시 판단합니다.", flush=True)
        rows += run_sync(retry, cfg, data, out)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--data", default=str(ROOT / "data" / "holdout.sqlite"))
    ap.add_argument("--gold", default=str(ROOT / "data" / "gold.csv"), help="주 실험 요청의 정답 (기록의 규칙 확인용)")
    ap.add_argument("--traces-dir", nargs="+",
                    default=[str(ROOT / "results" / "experiment"), str(ROOT / "results" / "revision")])
    ap.add_argument("--conditions", nargs="+", default=["B", "E", "F"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT / "results" / "holdout"))
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--batch", action="store_true", help="OpenAI Batch API로 한 번에 보낸다 (요금 절반)")
    ap.add_argument("--poll", type=int, default=120, help="배치 상태 확인 간격(초)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.mock:
        cfg["llm"]["provider"] = "mock"
    if args.batch and cfg["llm"]["provider"] != "openai":
        raise SystemExit("--batch는 provider가 openai일 때만 쓸 수 있습니다.")
    data = ErpData.from_sqlite(args.data)
    gold = pd.read_csv(args.gold)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = data.request_ids()[: args.limit or None]

    jobs = []
    for seed in args.seeds:
        for c in args.conditions:
            store = load_store(cfg, c, seed, args.traces_dir, gold) if COND_FMT[c] else None
            jobs += [(c, seed, pr, store) for pr in ids]
    rows = run_batch(jobs, cfg, data, out, args.poll) if args.batch else run_sync(jobs, cfg, data, out)

    df = pd.DataFrame(rows)
    df.to_csv(out / "holdout_rows.csv", index=False, encoding="utf-8-sig")
    by_run = df.groupby(["condition", "seed"]).apply(lambda g: pd.Series({
        "정확도": g.correct.mean(),
        "명시 규정 건": g[~g.hidden].correct.mean(),
        "숨은 규칙 건": g[g.hidden].correct.mean(),
        "같은 규칙 기록 검색 시 숨은 규칙 건": g[g.hidden & (g.same_rule_retrieved == True)].correct.mean(),  # noqa: E712
    }), include_groups=False)
    by_run.to_csv(out / "holdout_by_run.csv", encoding="utf-8-sig")
    summary = by_run.groupby("condition").agg(["mean", "min", "max"])
    summary.to_csv(out / "holdout_summary.csv", encoding="utf-8-sig")
    rule = df[df.hidden].groupby(["condition", "gold_rule"]).correct.mean().unstack("condition")
    rule.to_csv(out / "holdout_by_rule.csv", encoding="utf-8-sig")
    print(summary.round(3).to_string())
    print(rule.round(3).to_string())


if __name__ == "__main__":
    main()
