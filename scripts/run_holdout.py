"""hold-out 평가 (revision): 판단 기록을 고정하고, 처음 보는 새 요청에서 판단 기록의 효과를 잰다.

1) 새 요청 생성:   python scripts/generate_data.py --holdout
2) 주 실험(results/experiment)과 추가 조건(results/revision)의 판단 기록을 그대로 쓴다. 각 조건·시드의 *_traces.json이 있어야 한다.
3) 실행:          python scripts/run_holdout.py [--conditions B C D E] [--seeds 0 1 2]

- 기록 저장소는 고정한다. hold-out 요청을 처리하는 동안 새 기록을 더하지 않는다.
- 자율성 단계와 합의도 없이, 요청마다 한 번 판단한 결정을 정답과 비교한다.
- 조건 B(기록 없음)는 '기록이 쌓이기 전', 기록이 있는 조건은 '500건을 처리한 뒤'의 판단이다.
결과: results/holdout/ 아래 요청별 rows.csv와 summary.csv
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hitlsim.config import ROOT, load_config  # noqa: E402
from hitlsim.engine import COND_FMT, ENTITY_RETRIEVAL, Engine  # noqa: E402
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--data", default=str(ROOT / "data" / "holdout.sqlite"))
    ap.add_argument("--gold", default=str(ROOT / "data" / "gold.csv"), help="주 실험 요청의 정답 (기록의 규칙 확인용)")
    ap.add_argument("--traces-dir", nargs="+",
                    default=[str(ROOT / "results" / "experiment"), str(ROOT / "results" / "revision")])
    ap.add_argument("--conditions", nargs="+", default=["B", "C", "D", "E"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT / "results" / "holdout"))
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.mock:
        cfg["llm"]["provider"] = "mock"
    data = ErpData.from_sqlite(args.data)
    gold = pd.read_csv(args.gold)
    sem = SemanticLayer(data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = data.request_ids()[: args.limit or None]

    rows = []
    for seed in args.seeds:
        for c in args.conditions:
            store = load_store(cfg, c, seed, args.traces_dir, gold) if COND_FMT[c] else None
            eng = Engine(make_llm(cfg, seed=seed), sem, cfg)
            for i, pr in enumerate(ids, 1):
                f = data.facts(pr)
                g = oracle(f)
                p = eng.propose(pr, c, store, need_agreement=False)
                retrieved = {t.trace_id: t for t in (store.traces if store else []) if t.trace_id in p.retrieved}
                cites = [x for x in p.cited_traces if x in retrieved]
                rows.append(dict(
                    PR_NO=pr, condition=c, seed=seed, n_traces=len(store.traces) if store else 0,
                    gold_decision=g.decision, gold_rule=g.deciding_rule, hidden=g.hidden,
                    ai_decision=p.decision, correct=p.decision == g.decision,
                    same_rule_retrieved=any(t._gold_rule == g.deciding_rule for t in retrieved.values()) if g.hidden else None,
                    faithful=any(retrieved[x]._gold_rule == g.deciding_rule for x in cites) if (g.hidden and p.decision == g.decision) else None,
                    parse_error=p.parse_error, in_tok=p.usage.input_tokens, out_tok=p.usage.output_tokens,
                    rationale=p.rationale, cited_traces=p.cited_traces))
                if i % 25 == 0:
                    print(f"[holdout {c} s{seed}] {i}/{len(ids)}", flush=True)
            df = pd.DataFrame([r for r in rows if r["condition"] == c and r["seed"] == seed])
            print(json.dumps(dict(condition=c, seed=seed, accuracy=round(df.correct.mean(), 3),
                                  hidden=round(df[df.hidden].correct.mean(), 3),
                                  explicit=round(df[~df.hidden].correct.mean(), 3)), ensure_ascii=False), flush=True)
            pd.DataFrame(rows).to_csv(out / "holdout_rows.csv", index=False, encoding="utf-8-sig")

    df = pd.DataFrame(rows)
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
