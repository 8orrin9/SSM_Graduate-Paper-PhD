"""5장 평가 실험: python scripts/run_experiment.py [--conditions A B C D E] [--repeats 3] [--mock]

revision 조건: --conditions F Dplus Eminus
검토자 오류 실험: --conditions E --reviewer-error 0.05 --out results/reviewer_error/r05

조건마다 반복 실행하고 results/experiment/ 아래에 요청별 기록, 단계 전환, 판단 기록, 요약을 저장한다.
반복 간에는 데이터는 같고 LLM 표본 추출과 감사 표본의 난수만 다르다.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hitlsim.config import ROOT, load_config  # noqa: E402
from hitlsim.llm import make_llm  # noqa: E402
from hitlsim.simulate import run_condition  # noqa: E402
from hitlsim.store import ErpData  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--data", default=str(ROOT / "data" / "erp.sqlite"))
    ap.add_argument("--conditions", nargs="+", default=None)
    ap.add_argument("--repeats", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model", choices=["model", "secondary_model"], default="model")
    ap.add_argument("--out", default=str(ROOT / "results" / "experiment"))
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--reviewer-error", type=float, default=None,
                    help="검토자 오류율: AI 오류를 놓칠 확률과 근거를 비울 확률을 모두 이 값으로 둔다")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.reviewer_error is not None:
        cfg["reviewer"]["decision_miss_rate"] = args.reviewer_error
        cfg["reviewer"]["rationale_omission_rate"] = args.reviewer_error
    if args.mock:
        cfg["llm"]["provider"] = "mock"
    conds = args.conditions or cfg["experiment"]["conditions"]
    reps = args.repeats or cfg["experiment"]["repeats"]
    data = ErpData.from_sqlite(args.data)
    out = Path(args.out)
    summaries = []
    total = reps * len(conds)
    k = 0
    t_all = time.time()
    for rep in range(reps):
        for c in conds:
            k += 1
            print(f"\n=== 실행 {k}/{total}: 조건 {c}, 시드 {rep} 시작 (전체 경과 {(time.time() - t_all) / 60:.0f}분) ===", flush=True)
            llm = make_llm(cfg, which=args.model, seed=rep)
            res = run_condition(data, cfg, llm, c, seed=rep, limit=args.limit, out_dir=out)
            s = res["summary"] | {"condition": c, "seed": rep, "llm": res["llm"], "is_mock": res["is_mock"]}
            summaries.append(s)
            print(json.dumps({k: s[k] for k in ["condition", "seed", "accuracy", "accuracy_hidden", "final_level"]},
                             ensure_ascii=False), flush=True)
    pd.DataFrame(summaries).to_csv(out / "summary_all.csv", index=False, encoding="utf-8-sig")
    print(f"요약: {out / 'summary_all.csv'}")


if __name__ == "__main__":
    main()
