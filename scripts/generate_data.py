"""가상 데이터 생성: python scripts/generate_data.py [--config config.yaml] [--out data]

hold-out 평가용 새 요청(마스터는 같고 요청만 새로 생성):
  python scripts/generate_data.py --holdout
  → data/holdout.sqlite, data/holdout_gold.csv (요청 200건, PR-1001부터, 요청 시드 2027)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hitlsim.config import ROOT, load_config  # noqa: E402
from hitlsim.data_gen import Generator  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=str(ROOT / "data"))
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--holdout-n", type=int, default=200)
    ap.add_argument("--holdout-seed", type=int, default=2027)
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.holdout:
        cfg["data"]["n_requests"] = args.holdout_n
        data, gold = Generator(cfg, request_seed=args.holdout_seed, pr_start=1001).generate()
        name, gold_name = "holdout.sqlite", "holdout_gold.csv"
    else:
        data, gold = Generator(cfg).generate()
        name, gold_name = "erp.sqlite", "gold.csv"
    data.to_sqlite(out / name)
    gold.to_csv(out / gold_name, index=False, encoding="utf-8-sig")
    print(f"요청 {len(gold)}건 생성 → {out}")
    print(gold.groupby(["gold_rule"], dropna=False).size().rename("건수").to_string())
    print(f"숨은 규칙이 결정한 비율: {gold.hidden.mean():.1%}")


if __name__ == "__main__":
    main()
