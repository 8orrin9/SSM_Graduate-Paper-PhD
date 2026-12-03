"""가상 데이터 생성: python scripts/generate_data.py [--config config.yaml] [--out data]"""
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
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data, gold = Generator(cfg).generate()
    data.to_sqlite(out / "erp.sqlite")
    gold.to_csv(out / "gold.csv", index=False, encoding="utf-8-sig")
    print(f"요청 {len(gold)}건 생성 → {out}")
    print(gold.groupby(["gold_rule"], dropna=False).size().rename("건수").to_string())
    print(f"숨은 규칙이 결정한 비율: {gold.hidden.mean():.1%}")


if __name__ == "__main__":
    main()
