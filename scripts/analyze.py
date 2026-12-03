"""실험 결과 요약표와 학습 곡선 그림: python scripts/analyze.py [--dir results/experiment]"""
import argparse
import glob
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hitlsim.config import ROOT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "results" / "experiment"))
    ap.add_argument("--bin", type=int, default=50)
    args = ap.parse_args()
    d = Path(args.dir)
    rows = pd.concat([pd.read_csv(p) for p in glob.glob(str(d / "*_rows.csv"))], ignore_index=True)
    rows["bin"] = (rows.step - 1) // args.bin
    curve = rows.groupby(["condition", "seed", "bin"]).correct.mean().reset_index()
    agg = curve.groupby(["condition", "bin"]).correct.agg(["mean", "std", "count"]).reset_index()
    agg.to_csv(d / "learning_curve.csv", index=False, encoding="utf-8-sig")

    table = rows.groupby(["condition", "seed"]).apply(lambda g: pd.Series({
        "정확도": g.correct.mean(),
        "명시 규정 건 정확도": g[~g.hidden].correct.mean(),
        "숨은 규칙 건 정확도": g[g.hidden].correct.mean(),
        "개입률": (~g[g.route == "review"].correct).mean(),
        "자동 처리 비율": (g.route == "auto").mean(),
        "미탐지 오류": g.undetected_error.sum(),
    }), include_groups=False).groupby("condition").agg(["mean", "std"])
    table.to_csv(d / "condition_table.csv", encoding="utf-8-sig")
    print(table.round(3).to_string())

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        for c, g in agg.groupby("condition"):
            x = (g["bin"] + 1) * args.bin
            ax.errorbar(x, g["mean"], yerr=g["std"].fillna(0), marker="o", capsize=3, label=f"조건 {c}")
        ax.set_xlabel("누적 구매요청 수")
        ax.set_ylabel(f"{args.bin}건 구간 정확도")
        ax.set_ylim(0, 1)
        ax.legend()
        fig.tight_layout()
        fig.savefig(d / "learning_curve.png", dpi=200)
        print(f"그림: {d / 'learning_curve.png'}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
