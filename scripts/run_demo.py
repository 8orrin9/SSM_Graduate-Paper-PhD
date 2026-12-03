"""4장 시연 실행: python scripts/run_demo.py [--limit 500] [--seed 0] [--mock]

실행 전에 scripts/generate_data.py로 데이터를 만들고, API 키를 환경 변수로 넣는다.
  export ANTHROPIC_API_KEY=...   (config.yaml의 provider가 anthropic일 때)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hitlsim.config import ROOT, load_config  # noqa: E402
from hitlsim.demo import run_demo  # noqa: E402
from hitlsim.llm import make_llm  # noqa: E402
from hitlsim.store import ErpData  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--data", default=str(ROOT / "data" / "erp.sqlite"))
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "results" / "demo"))
    ap.add_argument("--mock", action="store_true", help="모의 판단기로 실행 (소프트웨어 점검용)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.mock:
        cfg["llm"]["provider"] = "mock"
    llm = make_llm(cfg, seed=args.seed)
    data = ErpData.from_sqlite(args.data)
    path = run_demo(data, cfg, llm, args.limit, args.out, seed=args.seed)
    print(f"시연 보고서: {path}")


if __name__ == "__main__":
    main()
