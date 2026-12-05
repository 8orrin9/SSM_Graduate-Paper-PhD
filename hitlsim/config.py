from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
PKG = Path(__file__).resolve().parent


def load_dotenv(path: str | os.PathLike | None = None) -> None:
    """프로젝트 폴더의 .env 파일을 읽어 환경 변수로 등록한다.

    형식: 한 줄에 KEY=VALUE. #으로 시작하는 줄은 주석. 값의 앞뒤 따옴표는 지운다.
    이미 환경 변수에 같은 이름이 있으면 그 값을 우선한다.
    """
    p = Path(path) if path else ROOT / ".env"
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
            val = val[1:-1]
        os.environ.setdefault(key, val)


def load_config(path: str | os.PathLike | None = None) -> dict:
    load_dotenv()
    p = Path(path) if path else ROOT / "config.yaml"
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)