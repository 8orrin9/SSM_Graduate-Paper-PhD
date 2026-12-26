import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hitlsim.autonomy import AutonomyManager, Outcome, wilson_lower  # noqa: E402
from hitlsim.config import load_config  # noqa: E402
from hitlsim.data_gen import Generator  # noqa: E402
from hitlsim.engine import parse  # noqa: E402
from hitlsim.llm import MockLLM  # noqa: E402
from hitlsim.rules import oracle  # noqa: E402
from hitlsim.semantic_layer import Ontology  # noqa: E402
from hitlsim.simulate import run_condition, value_accuracy  # noqa: E402


@pytest.fixture(scope="module")
def small():
    cfg = load_config()
    cfg["data"]["n_requests"] = 120
    cfg["llm"]["provider"] = "mock"
    cfg["retrieval"]["embedding"] = "tfidf"
    data, gold = Generator(cfg).generate()
    return cfg, data, gold


def test_gold_matches_oracle(small):
    _, data, gold = small
    for _, g in gold.iterrows():
        r = oracle(data.facts(g.PR_NO))
        assert r.decision == g.gold_decision
        assert (r.deciding_rule or None) == (None if pd.isna(g.gold_rule) else g.gold_rule)


def test_hidden_share_and_holdout(small):
    _, _, gold = small
    assert 0.25 <= gold.hidden.mean() <= 0.45
    h6 = gold[gold.gold_rule == "H6"]
    assert (h6.req_date >= "2026-08-06").all()


def test_ontology_loads():
    o = Ontology()
    assert set(o.rules) == {"R1", "R2", "R3", "R4", "R5"}
    assert o.mapping["PR_HDR"]["columns"]["URG_FLG"] == "긴급 요청 여부"
    assert o.codes["공급업체 등급"]["X"].startswith("X")


def test_wilson():
    assert wilson_lower(50, 50) == pytest.approx(0.9287, abs=1e-3)
    assert wilson_lower(0, 0) == 0.0


def test_promotion_and_demotion():
    cfg = load_config()
    cfg["autonomy"]["window"] = 10
    am = AutonomyManager(cfg, seed=0)
    for i in range(10):
        am.record(Outcome(True, False, "review"), i)
    # Wilson 하한(10/10) ≈ 0.72 < 0.90 이므로 승급하지 않는다
    assert am.level == "L1"
    cfg["autonomy"]["accuracy_lower_bound"]["L1"] = 0.7
    am = AutonomyManager(cfg, seed=0)
    for i in range(10):
        am.record(Outcome(True, False, "review"), i)
    assert am.level == "L2"
    am.record(Outcome(False, False, "audit"), 11)
    assert am.level == "L1"


def test_parse():
    assert parse('{"decision": "승인"}')["decision"] == "승인"
    assert parse('앞말 {"decision": "추가견적요청"} 뒷말')["decision"] == "추가 견적 요청"
    assert parse("형식 없음") is None


def test_value_accuracy():
    f = {"quote_count": 2, "price_over_pct": 12.5, "amount": 3e7, "budget_remaining": 1e8, "late_90d": 0}
    assert value_accuracy({"견적 건수": 2, "계약 단가 대비 초과율(%)": "12.5%"}, f) == (2, 2)
    assert value_accuracy({"추정 금액": "29,000,000원"}, f) == (0, 1)


def test_pipeline_mock_runs(small):
    cfg, data, _ = small
    for c in "ACE":
        r = run_condition(data, cfg, MockLLM(0), c, seed=0, verbose=False)
        assert len(r["rows"]) == 120
        assert r["is_mock"]
    assert r["traces"] and "_gold_rule" not in r["traces"][0]


def test_revision_conditions_mock_runs(small):
    """revision 조건(F, Dplus, Eminus)과 검토자 오류가 돌아가고, 기록 형태와 검색 방식이 의도대로인지."""
    cfg, data, _ = small
    r = run_condition(data, cfg, MockLLM(0), "F", seed=0, verbose=False)
    assert r["store"].fmt == "F3" and r["store"].entity_filter
    assert any(e.startswith(("VND_CD=", "ITM_GRP_CD=", "DEPT_CD=")) for t in r["store"].traces for e in t.entities)
    r = run_condition(data, cfg, MockLLM(0), "Dplus", seed=0, verbose=False)
    t = next(t for t in r["store"].traces if t._gold_rule and t._gold_rule.startswith("H"))
    assert t.note and t.criterion is None and not t.entities and "적용한다" in t.note
    r = run_condition(data, cfg, MockLLM(0), "Eminus", seed=0, verbose=False)
    assert r["store"].fmt == "F3" and not r["store"].entity_filter
    c2 = {**cfg, "reviewer": {"rationale_omission_rate": 0.2, "decision_miss_rate": 0.2}}
    r = run_condition(data, c2, MockLLM(0), "E", seed=0, verbose=False)
    assert r["rows"].reviewer_missed.any()
    assert (r["rows"][r["rows"].reviewer_missed].undetected_error).all()


def test_holdout_masters_same():
    cfg = load_config()
    cfg["data"]["n_requests"] = 60
    main, _ = Generator(cfg).generate()
    ho, gold = Generator(cfg, request_seed=2027, pr_start=1001).generate()
    for t in ["VND_MST", "ITM_MST", "CTR_PRC", "PO_HIST", "BDG"]:
        assert main.t(t).equals(ho.t(t))
    assert gold.PR_NO.iloc[0] == "PR-1001"


def test_holdout_batch_roundtrip(small, tmp_path):
    """배치 입력 줄을 만들고, 가짜 배치 결과를 행으로 되돌린다 (API 호출 없음)."""
    import importlib.util
    import json
    spec = importlib.util.spec_from_file_location("rh", Path(__file__).resolve().parent.parent / "scripts" / "run_holdout.py")
    rh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rh)
    cfg, data, _ = small
    ids = data.request_ids()[:6]
    jobs = [("B", 0, pr, None) for pr in ids]
    lines, meta = rh.build_batch_lines(jobs, cfg, data)
    first = json.loads(lines[0])
    assert first["url"] == "/v1/chat/completions" and first["custom_id"] == f"B|0|{ids[0]}"
    assert "max_completion_tokens" in first["body"] and "temperature" not in first["body"]
    results = {}
    for ln in lines[:5]:   # 마지막 1건은 결과 없음 → retry
        cid = json.loads(ln)["custom_id"]
        content = json.dumps({"decision": "승인", "rationale": "x", "applied_rules": [], "cited_traces": []}, ensure_ascii=False)
        results[cid] = {"custom_id": cid, "response": {"body": {"choices": [{"message": {"content": content}}],
                                                               "usage": {"prompt_tokens": 10, "completion_tokens": 2}}}}
    rows, retry = rh.rows_from_output(jobs, data, meta, results)
    assert len(rows) == 5 and len(retry) == 1
