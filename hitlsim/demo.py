"""4장 시연용 실행과 보고서 생성.

조건 E(의미 레이어 + 구조화 판단 근거)로 구매요청 흐름을 실행하고,
4.2절의 선정 기준에 따라 사례를 실행 기록에서 자동으로 골라 demo_report.md로 정리한다.
  사례 1: 명시 규정이 결정했고 사람이 검토한 첫 요청
  사례 2: 숨은 규칙이 결정했는데 AI가 틀려 검토자가 수정한 첫 요청
  사례 3: 사례 2와 같은 숨은 규칙의 이후 요청 중, 검색된 기록을 인용해 맞힌 첫 요청
  사례 4: 첫 자율성 단계 전환 (없으면 그 사실과 구간별 정확도)
보고서의 모든 출력은 실제 실행 결과에서 그대로 가져온다.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from .engine import Engine
from .llm import BaseLLM
from .rules import HIDDEN_RULES
from .semantic_layer import SemanticLayer
from .simulate import run_condition
from .store import ErpData


def _code(s: str, lang: str = "") -> str:
    return f"```{lang}\n{s}\n```"


def run_demo(data: ErpData, cfg: dict, llm: BaseLLM, limit: int, out_dir: str | Path, seed: int = 0) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_condition(data, cfg, llm, "E", seed=seed, limit=limit, out_dir=out_dir)
    df = res["rows"]
    traces = {t["trace_id"]: t for t in res["traces"]}
    details = [json.loads(x) for x in open(out_dir / f"E_s{seed}_details.jsonl", encoding="utf-8")]
    det = {d["PR_NO"]: d for d in details}
    sem = SemanticLayer(data)
    eng = Engine(llm, sem, cfg)

    L = []
    if llm.is_mock:
        L.append("> **주의: 모의 판단기(MockLLM) 출력이다. 소프트웨어 점검용이며 논문에 쓰면 안 된다.**\n")
    L.append("# 4장 시연 실행 보고서\n")
    L.append(f"- 실행 시각: {datetime.now().isoformat(timespec='seconds')}")
    L.append(f"- 모델: {llm.name}")
    L.append(f"- 실험 조건: E (명시 규정 + 의미 레이어 + 구조화 판단 근거 F3)")
    L.append(f"- 처리한 구매요청: {len(df)}건 (전체 {len(data.request_ids())}건), 난수 시드 {seed}")
    L.append(f"- 검색 방식: {res['store'].emb.kind}, top-k {cfg['retrieval']['top_k']}")
    if getattr(llm, "temperature_ignored", False):
        L.append("- 주의: 이 모델은 temperature 설정을 지원하지 않아 기본값으로 생성했다 (결정 생성 온도 0 설정이 적용되지 않음)")
    L.append("")

    # 사례 1: 명시 규정 건 (DO1)
    c1 = df[(df.gold_rule.fillna("").str.startswith("R")) & (df.route == "review")]
    L.append("## 사례 1. 명시 규정만으로 결정되는 요청 (DO1)\n")
    if c1.empty:
        L.append("해당 사례 없음.\n")
    else:
        pr = c1.iloc[0].PR_NO
        d = det[pr]
        L.append(f"요청 {pr}, 정답 결정 `{d['gold_decision']}` (규정 {d['gold_rule']}).\n")
        L.append("원천 맥락(조건 A에서 AI가 받는 형태):")
        L.append(_code(sem.raw_context(pr)))
        L.append("의미 맥락(조건 B~E에서 AI가 받는 형태):")
        L.append(_code(sem.semantic_context(pr)))
        L.append("조건 E에서의 AI 출력:")
        L.append(_code(json.dumps({k: d[k] for k in ["ai_decision", "rationale", "applied_rules", "cited_values"]},
                                  ensure_ascii=False, indent=1), "json"))
        pa = eng.propose(pr, "A", None, need_agreement=False)
        L.append("비교: 같은 요청을 조건 A(원천 맥락)로 판단한 출력:")
        L.append(_code(json.dumps({"decision": pa.decision, "rationale": pa.rationale, "applied_rules": pa.applied_rules,
                                   "cited_values": pa.cited_values}, ensure_ascii=False, indent=1), "json"))

    # 사례 2: 숨은 규칙 첫 등장, 검토자 수정, F3 기록 (DO2)
    L.append("## 사례 2. 숨은 규칙이 처음 등장하는 요청 (DO2)\n")
    c2 = df[(df.hidden) & (~df.correct) & (df.trace_id.notna())]
    rule = None
    if c2.empty:
        L.append("해당 사례 없음.\n")
    else:
        row = c2.iloc[0]
        rule = row.gold_rule
        d = det[row.PR_NO]
        L.append(f"요청 {row.PR_NO}: AI 제안 `{row.ai_decision}`, 정답 `{row.gold_decision}`. "
                 f"결정을 이끈 숨은 규칙은 {rule}({HIDDEN_RULES[rule]['type']})이며 AI에게 주어지지 않았다.\n")
        L.append("AI 출력:")
        L.append(_code(json.dumps({k: d[k] for k in ["ai_decision", "rationale", "applied_rules", "cited_traces"]},
                                  ensure_ascii=False, indent=1), "json"))
        L.append(f"검토자가 수정하며 남긴 판단 기록 {row.trace_id}(F3):")
        L.append(_code(json.dumps(traces[row.trace_id], ensure_ascii=False, indent=1), "json"))

    # 사례 3: 같은 규칙의 재등장, 검색·재사용·인용 (DO3, DO4)
    L.append("## 사례 3. 비슷한 요청의 재등장 (DO3, DO4)\n")
    c3 = df[(df.hidden) & (df.correct) & (df.faithful == True)]  # noqa: E712
    if rule is not None:
        same = c3[c3.gold_rule == rule]
        c3 = same if not same.empty else c3
    if c3.empty:
        L.append("이번 실행 범위에서 검색된 기록을 인용해 숨은 규칙 건을 맞힌 사례가 없다.\n")
    else:
        row = c3.iloc[0]
        d = det[row.PR_NO]
        L.append(f"요청 {row.PR_NO} (숨은 규칙 {row.gold_rule}): AI 제안 `{row.ai_decision}` = 정답. "
                 f"검색된 기록 {d['retrieved']}, 인용한 기록 {d['cited_traces']}.\n")
        L.append("AI 출력:")
        L.append(_code(json.dumps({k: d[k] for k in ["ai_decision", "rationale", "applied_rules", "cited_traces", "cited_values"]},
                                  ensure_ascii=False, indent=1), "json"))
        for c in d["cited_traces"]:
            if c in traces:
                L.append(f"인용된 기록 {c}:")
                L.append(_code(json.dumps(traces[c], ensure_ascii=False, indent=1), "json"))

    # 사례 4: 자율성 단계 전환 (DO5)
    L.append("## 사례 4. 자율성 단계 전환 (DO5)\n")
    if res["events"]:
        for e in res["events"]:
            L.append(f"- {e['step']}번째 요청 처리 후 {e['kind']}: {e['from_level']} → {e['to_level']} "
                     f"(평가 구간 {e['n']}건, 정확도 {e['accuracy']:.3f}, Wilson 하한 {e['wilson_lower']:.3f}, "
                     f"개입률 {e['intervention_rate']:.3f}, 치명 오류 {e['critical']}건)")
        L.append("")
    else:
        L.append(f"이번 실행({len(df)}건)에서는 승급 조건을 충족하지 못해 L1에 머물렀다. "
                 f"50건 단위 정확도: {res['summary']['accuracy_by_50']}\n")

    s = res["summary"]
    L.append("## 실행 요약\n")
    L.append("| 지표 | 값 |\n| --- | --- |")
    for k in ["accuracy", "accuracy_explicit", "accuracy_hidden", "accuracy_by_50", "intervention_rate", "auto_share",
              "undetected_errors", "critical_errors", "final_level", "cite_validity", "rule_cite_accuracy",
              "faithfulness_hidden", "value_accuracy", "tokens_in", "tokens_out", "parse_errors"]:
        L.append(f"| {k} | {s[k]} |")
    path = out_dir / "demo_report.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path