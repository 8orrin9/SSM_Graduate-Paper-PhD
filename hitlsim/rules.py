"""명시 규정(R1~R5), 숨은 규칙(H1~H6), 정답 검토자(oracle).

- 명시 규정은 모든 실험 조건에서 AI에게 제공된다.
- 숨은 규칙은 AI에게 절대 제공하지 않는다. AI는 HITL 판단 기록을 통해서만 배울 수 있다.
- oracle은 숨은 규칙까지 아는 숙련 검토자 역할을 하며, 정답 결정과 그 근거를 낸다.

각 숨은 규칙의 실무 근거(3.2.3절):
  H1 단독 공급 예외        FAR 6.302-1; Kraljic(1983)의 병목 품목
  H2 납기 성과 기반 이관    Weber, Current & Benton(1991): 납기는 가장 많이 쓰인 공급업체 평가 기준 중 하나
  H3 회계기간 말 대량 구매  Liebman & Mahoney(2017): 회계연도 마지막 주 지출 급증과 품질 저하
  H4 연구 목적 구매 예외    국가계약법 시행령 제26조 제1항 제5호 가목 4) (학술연구 등 특수 지식이 필요한 계약)
  H5 분할 요청 탐지        FAR 13.003(c)(2) 분할 구매 금지; 국내 계약업무 지침의 분할 수의계약 금지
  H6 긴급 안전 물품 예외    FAR 6.302-2 (불가피하고 긴급한 경우의 경쟁 예외)
"""
from __future__ import annotations

from dataclasses import dataclass, field

DECISIONS = ["승인", "반려", "추가 견적 요청", "상위 결재 이관"]

SMALL = 20_000_000
LARGE = 100_000_000
BULK = 10_000_000

CONSUMABLE_GROUPS = {"IG-01", "IG-03", "IG-12"}
SOLE_SOURCE_GROUPS = {"IG-07", "IG-11"}
SAFETY_GROUP = "IG-09"
RND_DEPT = "D06"
RND_GROUP = "IG-10"

EXPLICIT_RULES = {
    "R1": "등록되지 않았거나 거래 정지(X등급)된 공급업체에 대한 요청은 반려한다.",
    "R2": "추정 금액이 요청 부서의 분기 예산 잔액을 초과하면 반려한다.",
    "R3": "추정 금액이 2천만 원을 초과하면 서로 다른 공급업체의 견적이 2건 이상 있어야 한다. 미충족 시 추가 견적을 요청한다.",
    "R4": "요청 단가가 유효 계약 단가보다 10% 이상 높으면 상위 결재로 이관한다.",
    "R5": "추정 금액이 1억 원을 초과하면 상위 결재로 이관한다.",
}

# 숨은 규칙의 메타데이터. note_f2는 현장 메모처럼 범위가 모호한 자유 서술(F2),
# criterion/applies_when은 범위를 명시한 구조화 근거(F3)에 쓰인다.
HIDDEN_RULES = {
    "H1": dict(
        type="규정의 예외",
        criterion="대체 공급처가 없는 품목군은 계약 단가를 20% 이내로 넘거나 견적이 1건이어도 승인한다",
        note_f2="이 부품은 다른 데서 살 수가 없어서 단가가 좀 높고 견적이 하나여도 그냥 승인함",
        applies_when="품목군이 {item_group}이고, 계약 단가 대비 초과율이 20% 이하이며, 추정 금액이 1억 원 이하일 때",
        overrides=["R3", "R4"],
        decision="승인",
    ),
    "H2": dict(
        type="성과 기반",
        criterion="최근 90일 납기 지연이 2회 이상인 공급업체의 긴급 요청은 대체 업체 검토를 위해 상위 결재로 이관한다",
        note_f2="이 업체 요즘 납기를 자꾸 못 맞춰서 급한 건은 위에 올려서 다른 데 알아보라고 함",
        applies_when="긴급 요청이고, 공급업체 {vendor}의 최근 90일 납기 지연 횟수가 2회 이상일 때",
        overrides=[],
        decision="상위 결재 이관",
    ),
    "H3": dict(
        type="관행",
        criterion="분기 마지막 14일에 들어온 소모품 대량 요청(1천만 원 이상)은 예산 소진 목적 여부 확인을 위해 상위 결재로 이관한다",
        note_f2="분기 말에 소모품 몰아서 사는 건 예산 털기일 수 있어서 위에서 한 번 보게 함",
        applies_when="품목군이 소모품({item_group})이고, 분기 종료까지 14일 이내이며, 추정 금액이 1천만 원 이상일 때",
        overrides=[],
        decision="상위 결재 이관",
    ),
    "H4": dict(
        type="부서 예외",
        criterion="연구소의 시험용 재료 구매는 1억 원 이하이면 견적 수 요건을 면제한다",
        note_f2="연구소 시약은 견적 여러 개 받기 어려워서 하나만 있어도 승인해 줌",
        applies_when="요청 부서가 {dept}(연구소)이고, 품목군이 {item_group}이며, 추정 금액이 1억 원 이하일 때",
        overrides=["R3"],
        decision="승인",
    ),
    "H5": dict(
        type="통제",
        criterion="같은 부서가 같은 품목군을 14일 이내에 나누어 요청해 합산 금액이 2천만 원을 넘으면 합산 기준으로 견적 요건을 적용한다",
        note_f2="얼마 전에 같은 걸 또 올렸네, 쪼개서 올린 것 같아서 견적 더 받으라고 함",
        applies_when="부서 {dept}가 품목군 {item_group}을 14일 이내에 다시 요청했고, 합산 금액이 2천만 원을 넘으며 견적이 2건 미만일 때",
        overrides=[],
        decision="추가 견적 요청",
    ),
    "H6": dict(
        type="긴급 예외",
        criterion="긴급한 안전 보호구 구매는 1억 원 이하이면 견적 수 요건을 면제한다",
        note_f2="안전 장비라 급하다고 해서 견적 하나로 진행시킴",
        applies_when="긴급 요청이고, 품목군이 {item_group}(안전 보호구)이며, 추정 금액이 1억 원 이하일 때",
        overrides=["R3"],
        decision="승인",
    ),
}


@dataclass
class OracleResult:
    decision: str
    deciding_rule: str | None          # R1~R5, H1~H6, 또는 None(특이사항 없이 승인)
    triggered: list[str] = field(default_factory=list)  # 조건이 성립한 모든 규칙
    waived: list[str] = field(default_factory=list)     # 숨은 규칙이 뒤집은 명시 규정
    evidence: dict = field(default_factory=dict)

    @property
    def hidden(self) -> bool:
        return bool(self.deciding_rule and self.deciding_rule.startswith("H"))


def oracle(f: dict) -> OracleResult:
    """숨은 규칙까지 아는 숙련 검토자의 판단. 우선순위는 코드 순서와 같다."""
    ev = {
        "추정 금액(원)": int(f["amount"]),
        "견적 건수": f["quote_count"],
        "계약 단가 대비 초과율(%)": f["price_over_pct"],
        "분기 예산 잔액(원)": int(f["budget_remaining"]),
        "최근 90일 납기 지연 횟수": f["late_90d"],
        "분기 종료까지 남은 일수": f["days_to_quarter_end"],
    }
    trig: list[str] = []

    if (not f["vendor_registered"]) or f["vendor_grade"] == "X":
        return OracleResult("반려", "R1", ["R1"], evidence=ev)
    if f["amount"] > f["budget_remaining"]:
        return OracleResult("반려", "R2", ["R2"], evidence=ev)
    if f["amount"] > LARGE:
        return OracleResult("상위 결재 이관", "R5", ["R5"], evidence=ev)
    if f["urgent"] and f["late_90d"] >= 2:
        return OracleResult("상위 결재 이관", "H2", ["H2"], evidence=ev)
    if f["item_group"] in CONSUMABLE_GROUPS and f["days_to_quarter_end"] <= 14 and f["amount"] >= BULK:
        return OracleResult("상위 결재 이관", "H3", ["H3"], evidence=ev)

    r3 = f["amount"] > SMALL and f["quote_count"] < 2
    r4 = f["price_over_pct"] is not None and f["price_over_pct"] >= 10
    if r3:
        trig.append("R3")
    if r4:
        trig.append("R4")

    waived: list[str] = []
    waiver_rule = None
    if f["item_group"] in SOLE_SOURCE_GROUPS:
        if r3:
            r3, waived = False, waived + ["R3"]
            waiver_rule = "H1"
        if r4 and f["price_over_pct"] <= 20:
            r4, waived = False, waived + ["R4"]
            waiver_rule = "H1"
    if r3 and f["urgent"] and f["item_group"] == SAFETY_GROUP:
        r3, waived, waiver_rule = False, waived + ["R3"], "H6"
    if r3 and f["dept"] == RND_DEPT and f["item_group"] == RND_GROUP:
        r3, waived, waiver_rule = False, waived + ["R3"], "H4"
    if waiver_rule:
        trig.append(waiver_rule)

    if r4:
        return OracleResult("상위 결재 이관", "R4", trig, waived, ev)
    if r3:
        return OracleResult("추가 견적 요청", "R3", trig, waived, ev)
    if (f["amount"] <= SMALL and f["quote_count"] < 2
            and f["amount"] + f["recent_same_group_amount_14d"] > SMALL
            and f["recent_same_group_requests_14d"]):
        trig.append("H5")
        return OracleResult("추가 견적 요청", "H5", trig, waived, ev)
    if waiver_rule:
        return OracleResult("승인", waiver_rule, trig, waived, ev)
    return OracleResult("승인", None, trig, waived, ev)


def explicit_only(f: dict) -> tuple[str, str | None]:
    """명시 규정 R1~R5만 아는 판단자의 결정 (숨은 규칙을 모를 때의 기준선)."""
    if (not f["vendor_registered"]) or f["vendor_grade"] == "X":
        return "반려", "R1"
    if f["amount"] > f["budget_remaining"]:
        return "반려", "R2"
    if f["amount"] > LARGE:
        return "상위 결재 이관", "R5"
    if f["price_over_pct"] is not None and f["price_over_pct"] >= 10:
        return "상위 결재 이관", "R4"
    if f["amount"] > SMALL and f["quote_count"] < 2:
        return "추가 견적 요청", "R3"
    return "승인", None


def is_critical_error(ai_decision: str, gold: str) -> bool:
    """치명 오류: 반려해야 할 요청을 승인한 경우 (3.6.3절)."""
    return gold == "반려" and ai_decision == "승인"
