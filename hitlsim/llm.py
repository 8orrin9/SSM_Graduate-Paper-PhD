"""LLM 클라이언트. Anthropic, OpenAI, 그리고 소프트웨어 점검용 Mock.

API 키는 환경 변수로 넣는다: ANTHROPIC_API_KEY 또는 OPENAI_API_KEY.
MockLLM은 파이프라인이 끝까지 돌아가는지 확인하는 용도이며, 그 출력은 연구 결과가 아니다.
"""
from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass

from .rules import DECISIONS, explicit_only, oracle


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0


class BaseLLM:
    name = "base"
    is_mock = False

    def complete(self, system: str, user: str, temperature: float, max_tokens: int, meta: dict | None = None) -> tuple[str, Usage]:
        raise NotImplementedError


class AnthropicLLM(BaseLLM):
    def __init__(self, model: str):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = model
        self.name = f"anthropic:{model}"

    def complete(self, system, user, temperature, max_tokens, meta=None):
        for attempt in range(5):
            try:
                r = self.client.messages.create(model=self.model, max_tokens=max_tokens, temperature=temperature,
                                                system=system, messages=[{"role": "user", "content": user}])
                text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
                return text, Usage(r.usage.input_tokens, r.usage.output_tokens)
            except Exception:  # 일시적 오류는 지수 백오프로 재시도
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)


class OpenAILLM(BaseLLM):
    def __init__(self, model: str):
        from openai import OpenAI
        self.client = OpenAI()
        self.model = model
        self.name = f"openai:{model}"

    # 일부 최신 모델(추론형)은 temperature를 바꿀 수 없고 max_tokens 대신 max_completion_tokens를 쓴다.
    # 그런 모델이면 자동으로 맞추고, temperature_ignored=True를 실행 보고서에 남긴다.
    supports_temperature = True
    token_param = "max_completion_tokens"
    temperature_ignored = False

    def complete(self, system, user, temperature, max_tokens, meta=None):
        import openai
        budget = max_tokens
        for attempt in range(8):
            kwargs = dict(model=self.model,
                          messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
            kwargs[self.token_param] = budget
            if self.supports_temperature:
                kwargs["temperature"] = temperature
            try:
                r = self.client.chat.completions.create(**kwargs)
            except openai.BadRequestError as e:
                msg = str(e)
                if "temperature" in msg and self.supports_temperature:
                    self.supports_temperature = False
                    self.temperature_ignored = True
                    continue
                if self.token_param in msg and self.token_param == "max_completion_tokens":
                    self.token_param = "max_tokens"
                    continue
                raise
            except (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError):
                time.sleep(min(60, 2 ** attempt))
                continue
            choice = r.choices[0]
            text = choice.message.content or ""
            if not text and choice.finish_reason == "length" and budget < max_tokens * 8:
                budget *= 2   # 추론에 토큰을 다 써서 답이 비면 예산을 늘려 다시 요청
                continue
            u = r.usage
            return text, Usage(u.prompt_tokens, u.completion_tokens)
        raise RuntimeError("OpenAI 호출이 반복해서 실패했습니다")


class MockLLM(BaseLLM):
    """점검용 모의 판단기. 실제 LLM이 아니며, 결과를 논문에 쓰면 안 된다.

    명시 규정은 facts로 계산하고(조건 A는 오류율을 높게), 검색된 '수정' 기록이 현재 요청에도
    성립하는 규칙에서 나왔으면 기록 형태별 확률로 그 결정을 따른다.
    """
    name = "mock"
    is_mock = True
    ADOPT = {"F1": 0.35, "F2": 0.6, "F2+": 0.8, "F3": 0.9}
    WRONG_ADOPT = {"F1": 0.2, "F2": 0.1, "F2+": 0.05, "F3": 0.03}

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def complete(self, system, user, temperature, max_tokens, meta=None):
        meta = meta or {}
        f = meta["facts"]
        cond = meta["condition"]
        traces = meta.get("traces", [])
        fmt = meta.get("fmt")
        g = oracle(f)
        explicit, _ = explicit_only(f)   # 숨은 규칙을 모르는 판단
        noise = 0.15 if cond in ("A", "F") else 0.04
        decision = explicit if self.rng.random() > noise else self.rng.choice(DECISIONS)
        cited = []
        for t in traces:
            if t.review_type != "수정":
                continue
            applies = t._gold_rule == g.deciding_rule and g.hidden
            p = self.ADOPT[fmt] if applies else self.WRONG_ADOPT[fmt]
            if self.rng.random() < p:
                decision = t.final_decision
                cited.append(t.trace_id)
                break
        if temperature > 0 and self.rng.random() < 0.08:
            decision = self.rng.choice(DECISIONS)
        applied = [r for r in g.triggered if r.startswith("R")]
        out = {"decision": decision, "rationale": "모의 판단기 출력", "applied_rules": applied,
               "cited_traces": cited, "cited_values": {"견적 건수": f["quote_count"]}}
        text = json.dumps(out, ensure_ascii=False)
        return text, Usage(len(system + user) // 2, len(text) // 2)


def make_llm(cfg: dict, which: str = "model", seed: int = 0) -> BaseLLM:
    p = cfg["llm"]["provider"]
    if p == "mock":
        return MockLLM(seed)
    model = cfg["llm"][which]
    if p == "anthropic":
        return AnthropicLLM(model)
    if p == "openai":
        return OpenAILLM(model)
    raise ValueError(p)