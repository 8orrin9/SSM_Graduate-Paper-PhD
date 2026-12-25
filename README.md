# 맥락 축적형 HITL 판단 시스템 프로토타입

논문 3장에서 설계한 산출물의 구현물이다. 4장 시연과 5장 평가 실험을 이 코드로 실행한다.

## 구성과 논문 대응

| 파일 | 내용 | 논문 |
| --- | --- | --- |
| `hitlsim/data_gen.py` | 가상 구매 조직과 구매요청 500건 생성 | 3.2절 |
| `hitlsim/rules.py` | 명시 규정 R1~R5, 숨은 규칙 H1~H6, 정답 검토자 | 3.2.2~3.2.3절, 5장 |
| `hitlsim/ontology/procurement.ttl` | 의미 레이어 온톨로지 (OWL 2) | 3.3절 |
| `hitlsim/ontology/mapping.r2rml.ttl` | 원천 테이블과 온톨로지의 대응 (R2RML) | 3.3.3절 |
| `hitlsim/semantic_layer.py` | C1 의미 레이어: 원천 맥락(조건 A)과 의미 맥락(조건 B~E) 생성 | 3.3절 |
| `hitlsim/traces.py` | C2 판단 기록 저장소, 기록 형태 F1~F3, 검색 | 3.4절, 3.5.2절 |
| `hitlsim/engine.py` | C3 맥락 조립과 판단 엔진, 실험 조건 A~E | 3.5절 |
| `hitlsim/autonomy.py` | C4 자율성 관리자: 단계, 라우팅, Wilson 하한 승급, 강등 | 3.6절 |
| `hitlsim/simulate.py` | 조건 하나를 요청 흐름 전체에 실행, 지표 계산 | 5장 |
| `hitlsim/demo.py` | 4장 시연 사례 추출과 보고서 작성 | 4장 |

## 실행 순서

```bash
pip install -r requirements.txt
# 선택: 다국어 문장 임베딩 (없으면 TF-IDF로 자동 대체되며, 실행 보고서에 사용한 방식이 기록된다)
pip install sentence-transformers

# 1) 가상 데이터 생성 (data/erp.sqlite, data/gold.csv)
python scripts/generate_data.py

# 2) API 키 설정: .env.example을 복사해 .env를 만들고 키를 넣는다 (config.yaml의 llm.provider에 맞는 키)
cp .env.example .env               # Windows: copy .env.example .env
#    .env는 실행할 때 자동으로 읽힌다. Git에 올라가지 않도록 .gitignore에 들어 있다.

# 3) 4장 시연: 조건 E(시드 0)로 500건 전체 실행 → results/demo/demo_report.md
#    사례는 실행 기록에서 미리 정한 선정 기준(demo.py)에 따라 자동으로 골라진다
python scripts/run_demo.py

# 4) 5장 실험: 조건 A~E × 반복 3회 → results/experiment/
python scripts/run_experiment.py
python scripts/run_experiment.py --model secondary_model --out results/experiment_secondary   # 일반화 확인

# 5) 결과 요약표와 학습 곡선
python scripts/analyze.py
```

시연과 실험을 시작하기 전에 `--mock`으로 한 번 돌려 보면 설정 오류를 비용 없이 확인할 수 있다.

```bash
python scripts/run_demo.py --mock --out results/demo_mock
python -m pytest -q tests
```

## 주의

- API 키는 `.env`로만 관리하고, 코드나 config.yaml에는 적지 않는다. 결과나 코드를 공유할 때 `.env`는 빼야 한다.
- `--mock`(MockLLM)은 소프트웨어 점검용 모의 판단기다. 출력은 연구 결과가 아니며, 시연 보고서 맨 위에 경고가 붙는다.
- 숨은 규칙 H1~H6은 AI에게 어떤 형태로도 전달되지 않는다. AI가 보는 것은 명시 규정, 원천 또는 의미 맥락, 검색된 판단 기록뿐이다. 판단 기록의 `_gold_rule` 필드는 평가용이며 프롬프트에 들어가지 않는다.
- H6은 평가 전용 규칙이라 연중 마지막 약 40% 구간(8월 6일 이후)에만 등장한다.
- 반복 실행 간에는 데이터가 같고, LLM 표본 추출과 감사 표본의 난수만 다르다.
- 판단 1건당 LLM 호출은 기본 1회이며, 자율성 단계가 L2·L3이고 자동 처리 후보인 요청에서만 합의도 측정을 위해 5회가 더 늘어난다.
- 토큰 사용량은 요청별로 `*_rows.csv`의 `in_tok`, `out_tok`에 기록된다. 요청 1건의 입력은 대략 2천~5천 토큰이다.
- 그림에서 한글이 깨지면 matplotlib 한글 글꼴을 설정한다 (예: `plt.rcParams["font.family"] = "AppleGothic"` 또는 `"Malgun Gothic"`).

## 주요 설정 (config.yaml)

| 항목 | 값 | 논문 |
| --- | --- | --- |
| 요청 수, 숨은 규칙 비율 | 500건, 35% | 3.2.4절 |
| 주 실험 모델 / 일반화 확인 모델 | claude-opus-5-5 / claude-sonnet-5-5 | 3.7절 |
| 검색 top-k | 5 | 3.5.2절 |
| 평가 구간 N | 100 | 3.6.5절 |
| 승급 기준 (Wilson 하한) | L1→L2 0.88, L2→L3 0.90, L3→L4 0.93 | 3.6.5절 |
| 개입률 상한, 합의도 기준 | 10%, 5회 중 4회 | 3.6절 |
| 감사 표본, 강등 기준 | 10%, 감사 오류율 5% 초과 또는 치명 오류 1건 | 3.6.4절 |

## 결과 파일

`results/<실행>/` 아래에 조건·시드별로 다음이 저장된다.

- `*_rows.csv`: 요청별 기록 (단계, 처리 경로, AI 결정, 정답, 인용 지표, 토큰)
- `*_details.jsonl`: 요청별 AI 출력 전문 (판단 이유, 인용한 기록, 인용한 값)
- `*_traces.json`: 축적된 판단 기록
- `*_events.json`: 자율성 단계 승급·강등 기록
- `*_summary.json`, `summary_all.csv`: 요약 지표
## 디펜스 수정 실험 (revision)

심사 피드백을 반영해 추가한 실험이다. 기존 조건 A~E의 코드와 결과는 그대로이고, 아래 조건과 스크립트만 더했다.

| 실험 | 조건 | 무엇을 가리나 |
|---|---|---|
| 정적 맥락의 기여 | F = 원천 맥락 + F3 (엔티티는 `VND_CD=...` 같은 원본 코드로 연결) | E와 비교해 의미 레이어가 따로 기여한 정도 |
| 정보량과 형식 분리 | Dplus = F3와 같은 정보를 자유 서술로(F2+), 텍스트 검색 / Eminus = F3, 텍스트 검색 | D → Dplus(정보량) → Eminus(형식) → E(검색 방식) |
| 검토자 오류 | E, `--reviewer-error 0.05/0.10/0.20` (AI 오류를 놓치는 확률과 근거를 비우는 확률) | 검토가 완벽하지 않을 때의 성능 |
| hold-out | 500건의 판단 기록을 고정하고 새 요청 200건(PR-1001~, 마스터 동일)에 적용 | 처음 보는 요청에서의 효과 |

```bash
# 1) 추가 조건 (주 실험 결과를 덮어쓰지 않도록 다른 폴더에 저장)
python scripts/run_experiment.py --conditions F Dplus Eminus --out results/revision
# 2) 검토자 오류
python scripts/run_experiment.py --conditions E --repeats 1 --reviewer-error 0.05 --out results/reviewer_error/r05
python scripts/run_experiment.py --conditions E --repeats 1 --reviewer-error 0.10 --out results/reviewer_error/r10
python scripts/run_experiment.py --conditions E --repeats 1 --reviewer-error 0.20 --out results/reviewer_error/r20
# 3) hold-out (results/experiment와 results/revision의 *_traces.json을 씀)
python scripts/generate_data.py --holdout
python scripts/run_holdout.py --conditions B C D E F Dplus Eminus
```
