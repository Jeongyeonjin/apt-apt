# 꼬리 이야기 재정리 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 꼬리를 고정 α(상위 5%) + 자치구 혼합 + 강남·서초 안 최상위로 설명하는 분석 스크립트·그림을 만들고 README 분포 부분을 그 구조로 다시 쓴다.

**Architecture:** `analysis/tail_story.py` 하나에 계산 함수(테스트 대상)와 `main`(CSV·그림 A~E)을 둔다. matplotlib은 그림 함수 안에서만 import(CI에 없음). README는 '몸통과 꼬리'·'분포 분석' 두 절을 '분포 모양' 한 절로 바꾸고, power-law 검정 기록은 '선행연구 가설 검정' 절로 모은다.

**Tech Stack:** Python, numpy, pandas, scipy, matplotlib, pytest

**Spec:** `docs/superpowers/specs/2026-12-10-tail-story-design.md`

## Global Constraints

- 연도 2011~2025 (2026 제외). 데이터는 `three_markets.yearly_complexes(complex_month.csv)`, 구 이름은 `apt_pipeline.config.SEOUL_GU`
- α = 1 + n / Σ ln(x/x_min), x_min = 상위 5% 지점. 부트스트랩 2,000회, 95% 신뢰구간, 시드 0
- 꼬리 초과분 = 상위 0.3% 실제 ÷ log-normal 하나(log 평균·표준편차, ddof=1)의 같은 분위 − 1
- 자치구 혼합 = 구마다 log-normal(μ, σ, ddof=1), 단지 수 비율 가중합. 단지 5개 미만 구는 뺀다
- 그림 제목 짧게("꼬리 기울기 α" 식), 설명은 축 이름·캡션. 캡션에 "시점 표시일 뿐 원인을 뜻하지 않음"
- 대책선: README '대책 전후' 10개, 실제 날짜(대책 발표일, 토허제 발효일), 연 값은 그해 가운데(7/1), 9·13만 빨간 굵은 파선, 세로 글자로 짧은 내용
- 정책은 시점 비교까지만. 인과 표현 금지
- README 말투: 급하게 쓴 회사원 말투, 매끈한 문장·과장 금지
- `.env`, `paper/`, `analysis/kim2017_null_check*`, `analysis/kim2017_replication/bootstrap_2015.*`, `r_example_2018.csv`는 커밋 금지
- 푸시는 사용자 확인 후

## Review Focus

- 2026년이 12개월 다 차면 `yearly_complexes`가 2026을 넣는다 → 표·그림에 2026이 들어가면 안 됨 (Task 1 `test_load_years_drops_2026`)
- 단지 1~4개뿐인 구(σ=0/NaN)가 혼합에 들어가면 0으로 나누기 → 빼야 함 (Task 1 `test_gu_params_skips_tiny_gu`)
- `hybrid_quantile`에 모든 구를 실제로 넘기면 경험 분위와 같아야 함 (Task 1 `test_hybrid_all_real_equals_empirical`)
- 추적 단지가 어떤 해에 거래가 없으면 그해는 NaN, 죽으면 안 됨 (Task 1 `test_cohort_index_missing_year`)
- 꼬리 표본이 2개 미만이면 α가 의미 없음 → ValueError (Task 1 `test_hill_alpha_too_few`)

---

### Task 1: 계산 함수

**Files:**
- Create: `analysis/tail_story.py`
- Test: `tests/test_tail_story.py` (맨 위 `sys.path.insert(0, <repo>/analysis)` 후 `import tail_story as ts`, test_llm_eval.py와 같은 방식)

**Interfaces:**
- Produces:
  - `load_years(csv: str, last: int = 2025) -> pd.DataFrame` — yearly_complexes 결과 + `gu` 열, `year <= last`
  - `_drop_after(y: pd.DataFrame, last: int) -> pd.DataFrame` (load_years 내부, 테스트용으로 분리)
  - `hill_alpha(x: np.ndarray, q: float = 0.05) -> float`
  - `boot_alpha(x: np.ndarray, q: float = 0.05, reps: int = 2000, seed: int = 0) -> np.ndarray`
  - `lognormal_excess(x: np.ndarray, p: float = 0.997) -> float`
  - `gu_params(df: pd.DataFrame) -> pd.DataFrame` (index gu, 열 mu, sd, n, w)
  - `mixture_quantile(params: pd.DataFrame, p: float) -> float` (가격 단위)
  - `hybrid_quantile(df: pd.DataFrame, keep_real: list, p: float = 0.997) -> float`
  - `cutoff_alphas(x: np.ndarray, cuts=(0.30, 0.20, 0.10, 0.05, 0.02)) -> dict`
  - `cohort_index(df_all: pd.DataFrame, base_year: int, q: float = 0.97, gus=("강남구", "서초구")) -> pd.DataFrame` (index year, 열 top, mid, top_n, mid_n; base_year=100, mid = 40~60% 단지)

- [ ] **Step 1: 실패하는 테스트 작성** (합성 데이터, `rng = np.random.default_rng(1)`)
  - `test_hill_alpha_pareto`: Pareto(밀도 α=4) 20만 개 → `abs(hill_alpha(x) - 4) < 0.2`
  - `test_hill_alpha_too_few`: `hill_alpha(np.arange(1, 11.0), q=0.05)` → `pytest.raises(ValueError)`
  - `test_cutoff_alphas_pareto_flat`: 같은 Pareto → `max - min < 0.3`
  - `test_cutoff_alphas_lognormal_rises`: log-normal(σ=0.4) 20만 개 → 30%부터 2%까지 단조 증가
  - `test_lognormal_excess_zero`: log-normal 20만 개 → `abs(lognormal_excess(x)) < 0.03`
  - `test_mixture_quantile_matches_sample`: 두 구 (μ 7, σ .3, n 6000) + (μ 8, σ .4, n 4000) 표본 → `gu_params` → `mixture_quantile(p=.99)`가 `np.quantile`과 ±1%
  - `test_gu_params_skips_tiny_gu`: 위 + 단지 3개 구 → 결과 index에 없음, `w` 합 1
  - `test_hybrid_none_real_equals_mixture`: `hybrid_quantile(df, [])` == `mixture_quantile(gu_params(df), .997)` (rel 1e-6)
  - `test_hybrid_all_real_equals_empirical`: 모든 구를 keep_real → `np.quantile(df.ppp, .997)`과 ±0.5%
  - `test_cohort_index_missing_year`: 강남구 가짜 단지 100개 2017·2018·2020년만, 2019 없음 → `out.loc[2017, "top"] == 100`, `np.isnan(out.loc[2019, "top"])` 또는 2019 행 없음
  - `test_load_years_drops_2026`: year 2025·2026 섞인 DataFrame → `_drop_after(df, 2025).year.max() == 2025`

- [ ] **Step 2: 실패 확인**
  Run: `PYTHONPATH=src:<scratchpad>/testlib python -m pytest -q tests/test_tail_story.py`
  Expected: FAIL (`ModuleNotFoundError: tail_story`)

- [ ] **Step 3: `analysis/tail_story.py` 함수 구현**
  - `mixture_quantile`: log 단위에서 `brentq(Σ w·sf((t-μ)/σ) - (1-p), lo, hi)` (lo/hi = min μ − 10·max σ, max μ + 10·max σ), `exp` 해서 반환
  - `hybrid_quantile`: keep_real 구는 실제 단지 수(≥ 가격)로, 나머지는 `n·sf`로 세서 전체 N으로 나눈 꼬리 비율이 1−p가 되는 t를 brentq
  - `hill_alpha`: 꼬리 단지 < 2개면 ValueError
  - 모듈 docstring: 입력·실행법·지표 정의 (기존 analysis 스크립트 형식)

- [ ] **Step 4: 통과 확인** — 같은 명령, Expected: 11 passed

### Task 2: main — CSV와 그림 A~E

**Files:**
- Modify: `analysis/tail_story.py` (`yearly_table`, 그림 함수 5개, `main`)
- Modify: `analysis/body_tail_plot.py` — `docs/tail_ratio_trend.png` 그리는 부분 삭제
- Delete: `docs/tail_ratio_trend.png`
- Create (출력): `analysis/tail_story/{yearly,composition,drop_gangnam_seocho,cohort_2017,cutoff_alpha,alpha_diff}.csv`, `analysis/tail_story/fig_{b_between,c_regions,d_residual,e_cutoff}.png`, `docs/tail_alpha.png`

**Interfaces:**
- Consumes: Task 1 함수 전부
- Produces: `POLICIES` (10개: 날짜, 짧은 내용, 종류 "대출"/"토허"/"913"), `yearly.csv` 열: year, n, sigma, gini, alpha, alpha_lo, alpha_hi, excess, excess_mix, excess_gs_real, gs_tail_p95, gs_tail_p97, gs_tail_p99

- [ ] **Step 1: 대책 내용 확인** — 11·3(2016), 8·2(2017), 9·13(2018), 7·10(2020)의 발표일·핵심 내용을 정부 발표/보도로 확인, `POLICIES` 위에 `policies.py`처럼 출처 URL 주석. 설계 문서의 짧은 내용과 다르면 확인한 쪽으로 고치고 ledger에 Ruling
- [ ] **Step 2: `yearly_table(y) -> DataFrame`** — 위 열 전부. gini는 단지 연평균 평당가격 기준(`apt_pipeline.fitting`에 지니 함수가 있으면 재사용)
- [ ] **Step 3: `alpha_diff.csv`** — 같은 부트스트랩으로 (2025−2011~2021 평균, 2025−2021, 2024−2011~2021 평균, 2018−2017, 2018−2019) 차이 평균과 95% 구간
- [ ] **Step 4: 그림 A~E** (스크래치 초안 `fixed_alpha_fig2.py`, `between_fig.py`, `mix_story_fig.py`, `residual_fig.py`, `cutoff_fig.py`의 모양 그대로, 제목만 짧게)
  - A `docs/tail_alpha.png` "꼬리 기울기 α": α + 95% 신뢰구간 + 대책선
  - B "꼬리는 두 선 사이": 2011·2018·2025 CCDF log-log, 실제·log-normal 하나·power-law(상위 5%)·자치구 혼합
  - C "꼬리를 채우는 구": 상위 0.3% 구성(강남/서초/용산·성동·송파/나머지) + 2025 구별 분포 쌓기
  - D "꼬리 초과분": 실제·혼합·강남·서초만 실제 + 강남·서초 안 꼬리(p97) 막대, 둘 다 대책선
  - E "자르는 위치별 α": 2011·2018·2025 실제/혼합/log-normal 하나 + 15년 α(5%)−α(30%) 막대
- [ ] **Step 5: 실행해서 스파이크 숫자와 대조**
  Run: `PYTHONPATH=src python analysis/tail_story.py analysis/complex_month.csv`
  Expected: yearly.csv α 2011 6.19, 2018 5.45, 2025 4.80 (±0.01), excess 2011 +0.23, 2020 −0.005, 2025 +0.23; alpha_diff 2025−평균 −1.22 [−1.64, −0.76] 근처(시드 차이 ±0.05). 그림 5장 열어서 확인
- [ ] **Step 6: body_tail_plot.py 정리 후 테스트 전체**
  Run: `PYTHONPATH=src:<testlib> python -m pytest -q tests` → 전부 통과

### Task 3: README 맨 위 요약과 핵심 결과

**Files:** Modify `README.md:5-55`

- [ ] **Step 1: 소개 문단** — 링크 `#몸통과-꼬리-…`를 새 절 앵커(`#분포-모양-log-normal--고가-지역이-만든-꼬리`)로, '선행연구 방식 그대로 재현' 링크는 유지
- [ ] **Step 2: 핵심 결과 표** — yearly.csv 기준(단지 연평균)으로 다시 계산. 열: 2011\~2015 / 2016\~2020 / 2021\~2023 / 2024 / 2025 (2026 열 삭제). 행: σ(log 가격 표준편차), 지니, 꼬리 기울기 α(상위 5%부터), 꼬리 초과분(상위 0.3%). 표 아래 한 줄: "대시보드 월별 피팅 숫자와는 단위(월·하위 95%)가 달라 조금 다름"
- [ ] **Step 3: 불릿 다시 쓰기**
  - σ 불릿: 새 σ 숫자로 (2011\~2016 / 2017\~2020 / 2024\~ 흐름 유지 여부 yearly.csv로 확인 후)
  - α 불릿 + '몸통은 log-normal…' 불릿 → 하나로: 설계 문서 '결론' 다섯 줄 내용 (log-normal 하나 + 고가 지역 꼬리 + α 2022년부터 4년 연속 하락(95% 구간으로 확인, 2018 하락은 흔들림 범위) + 강남·서초 안 최상위 + power-law 근거 없음)
  - '비쌀수록 더 올랐다' 불릿: 가격 지점 숫자는 유지, α 문장(5.07→3.88, 최대우도 α) 삭제, 링크 새 앵커
  - '대책 전후' 불릿: 그대로, "최상위 격차" 문장은 유지
- [ ] **Step 4:** `python -m pytest -q tests/test_readme.py` → 링크 깨짐 없음 (Task 4 전이라 아직 옛 앵커가 남아 있으면 실패할 수 있음 → Task 4 끝에서 다시)

### Task 4: README 본문 재구성

**Files:** Modify `README.md:283-543` (몸통과 꼬리 ~ 세 가지 시장 끝), 실행 방법·테스트·폴더 구조

- [ ] **Step 1: '## 분포 모양: log-normal + 고가 지역이 만든 꼬리'** 를 지금 '몸통과 꼬리' 자리에 새로 씀. 스크립트 링크 `analysis/tail_story.py`
  1. 전체는 log-normal 하나로 근사 — 기존 '3. 전체를 log-normal 하나로' 표 + '6. log-normal은 얼마나 맞나' 표·그림 2장 + 몸통 ±5% 결과를 줄여서 옮김. σ 연도 숫자는 yearly.csv
  2. 꼬리 기울기는 2022년부터 낮아졌다 — 그림 A, α 연도표(2011, 2015, 2018, 2021, 2022~2025), alpha_diff 표, 기존 '비쌀수록 더 올랐다' 가격 지점 표 옮김, 9·13 이전 하락 문장
  3. 꼬리는 log-normal과 power-law 사이 — 그림 B, 세 줄 설명
  4. 왜 두껍나: 고가 지역 — 그림 C, 가중합 한 줄 설명("구마다 log-normal 맞춘 뒤 단지 수 비율로 가중해서 더함"), drop_gangnam_seocho 표, 기존 '4. 지역 혼합' 표 흡수, 기존 '5. 분산 분해'는 이 절 아래 그대로 옮김
  5. 왜 오르내렸나: 강남·서초 안 최상위 — 그림 D, cohort_2017 표, 꼭대기 단지 3~5개 이름, 2022 거래 적음 단서, 대책 시점 겹침(인과 아님)
  - 재현 명령 블록: 기존 분포 분석 재현 블록 + `python analysis/tail_story.py analysis/complex_month.csv`
- [ ] **Step 2: '## 선행연구 가설 검정 (power-law)'** — '지역 격차' 앞에 둠. 내용 순서: 그림 E + Eeckhout(2004) 한 줄 → 꼬리 결론 요약표(6줄, 앵커 링크 새로) → 기존 몸통·꼬리 따로 피팅 결과 표와 그림 `docs/body_tail_examples.png`, `docs/body_tail_summary.png` → 기존 분포 분석 1·2·7번 → 기존 '세 가지 시장' 내용을 '### Clauset 방식으로 경계 찾기 (세 가지 시장)' 하위 절로. Clauset α 추세 해석 문장("2017년부터 α 약 4" 등)은 "검정 기록, 시작점이 바뀌어 해마다 비교 안 함"으로
- [ ] **Step 3: 옛 절 삭제** — '## 몸통과 꼬리…', '### 2024~2025년, 비쌀수록 더 올랐다', '## 분포 분석…', '## 세 가지 시장…' 헤더와 옮기고 남은 중복. `docs/tail_ratio_trend.png` 참조 0개
- [ ] **Step 4: 다른 절의 옛 앵커·α 표현 정리** — `grep -n "몸통과-꼬리\|분포-분석\|세-가지-시장\|비쌀수록-더\|tail_ratio_trend\|OLS α\|α (OLS" README.md` 결과 0줄(선행연구 재현 절의 OLS 설명은 예외)
- [ ] **Step 5: 실행·테스트·폴더** — 테스트 개수 갱신, 폴더 구조에 `tail_story.py` 한 줄, body_tail_plot 설명에서 '꼬리 지표' 삭제
- [ ] **Step 6:** `python -m pytest -q tests` 전부 통과 (test_readme 포함)

### Task 5: 마무리

- [ ] **Step 1:** README 전체를 한 번 읽고 숫자가 yearly.csv·표와 맞는지, 같은 말 두 번 없는지, 말투 확인
- [ ] **Step 2:** 클론(`scratchpad/apt-apt`)으로 바뀐 파일 복사(삭제 파일은 `git rm`), `git status`로 금지 파일 없는지 확인, 커밋 (메시지 회사원 말투 + Co-Authored-By 줄)
- [ ] **Step 3:** 사용자에게 README 먼저 보여 주고 푸시 확인
