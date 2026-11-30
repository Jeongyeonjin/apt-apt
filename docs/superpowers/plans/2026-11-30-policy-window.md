# 정책 전후 분포 비교 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 대시보드에서 정책(대출규제·토허제) 하나를 고르면 전후 N개월 창의 단지별 평당가격 분포를 각각 피팅해 지표 표와 꼬리 그림으로 비교하고, 기존 추이 그래프에 정책 시점을 표시한다.

**Architecture:** 정책 목록과 창 계산은 `src/apt_pipeline/policies.py`, 기간 집계는 `db.py`, 창 지표는 `fitting.py`에 둔다(보고서 단계에서 재사용). 대시보드 쪽 화면은 새 파일 `dashboard/policy_view.py`에 두고 `app.py`에서 호출만 한다. DB 스키마·DAG·API는 바꾸지 않는다.

**Tech Stack:** Python, pandas, NumPy, SciPy, Streamlit, Plotly, SQLite(테스트)/PostgreSQL(운영)

**Spec:** `docs/superpowers/specs/2026-11-30-policy-window-design.md`

## Global Constraints

- 분석 단위는 단지. 창 안에서 단지(`sgg_cd`, `umd_nm`, `apt_nm`)마다 평균 평당가격 하나.
- 꼬리 경계 `config.TAIL_PCT = 95`, 극단값 `config.TAIL_UPPER_PCT = 99.95` 제외, `config.MIN_TAIL = 30` 미만이면 α 생략 — 기존 `fit_sample` 그대로 사용.
- 비교의 주 지표는 MLE α(`pl_alpha`) ± `pl_alpha_se`, OLS α(`ols_alpha`)는 참고.
- 정책 시행 월은 양쪽 창에서 제외. 창 길이 N ∈ {6, 12}, 기본 12.
- 꼬리 그림은 기존 방식(꼬리만 같은 폭 60구간 히스토그램 밀도 점 + OLS `c·P^(−α)` 선, log-log), 이전·이후 두 칸, 두 칸의 x·y축 범위 동일. CCDF는 쓰지 않는다.
- 모든 비교에 단지 수·꼬리 단지 수·α 표준오차를 함께 표시.
- 해제 거래(`cdeal_type = 'O'`)는 제외 (기존 `month_prices`와 동일).
- 이 폴더는 git 저장소가 아니다. 각 Task의 Commit 단계는 사용자가 git으로 관리하기 시작한 경우에만 수행하고, 아니면 건너뛴다.
- 테스트 실행 (PowerShell): `$env:PYTHONPATH='src'; python tests/test_pipeline.py` (프로젝트 루트에서). 개별 테스트: `$env:PYTHONPATH='src;tests'; python -c "import test_pipeline as t; t.<test_name>()"`

## Review Focus

1. **이후 창이 마지막 수집 월을 넘는 경우**(예: 2025-10-15 정책 + 12개월) — 있는 달만 쓰고 "이후 창 k/N개월"을 표시해야 한다. → Task 1 `test_policy_window_after_not_clipped`(창 계산은 자르지 않음), Task 4에서 `available`과 교집합 후 표시.
2. **창 전체가 데이터 공백인 경우**(백필 완료 전 2019~2021) — 에러 없이 "이 기간 데이터 없음" 안내. → Task 3 `test_compare_windows_empty_side`, Task 4 안내.
3. **동 이름이 API 표기와 안 맞아 대상 단지가 0개가 되는 경우**(예: `성수동` vs `성수동1가`) — 조용히 0이 되면 안 되고 대상 단지 수를 보여야 한다. → Task 1 `test_in_target_dong_level`, Task 4 표시.
4. **대상이 서울 전역인 정책**(2025-10-20) — "대상 지역/나머지" 선택이 의미 없으므로 범위는 서울 전체만 제공. → Task 1 `test_in_target_all_seoul`, Task 4.
5. **창 안에 다른 정책이 끼는 경우**(2025-06-27과 2025-10-15는 12개월 창이 겹침) — 경고 표시. → Task 1 `test_overlapping_policies`.

---

### Task 1: 정책 목록과 창 계산 (`policies.py`)

**Files:**
- Create: `src/apt_pipeline/policies.py`
- Test: `tests/test_pipeline.py` (파일 끝 `if __name__` 블록 위에 추가)

**Interfaces:**
- Consumes: `jobs.month_add(ym: str, k: int) -> str` (기존)
- Produces:
  - `@dataclass(frozen=True) class Policy: id: str; name: str; date: str  # 'YYYY-MM-DD'; kind: str  # '대출' | '토허제'; targets: tuple  # () = 서울 전역, 원소는 구 코드 str 또는 (구 코드, 법정동) tuple`
  - `POLICIES: list[Policy]` (시행일 순)
  - `month_range(start: str, end: str) -> list[str]` — 'YYYY-MM' 양끝 포함
  - `windows(p: Policy, n: int) -> tuple[list[str], list[str]]` — (이전 월 목록, 이후 월 목록), 시행 월 제외
  - `overlapping(p: Policy, n: int) -> list[Policy]` — p 말고 두 창(시행 월 포함 범위) 안에 시행일이 있는 정책
  - `in_target(df: pd.DataFrame, p: Policy) -> pd.Series[bool]` — `df`는 `sgg_cd`, `umd_nm` 열을 가짐. `targets == ()`이면 전부 True

- [ ] **Step 1: 실패하는 테스트 작성**

```python
from apt_pipeline import policies

def _p(date, targets=()):
    return policies.Policy("t", "테스트", date, "대출", targets)

def test_policy_window_excludes_policy_month():
    before, after = policies.windows(_p("2019-12-16"), 6)
    assert before == ["2019-06", "2019-07", "2019-08", "2019-09", "2019-10", "2019-11"]
    assert after == ["2020-01", "2020-02", "2020-03", "2020-04", "2020-05", "2020-06"]

def test_policy_window_after_not_clipped():
    # 창 계산 자체는 자르지 않는다. 잘라내기는 화면(Task 4)에서 available 월과 교집합으로
    _, after = policies.windows(_p("2025-10-15"), 12)
    assert after[0] == "2025-11" and after[-1] == "2026-10" and len(after) == 12

def test_in_target_dong_level():
    df = pd.DataFrame({"sgg_cd": ["11680", "11680", "11200", "11200"],
                       "umd_nm": ["대치동", "역삼동", "성수동1가", "성수동"]})
    p = _p("2021-04-27", (("11680", "대치동"), ("11200", "성수동1가")))
    assert policies.in_target(df, p).tolist() == [True, False, True, False]
    p2 = _p("2025-03-24", ("11680",))
    assert policies.in_target(df, p2).tolist() == [True, True, False, False]

def test_in_target_all_seoul():
    df = pd.DataFrame({"sgg_cd": ["11680", "11350"], "umd_nm": ["대치동", "상계동"]})
    assert policies.in_target(df, _p("2025-10-20")).all()

def test_overlapping_policies():
    p = next(p for p in policies.POLICIES if p.id == "loan_2025_06")
    ids = {q.id for q in policies.overlapping(p, 12)}
    assert {"lhz_2025_03", "loan_2025_10", "lhz_2025_10"} <= ids and "loan_2025_06" not in ids
    assert "loan_2019_12" not in ids

def test_policy_list_valid():
    codes = set(config.SEOUL_GU)
    for p in policies.POLICIES:
        assert p.kind in ("대출", "토허제")
        for t in p.targets:
            assert (t if isinstance(t, str) else t[0]) in codes
    assert [p.date for p in policies.POLICIES] == sorted(p.date for p in policies.POLICIES)
```
(`import pandas as pd`를 테스트 파일 import에 추가.)

- [ ] **Step 2: 실패 확인** — 실행: `$env:PYTHONPATH='src'; python tests/test_pipeline.py` / 기대: `ImportError: cannot import name 'policies'`

- [ ] **Step 3: `policies.py` 구현**

`POLICIES` 값 (id, 이름, 시행일, 종류, 대상) — 날짜·대상은 사용자가 확인할 초안이라 파일 상단 docstring에 "사용자 확인 필요"를 적는다:
- `loan_2019_12`, "12·16 대책 (15억 초과 주담대 금지)", `2019-12-16`, 대출, `()`
- `lhz_2020_06`, "토허제 잠실·삼성·청담·대치", `2020-06-23`, 토허제, `(("11710","잠실동"),("11680","삼성동"),("11680","청담동"),("11680","대치동"))`
- `lhz_2021_04`, "토허제 압구정·여의도·목동·성수", `2021-04-27`, 토허제, `(("11680","압구정동"),("11560","여의도동"),("11470","목동"),("11470","신정동"),("11200","성수동1가"),("11200","성수동2가"))`
- `lhz_2025_03`, "토허제 강남·서초·송파·용산 전체", `2025-03-24`, 토허제, `("11680","11650","11710","11170")`
- `loan_2025_06`, "6·27 대책 (주담대 6억 한도)", `2025-06-27`, 대출, `()`
- `loan_2025_10`, "10·15 대책 (고가주택 대출 축소)", `2025-10-15`, 대출, `()`
- `lhz_2025_10`, "토허제 서울 전역", `2025-10-20`, 토허제, `()`

`month_range`/`windows`는 `jobs.month_add`로 구현. `overlapping`은 `windows`의 첫 이전 월~마지막 이후 월 범위에 시행 월이 들어가는 다른 정책.

- [ ] **Step 4: 통과 확인** — 같은 명령 / 기대: 마지막 줄 `전체 22개 통과`

- [ ] **Step 5: Commit** (git 사용 시) — `git add src/apt_pipeline/policies.py tests/test_pipeline.py; git commit -m "정책 목록과 전후 창 계산"`

---

### Task 2: 기간 단지 집계 (`db.range_complexes`)

**Files:**
- Modify: `src/apt_pipeline/db.py:140-161` (`month_prices`, `month_complexes`)
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Produces:
  - `Database.range_prices(start_ym: str, end_ym: str) -> DataFrame` — `start_ym` 첫날 이상, `end_ym` 다음 달 첫날 미만, 해제 제외. 열: `sgg_cd, umd_nm, apt_nm, price_per_pyeong`
  - `Database.range_complexes(start_ym: str, end_ym: str) -> DataFrame` — 열: `sgg_cd, umd_nm, apt_nm, price_per_pyeong`(창 평균), `n_deals`
  - 기존 `month_prices(ym)` = `range_prices(ym, ym)`, `month_complexes(ym)` = `range_complexes(ym, ym)` (동작 불변)

- [ ] **Step 1: 실패하는 테스트 작성**

```python
def test_range_complexes_one_value_per_complex():
    db = temp_db()
    recs = []
    for month, amt in [("1", "100,000"), ("2", "200,000"), ("3", "900,000")]:
        r = parse_items(response([item(amt, "5")]).replace("<dealMonth>1<", f"<dealMonth>{month}<"))[0]
        recs += r
    cancelled = parse_items(response([item("500,000", "6", cdeal="O")]).replace("<dealMonth>1<", "<dealMonth>2<"))[0]
    db.upsert_deals(assign_ids(recs) + assign_ids(cancelled))
    df = db.range_complexes("2025-01", "2025-02")
    assert len(df) == 1 and df["n_deals"].item() == 2           # 3월·해제 건 제외, 단지 하나
    expect = (100000 + 200000) / 2 / (84.97 / config.PYEONG)
    assert abs(df["price_per_pyeong"].item() - expect) < 0.01
    assert len(db.month_complexes("2025-03")) == 1              # 기존 함수 동작 유지
```

- [ ] **Step 2: 실패 확인** — 기대: `AttributeError: 'Database' object has no attribute 'range_complexes'`
- [ ] **Step 3: 구현** — `month_prices`의 날짜 계산을 `range_prices`로 옮기고 `end_ym` 다음 달 첫날은 `jobs`를 import하지 말고 기존 식(`y + (m == 12)`, `m % 12 + 1`)을 재사용. `month_*`는 위임만.
- [ ] **Step 4: 통과 확인** — 기대: `전체 23개 통과` (기존 `test_complex_average_is_unit`, `test_end_to_end_collect_check_fit` 포함)
- [ ] **Step 5: Commit** (git 사용 시) — `"기간 단지 집계 range_complexes"`

---

### Task 3: 창 지표와 전후 비교 (`fitting.py`)

**Files:**
- Modify: `src/apt_pipeline/fitting.py` (`describe_sample` 아래에 추가, 파일 상단 docstring에 한 줄 추가)
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: 기존 `fit_sample(x) -> dict`
- Produces:
  - `window_summary(x: array-like) -> dict` — `fit_sample` 결과 + `median`, `xmin_ratio`(= `pl_xmin / median`), `top_share`(상위 5% 단지(`x >= pl_xmin`) 가격 합 / 전체 합). 표본이 `MIN_SAMPLE` 미만이면 `n`만.
  - `COMPARE_ROWS: list[tuple[str, str]]` — (키, 한글 라벨) 표 행 순서: `n` 단지 수, `pl_n_tail` 꼬리 단지 수, `pl_alpha` α (MLE), `pl_alpha_se` α 표준오차, `ols_alpha` α (OLS, 참고), `ln_sigma` 몸통 σ, `gini` 지니계수, `pl_xmin` 상위 5% 경계, `xmin_ratio` 경계/중위가격, `top_share` 상위 5% 가격 비중
  - `compare_windows(before, after) -> pd.DataFrame` — index = 라벨, columns = `["이전", "이후", "차이"]`, 없는 값은 NaN, 차이 = 이후 − 이전

- [ ] **Step 1: 실패하는 테스트 작성**

```python
from apt_pipeline.fitting import compare_windows, window_summary

def _sample(alpha, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    body = rng.lognormal(np.log(3000), 0.4, n)
    cut = np.percentile(body, 95)
    tail = cut * (1 - rng.random(n // 19)) ** (-1 / (alpha - 1))
    return np.r_[body[body < cut], tail]

def test_compare_windows_detects_thinner_tail():
    t = compare_windows(_sample(2.5), _sample(4.0, seed=1))
    assert list(t.columns) == ["이전", "이후", "차이"]
    assert t.loc["α (MLE)", "차이"] > 0                  # 꼬리가 얇아지면 α 증가
    assert t.loc["상위 5% 가격 비중", "차이"] < 0

def test_window_summary_ratio_and_share():
    s = window_summary(_sample(3.0))
    assert abs(s["xmin_ratio"] - s["pl_xmin"] / s["median"]) < 1e-9
    assert 0.05 < s["top_share"] < 1

def test_compare_windows_empty_side():
    t = compare_windows(np.array([]), _sample(3.0))
    assert t.loc["단지 수", "이전"] == 0 and np.isnan(t.loc["α (MLE)", "이전"])
    assert np.isnan(t.loc["α (MLE)", "차이"])
```

- [ ] **Step 2: 실패 확인** — 기대: `ImportError: cannot import name 'compare_windows'`
- [ ] **Step 3: 구현** — 위 Interfaces대로. `window_summary`는 `fit_sample`을 감싸기만 하고 재피팅하지 않는다.
- [ ] **Step 4: 통과 확인** — 기대: `전체 26개 통과`
- [ ] **Step 5: Commit** (git 사용 시) — `"창 지표와 전후 비교 compare_windows"`

---

### Task 4: 대시보드 — 정책 세로선과 "정책 전후 비교" 섹션

**Files:**
- Create: `dashboard/policy_view.py`
- Modify: `dashboard/app.py` (import·reload 목록에 `apt_pipeline.policies` 추가, 추이 그래프 5곳에 세로선, 서울 전체 화면 끝에 섹션 호출)

**Interfaces:**
- Consumes: Task 1 `POLICIES`, `windows`, `overlapping`, `in_target`; Task 2 `Database.range_complexes`; Task 3 `compare_windows`, `COMPARE_ROWS`; 기존 `fitting.ols_powerlaw`, `fitting.tail_upper`, `app.style_loglog`
- Produces:
  - `add_policy_lines(fig: go.Figure, months: list[str]) -> None` — `months` 범위 안의 정책마다 시행 월에 점선 세로선, 색은 종류별(`대출` = `C_LN`, `토허제` = `C_PL`), hover/라벨은 정책 이름
  - `render(db: Database, available: list[str], style_loglog: Callable) -> None` — `available` = `fit_params`에서 서울 전체(`config.SEOUL`) 행이 있는 월 목록

- [ ] **Step 1: `add_policy_lines`를 app.py의 추이 그래프 전부에 적용** (서울 전체 α·σ·지니·R 4개, 자치구 지니·단지 수 2개). `months`는 각 그래프의 `ft["ym"]`.

- [ ] **Step 2: `render` 구현** — 화면 순서와 규칙:
  1. 제목 "정책 전후 비교". 선택: 정책(`이름 (시행일)`), 창 길이 radio `[12, 6]`, 범위 radio. 범위 선택지: 대상이 `()`이면 `["서울 전체"]`만, 아니면 `["서울 전체", "대상 지역", "나머지"]`.
  2. 이전·이후 월 목록을 `available`과 교집합. 캡션: `이전 창 YYYY-MM~YYYY-MM (k/N개월) · 이후 창 … (k/N개월) · 시행 월 YYYY-MM 제외`. k < N이면 `st.warning`.
  3. `overlapping` 결과가 있으면 `st.warning("창 안에 다른 정책이 있습니다: …")`.
  4. 각 창: `db.range_complexes(첫 월, 마지막 월)` → 범위 필터(`in_target` / 그 반대). 대상 지역이면 캡션에 대상 단지 수 표시. 한쪽 창이 비면 `st.info("이 기간 데이터가 없습니다 (백필 완료 후 확인)")`하고 표·그림 생략.
  5. 지표 표: `compare_windows` 결과를 `st.dataframe`으로 (α·σ·지니 소수 3자리, 경계 정수, 비중 % 1자리).
  6. 꼬리 그림 두 칸(`st.columns(2)`): 각 창에서 `fitting.ols_powerlaw(tail, xmax=fitting.tail_upper(x))` 결과로 기존 꼬리 그림과 같은 점·선을 그림(app.py 꼬리 그림 블록과 같은 마커·색). 두 칸의 x·y 범위는 두 창의 점을 합친 min/max로 같게. 꼬리가 `MIN_TAIL` 미만인 칸은 `st.info(f"꼬리 단지가 {n}개라 α를 계산하지 않았습니다 (최소 {config.MIN_TAIL}개)")`.
  7. 창 집계는 `@st.cache_data(ttl=600)`로 `(시작 월, 끝 월)` 키 캐시.

- [ ] **Step 3: app.py에서 `policy_view.render(get_db(), available, style_loglog)`를 서울 전체 화면의 "파라미터 표" expander 앞에 호출.**

- [ ] **Step 4: 화면 확인** — 실행: `docker compose up -d --build dashboard` → http://localhost:8501
  기대: (a) 추이 그래프에 정책 점선 7개(데이터 범위 안의 것만), (b) `토허제 강남·서초·송파·용산 전체` + 12개월 + 대상 지역에서 표·두 칸 그림이 보이고 두 칸 축 범위가 같음, (c) `10·15 대책`에서 이후 창 `k/12개월` 경고, (d) `토허제 서울 전역`에서 범위 선택지가 서울 전체뿐, (e) 백필 전이면 `12·16 대책`에서 데이터 없음 안내.

- [ ] **Step 5: 전체 테스트** — `$env:PYTHONPATH='src'; python tests/test_pipeline.py` / 기대: `전체 26개 통과`

- [ ] **Step 6: README 갱신** — "분석 방법" 아래에 "정책 전후 비교" 3~4줄(창 정의, 단지 창 평균, MLE α 주 지표, 정책 날짜는 `policies.py`), 폴더 구조에 `policies.py`, `dashboard/policy_view.py` 추가, 테스트 개수 `16개` → `26개`.

- [ ] **Step 7: Commit** (git 사용 시) — `"대시보드: 정책 세로선과 정책 전후 비교"`
