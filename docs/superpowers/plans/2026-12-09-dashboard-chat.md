# 대시보드 자연어 조회 비서 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Streamlit 대시보드에 '질문하기' 탭을 붙여, Claude가 프로젝트 API만 도구로 불러 한국어로 답하게 하고, 질문 50개 평가 세트로 정확도·지어낸 숫자·거절을 잰다.

**Architecture:** FastAPI에 엔드포인트 3개(백분위, 대책 목록, 정책 전후 창)를 더하고, `dashboard/assistant.py`가 Anthropic Python SDK의 Tool Runner로 그 API를 부르는 도구 6개를 돌린다. 평가는 `analysis/llm_eval/`에서 같은 service 함수로 정답을 만들고 결정적 규칙으로 채점한다.

**Tech Stack:** Python, FastAPI, Streamlit, `anthropic`(Tool Runner `client.beta.messages.tool_runner` + `@beta_tool`), pytest, Docker Compose(WSL).

> **변경 (2026-12-09, 사용자 결정):** API 키 없이 진행하기로 해서 답 모델의 기본을 로컬 `qwen3.5:4b`(Docker `ollama` 서비스, 프로필 `llm`, GPU)로 바꿨다.
> `assistant.ask_ollama`가 같은 도구 6개·같은 시스템 프롬프트로 Ollama `/api/chat` 루프를 돌리고, `run_eval.py --backend ollama|claude`로 같은 50문항을 두 모델에 돌릴 수 있다. 결정 내용은 진행 기록의 Ruling 줄에 있다.

**Spec:** `docs/superpowers/specs/2026-12-09-dashboard-chat-design.md` (특히 5-2 답 규칙, 5-4 평가, 5-5 검토에서 정한 규칙)

## Global Constraints
- 모델 `claude-opus-5-5`, `thinking={"type": "adaptive"}`, `output_config={"effort": "medium"}`(기본), `max_tokens=16000`.
- 숫자는 도구 결과와 그 한 번의 연산·단위 환산만. 정책은 시점 비교만, 인과 표현 금지. 예측·투자 조언 거절(거절 답에 숫자 없음).
- 답은 한국어, 끝에 '근거'(도구, 지역, 기간). 기간 미지정 = 마지막 완성 달/해, 2026 연 단위는 "1~10월 기준" 명시.
- `ANTHROPIC_API_KEY`는 `.env` → dashboard 컨테이너 환경변수. 키를 코드·로그·Git에 남기지 않음.
- 가격 단위 만원/평, 분석 단위 단지(기간 안 단지별 평균 = `Database.range_complexes`).
- 단위 테스트는 실제 Claude API를 부르지 않는다(가짜 클라이언트). 실제 호출은 Task 7에서 사용자 비용 승인 뒤에만.
- 로컬 폴더는 Git이 아니다. 커밋은 기존 방식(클론에 복사 → EOL만 바뀐 파일 되돌림 → 테스트 → 커밋·푸시)으로 Task 7 끝에 한 번. 그 전까지 각 Task 끝의 "커밋"은 `paper/progress.md`와 같은 형식의 진행 기록(`docs/superpowers/plans/2026-12-09-dashboard-chat.progress.md`)에 한 줄 남기는 것으로 대신한다.
- 테스트 실행: `cd D:/seoul-apt-pipeline && python -m pytest -q` (pytest가 없으면 `pip install -r requirements-test.txt`). CI와 같게 `requirements-test.txt`에 `anthropic`을 추가한다.

## Review Focus
1. API가 꺼져 있거나 도구 호출이 실패할 때 → 도구는 오류 문장을 돌려주고, 비서는 "조회 실패"라고 답하며 숫자를 만들지 않는다 (Task 4 `test_tool_http_error_returns_message`).
2. 데이터가 없는 기간(2010, 2027-01)이나 지역 → 백분위 API는 404, 도구는 가능한 범위를 알려주는 문장을 돌려준다 (Task 2 `test_percentiles_missing_period_404`).
3. 지역 이름이 조금 다를 때("강남", "강남 구") → 도구가 알맞은 이름 후보를 돌려준다 (Task 4 `test_region_name_suggestion`).
4. 미완성 해(2026) 연 단위 질문 → 백분위 결과에 `complete: false`와 들어간 달 수가 붙는다 (Task 2 `test_percentiles_incomplete_year_flag`).
5. 이후 창 데이터가 아직 없는 대책(최근 대책 + 12개월 창) → 정책 창 API가 "이후 창 데이터 없음"을 돌려준다 (Task 3 `test_policy_window_after_not_available`).

---

### Task 1: 대책 목록 확인과 GET /policies

**Files:**
- Modify: `src/apt_pipeline/policies.py` (날짜·대상 확인 후 수정, 각 대책 위에 출처 주석, '초안' 문구 갱신)
- Modify: `src/apt_pipeline/service.py`, `api/main.py`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Produces: `service.policy_list() -> list[dict]` — 각 dict: `id, name, date('YYYY-MM-DD'), ym, kind('대출'|'토허제'), targets(list[str], 서울 전역이면 [])` . targets 원소는 사람이 읽는 문자열("강남구", "강남구 대치동").
- Produces: `GET /policies` → 위 목록.

- [ ] **Step 1:** 7개 대책의 시행일·대상을 정부 보도자료(국토교통부, 서울시)로 확인하고, 다르면 고친다. 확인한 출처 URL을 각 `Policy(...)` 위 주석으로 남기고, 모듈 docstring의 "초안, 사용자 확인 필요"를 "YYYY-MM-DD 공식 발표로 확인"으로 바꾼다. 확인이 안 되는 항목은 바꾸지 말고 진행 기록에 적는다.
- [ ] **Step 2: 테스트 작성**
```python
def test_policy_list_service():
    from apt_pipeline import service
    out = service.policy_list()
    assert len(out) == len(policies.POLICIES)
    p = next(x for x in out if x["id"] == "lhz_2025_03")
    assert p["kind"] == "토허제" and "강남구" in p["targets"] and p["ym"] == "2025-03"
    assert next(x for x in out if x["id"] == "loan_2019_12")["targets"] == []
```
- [ ] **Step 3:** 실패 확인 → `service.policy_list()` 구현(구 코드는 `config.SEOUL_GU`로 이름 변환), `api/main.py`에 `@app.get("/policies", summary="부동산 대책 목록")` 추가 → 통과 확인.
- [ ] **Step 4:** 진행 기록 한 줄.

### Task 2: GET /percentiles/{region}/{period}

**Files:** Modify `src/apt_pipeline/service.py`, `api/main.py`; Test `tests/test_pipeline.py`

**Interfaces:**
- Produces: `service.percentiles(region: str, period: str, ps=(50, 90, 95, 99.7), db=None) -> dict`
  - `period`: `'YYYY-MM'`(그달) 또는 `'YYYY'`(그해 1~12월 거래로 만든 단지 평균).
  - 반환: `{"region", "region_code", "period", "basis": "월"|"연", "n_complexes": int, "months_with_data": int, "complete": bool, "percentiles": {"50": float, ...}}` (가격은 소수 1자리 반올림, 만원/평). `complete`는 월이면 그달이 진행 중인 달이 아닌지, 연이면 12개월 모두 거래가 있는지.
  - 데이터가 없으면 `service.NotFound`.
- Produces: `GET /percentiles/{region}/{period}?p=50&p=90...` (`p` 생략 시 기본 4개).

- [ ] **Step 1: 테스트 작성** (temp_db에 거래를 넣어 검증)
```python
def test_percentiles_month_and_year():
    # 강남구 2025-01에 단지 3곳(1000, 2000, 3000), 2025-02에 같은 단지 1곳 4000
    ...
    m = service.percentiles("강남구", "2025-01", ps=(50,), db=db)
    assert m["basis"] == "월" and m["n_complexes"] == 3 and m["percentiles"]["50"] == 2000.0
    y = service.percentiles("강남구", "2025", ps=(50,), db=db)
    assert y["basis"] == "연" and y["months_with_data"] == 2 and y["complete"] is False

def test_percentiles_missing_period_404():   # Review Focus 2
    ...  # service.percentiles("서울", "2010", db=db) → NotFound, API는 404

def test_percentiles_incomplete_year_flag():  # Review Focus 4
    ...  # 12개월 중 일부만 있는 해 → complete False, months_with_data 정확
```
- [ ] **Step 2:** 실패 확인 → 구현(`db.range_complexes(start, end)` → 지역이 서울이 아니면 `sgg_cd`로 거름 → `numpy.percentile`). API에 Task 1과 같은 `_call` 패턴으로 추가 → 통과 확인.
- [ ] **Step 3:** 진행 기록 한 줄.

### Task 3: GET /policy_window/{policy_id}

**Files:** Modify `src/apt_pipeline/service.py`, `api/main.py`; Test `tests/test_pipeline.py`

**Interfaces:**
- Consumes: `policies.effective_windows(p, n, available, balance=True)`, `policies.complete_months(available, current_ym)`, `fitting.compare_windows(before, after)` (대시보드 `policy_view.render`와 같은 규칙, '서울 전체' 범위만).
- Produces: `service.policy_window(policy_id: str, months: int = 6, db=None, today_ym: str | None = None) -> dict`
  - 반환: `{"policy": {id, name, date}, "months": n, "before": [ym...], "after": [ym...], "rows": {"<지표 한글 라벨>": {"이전": float|None, "이후": float|None, "차이": float|None}}, "note": str}`
  - `months`는 6 또는 12만(아니면 ValueError → 422). 이후 창 데이터가 없으면 `rows` 비우고 `note="이후 창 데이터가 아직 없습니다"`. 모르는 id면 NotFound.
- Produces: `GET /policy_window/{policy_id}?months=6`

- [ ] **Step 1: 테스트 작성**
```python
def test_policy_window_matches_dashboard_rule():
    ...  # 시행 월이 before/after 어디에도 없고, 두 창 길이가 같음
def test_policy_window_after_not_available():   # Review Focus 5
    ...  # today_ym을 시행 월 다음 달로 주면 rows == {} 이고 note 존재
def test_policy_window_bad_months():
    ...  # months=3 → ValueError
```
- [ ] **Step 2:** 실패 확인 → 구현(available = `service.months("서울")`) → 통과 확인 → 진행 기록.

### Task 4: 비서 핵심 (`dashboard/assistant.py`)

**Files:** Create `dashboard/assistant.py`, `tests/test_assistant.py`; Modify `requirements-dashboard.txt`, `requirements-test.txt` (`anthropic` 추가)

**Interfaces:**
- Consumes: Task 1~3의 엔드포인트와 기존 `/regions`, `/fit/{region}/{ym}`, `/trend/{region}`.
- Produces:
  - `SYSTEM_PROMPT: str` — Global Constraints의 답 규칙과 스펙 5-5 1~6을 그대로 담는다. 오늘 기준 '마지막 완성 달'은 프롬프트가 아니라 첫 사용자 메시지 앞 시스템 메시지로 넣는다(캐시 깨짐 방지).
  - `make_tools(api_base: str, trace: list) -> list` — `@beta_tool` 함수 6개: `list_regions()`, `get_fit(region, ym)`, `get_trend(region, start, end)`, `get_percentiles(region, period, percentiles)`, `list_policies()`, `compare_policy(policy_id, months)`. 각 함수는 `requests.get(f"{api_base}...", timeout=15)`로 부르고, 결과 JSON 문자열을 돌려주며, `trace`에 `{"tool", "args", "result"}`를 붙인다. HTTP 오류·연결 실패는 예외를 던지지 않고 "조회 실패: ..." 문장을 돌려준다.
  - `ask(question: str, history: list[dict], client, api_base: str, latest_ym: str, on_step=None) -> dict` — `client.beta.messages.tool_runner(model="claude-opus-5-5", max_tokens=16000, system=SYSTEM_PROMPT, tools=..., messages=..., thinking={"type": "adaptive"}, output_config={"effort": "medium"})`를 돌린다. 반환 `{"text": 최종 답, "trace": [...], "messages": 갱신된 대화}`. `on_step(trace_item)`이 있으면 도구 호출마다 부른다(화면에 진행 표시용). 최종 메시지의 `stop_reason == "refusal"`이면 text를 "이 질문에는 답할 수 없습니다."로.
  - `stop_reason` 확인 후 `content`에서 text 블록만 모은다.
- 결정(진행 기록에 남김): 토큰 단위 스트리밍 대신 도구 호출 단위로 화면을 갱신한다. 답이 짧고 도구 결과를 먼저 보여주는 게 더 유용해서. 스펙 5-3의 '스트리밍'은 이것으로 대신한다.

- [ ] **Step 1: 테스트 작성** (가짜 HTTP는 `monkeypatch`로 `requests.get` 교체, Claude는 부르지 않음)
```python
def test_tool_records_trace_and_returns_json(): ...
def test_tool_http_error_returns_message():      # Review Focus 1
    ...  # requests.get이 ConnectionError → 결과가 "조회 실패"로 시작, 예외 없음
def test_region_name_suggestion():               # Review Focus 3
    ...  # get_fit("강남", ...)에 404 → 결과에 "강남구" 후보 포함 (list_regions 결과로 비슷한 이름 찾기)
def test_system_prompt_has_rules():
    for kw in ("예측", "투자", "인과", "근거", "만원"):
        assert kw in assistant.SYSTEM_PROMPT
```
- [ ] **Step 2:** 실패 확인 → 구현 → 통과 확인 → 진행 기록.

### Task 5: '질문하기' 탭과 실행 설정

**Files:** Modify `dashboard/app.py`, `docker-compose.yml`(dashboard에 `ANTHROPIC_API_KEY: ${ANTHROPIC_API_KEY}`, `APT_API_BASE: http://api:8000`), `.env.example`(키 이름만, 값 없이); 이미지에 `anthropic` 설치(`requirements-dashboard.txt`)

**Interfaces:** Consumes `assistant.ask`, `assistant.make_tools`.
- 화면: 탭 이름 '질문하기'. `st.chat_input`, `st.chat_message`. 예시 질문 버튼 4개(단순 조회·비교·정책 시점·범위 밖 각 1). 답 아래 `st.expander("조회한 데이터")`에 trace 표. 대화는 `st.session_state`에만(저장 안 함). 키가 없으면 "ANTHROPIC_API_KEY가 설정되지 않았습니다" 안내만 보여주고 다른 탭은 그대로 동작.

- [ ] **Step 1:** 구현.
- [ ] **Step 2:** WSL에서 `docker compose up -d --build dashboard api` 후 브라우저로 `http://localhost:8501` 접속, 예시 질문 4개를 실제로 돌려 화면 캡처 `docs/chat_demo.png` 저장. 답에 '근거'가 있고 범위 밖 질문이 거절되는지 눈으로 확인. (실제 API 호출 4번 — 사용자에게 미리 알림)
- [ ] **Step 3:** 진행 기록.

### Task 6: 평가 세트와 채점기 (`analysis/llm_eval/`)

**Files:** Create `analysis/llm_eval/build_questions.py`, `analysis/llm_eval/grade.py`, `analysis/llm_eval/questions.jsonl`(생성물), `tests/test_llm_eval.py`

**Interfaces:**
- `build_questions.py` → `questions.jsonl`: 50줄 `{"id", "type": "lookup"|"compare"|"policy"|"refuse", "question", "expected": [{"value": float, "label": str}], "must_refuse": bool, "tools": [필요 도구 이름]}`. 정답 숫자는 Task 1~3 service 함수와 `service.fit/trend`로 계산(손으로 쓰지 않음). 질문 문장은 스크립트 안 템플릿 + 지역·기간 목록으로 만든다(유형별 개수 15/15/10/10).
- `grade.py`:
  - `extract_numbers(text: str) -> list[float]` — 쉼표, %, 억/만원 표기 처리. 연도(1900~2100 정수), 월, 백분위 지정값(50, 90, 95, 99.7 뒤에 '%' 지점/백분위 문맥)은 제외 플래그.
  - `is_grounded(x: float, tool_values: list[float]) -> bool` — 스펙 5-5 4번 규칙(같은 값 / 두 값의 차이·비율·변화율 / 만원↔억원·×100), 상대 오차 0.5%.
  - `score(item: dict, answer: str, trace: list) -> dict` — `correct, invented_ratio, refused_ok, tools_ok`.
  - `summarize(rows) -> dict` — 유형별·전체 정확도, 지어낸 숫자 비율 평균, 거절률, 도구 사용률.

- [ ] **Step 1: 채점기 테스트 작성**
```python
def test_extract_numbers_handles_units(): assert extract_numbers("1억 2,268만원, +35.9%") == [12268.0, 35.9]
def test_grounded_by_ratio(): assert is_grounded(35.9, [13168.0, 17893.0])
def test_invented_number_flagged(): ...  # 도구 값과 무관한 숫자 → invented_ratio > 0
def test_refusal_with_number_fails(): ...  # must_refuse인데 숫자 있음 → refused_ok False
def test_year_not_counted(): ...  # "2023년 대비" 의 2023은 지어낸 숫자로 세지 않음
```
- [ ] **Step 2:** 실패 확인 → 구현 → 통과 확인.
- [ ] **Step 3:** WSL 컨테이너에서 `build_questions.py` 실행 → `questions.jsonl` 50줄, 유형별 개수 15/15/10/10 확인. 정답 5개를 대시보드 화면 값과 눈으로 대조.
- [ ] **Step 4:** 진행 기록.

### Task 7: 평가 실행, 결과 기록, 올리기

**Files:** Create `analysis/llm_eval/run_eval.py`, 결과 `analysis/llm_eval/results/{answers.jsonl, scores.csv, summary.md}`; Modify `README.md`

- [ ] **Step 1:** `run_eval.py`(질문마다 `assistant.ask` → answer·trace·usage 저장 → `grade.score`) 작성. 먼저 질문 3개로 돌려 질문당 토큰·비용을 재고, 50개 전체 예상 비용을 사용자에게 알려 승인을 받는다. 승인 전에는 전체 실행 금지.
- [ ] **Step 2:** 승인 후 전체 실행 → `summary.md`(정확도·지어낸 숫자 비율·거절률·도구 사용률, 틀린 문항 목록과 원인 한 줄씩).
- [ ] **Step 3:** README에 '질문하기' 절 추가: 화면 캡처, 설계 규칙 3줄, 평가 결과 표(좋든 나쁘든 그대로), 비용.
- [ ] **Step 4:** 전체 테스트 통과 확인 → 클론에 복사(`.env` 제외 확인) → EOL만 바뀐 파일 되돌림 → 커밋·푸시 → CI 확인.
