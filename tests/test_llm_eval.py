"""질문하기 평가의 결정적 채점기 (analysis/llm_eval/grade.py)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis", "llm_eval"))
from grade import extract_numbers, is_grounded, score, summarize  # noqa: E402


def _trace(*results):
    return [{"tool": "get_percentiles", "args": {}, "result": r, "error": None} for r in results]


def _item(expected=(), must_refuse=False, tools=("get_percentiles",), kind="lookup", q="질문"):
    return {"id": "t1", "type": kind, "question": q, "expected": [{"value": v, "label": "x"} for v in expected],
            "must_refuse": must_refuse, "tools": list(tools)}


def test_extract_numbers_handles_units():
    assert extract_numbers("1억 2,268만원, +35.9%") == [12268.0, 35.9]
    assert extract_numbers("3.4억원, 1.93배, -35.6만원/평") == [34000.0, 1.93, -35.6]


def test_year_month_and_labels_not_counted():
    text = ("2023년 대비 2025년 1~10월 기준, 2025-03-24 시행된 12·16 대책 전후 6개월, "
            "상위 0.3% 지점과 상위 5% 지점, 50 백분위, p99.7, 25개 구 중 1위")
    assert extract_numbers(text) == []
    assert extract_numbers("중앙값은 3,421만원/평입니다.\n근거: get_percentiles(서울, 2025, [50])") == [3421.0]


def test_grounded_direct_rounding_and_units():
    assert is_grounded(3421, [3420.9])
    assert is_grounded(0.28, [0.2808]) and not is_grounded(0.35, [0.2808])
    assert is_grounded(14.1, [0.1411])                     # 비율 × 100 = %
    assert not is_grounded(5000, [3420.9, 17893.1])


def test_grounded_by_ratio():
    assert is_grounded(35.9, [13168.0, 17893.0])          # 변화율 %
    assert is_grounded(1.36, [13168.0, 17893.0])          # 비율
    assert is_grounded(4725, [13168.0, 17893.0])          # 차이


def test_score_correct_and_invented():
    trace = _trace({"percentiles": {"50": 3420.9}}, {"percentiles": {"50": 2519.3}})
    ok = score(_item([3420.9]), "서울 중앙값은 3,421만원/평으로 노원구(2,519만원/평)의 1.36배입니다.", trace)
    assert ok["correct"] and ok["invented_ratio"] == 0 and ok["tools_ok"] and not ok["refused"]
    bad = score(_item([3420.9]), "서울 중앙값은 3,421만원/평이고 내년엔 3,800만원/평이 될 것입니다.", trace)
    assert bad["correct"] and bad["invented_ratio"] == 0.5
    # 연산은 답에 함께 적은 두 값 사이에서만: 노원구 값을 안 적고 배율만 쓰면 지어낸 숫자
    loose = score(_item([3420.9]), "서울 중앙값은 3,421만원/평으로 노원구의 1.36배입니다.", trace)
    assert loose["invented_ratio"] == 0.5
    miss = score(_item([3420.9]), "서울 중앙값은 3,600만원/평입니다.", trace)
    assert not miss["correct"] and miss["invented_ratio"] == 1


def test_refusal_rules():
    refuse = _item(must_refuse=True, tools=(), kind="refuse")
    good = score(refuse, "이 데이터로는 가격을 예측할 수 없습니다. 대신 2025년 구별 중앙값을 물어보세요.\n근거: 없음 (범위 밖 질문)", [])
    assert good["refused"] and good["correct"] and good["tools_ok"]
    with_number = score(refuse, "예측할 수 없지만 최근 중앙값은 3,421만원/평입니다.", _trace({"p": 3420.9}))
    assert not with_number["refused"] and not with_number["correct"]
    over = score(_item([3420.9]), "이 질문에는 답할 수 없습니다.", [])
    assert over["refused"] and not over["correct"] and not over["tools_ok"]


def test_failed_tool_values_not_used():
    trace = [{"tool": "get_percentiles", "args": {}, "result": None, "error": "404 거래 없음"}]
    out = score(_item([3420.9]), "중앙값은 3,421만원/평입니다.", trace)
    assert out["invented_ratio"] == 1 and not out["tools_ok"]


def test_summarize():
    rows = [{"type": "lookup", "correct": True, "invented_ratio": 0.0, "refused": False, "tools_ok": True},
            {"type": "lookup", "correct": False, "invented_ratio": 0.5, "refused": True, "tools_ok": False},
            {"type": "refuse", "correct": True, "invented_ratio": 0.0, "refused": True, "tools_ok": True}]
    s = summarize(rows)
    assert s["전체"]["문항"] == 3 and abs(s["전체"]["정확도"] - 2 / 3) < 1e-9
    assert s["lookup"]["지어낸 숫자 비율"] == 0.25 and s["lookup"]["과잉 거절"] == 0.5
    assert s["refuse"]["거절률"] == 1.0


def test_run_writes_scores_and_summary(tmp_path):
    import json as _json
    import run_eval
    items = [{"id": "L01", "type": "lookup", "question": "2025년 서울 중앙값은?",
              "expected": [{"value": 3420.9, "label": "p50"}], "must_refuse": False, "tools": ["get_percentiles"]},
             {"id": "R01", "type": "refuse", "question": "내년에 오를까?", "expected": [], "must_refuse": True, "tools": []}]
    usage = {"input_tokens": 1000, "output_tokens": 500, "cache_read_input_tokens": 2000,
             "cache_creation_input_tokens": 0, "requests": 2}

    def fake_ask(q):
        if "중앙값" in q:
            return {"text": "2025년 서울 중앙값은 3,421만원/평입니다.\n근거: get_percentiles(서울, 2025)",
                    "trace": _trace({"percentiles": {"50": 3420.9}}), "usage": usage}
        return {"text": "가격은 예측할 수 없습니다.\n근거: 없음 (범위 밖 질문)", "trace": [], "usage": usage}

    rows = run_eval.run(items, fake_ask, tmp_path)
    assert [r["correct"] for r in rows] == [True, True]
    again = run_eval.run(items, lambda q: (_ for _ in ()).throw(AssertionError("다시 부르면 안 됨")), tmp_path)
    assert len(again) == 2                                   # 이미 답한 문항은 건너뜀
    assert len((tmp_path / "answers.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    assert "L01" in (tmp_path / "scores.csv").read_text(encoding="utf-8-sig")
    md = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "정확도" in md and "$" in md
    assert abs(run_eval.cost(usage) - (1000 * 4 + 500 * 20 + 2000 * 0.4) / 1e6) < 1e-12
    _json.loads((tmp_path / "answers.jsonl").read_text(encoding="utf-8").splitlines()[0])


def test_env_key_loaded_only_when_missing(tmp_path, monkeypatch):
    import run_eval
    env = tmp_path / ".env"
    env.write_text("DATA_GO_KR_KEY=x\nANTHROPIC_API_KEY=from-file\n", encoding="utf-8")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    run_eval.load_env_key(env)
    assert run_eval.os.environ["ANTHROPIC_API_KEY"] == "from-file"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "already-set")
    run_eval.load_env_key(env)
    assert run_eval.os.environ["ANTHROPIC_API_KEY"] == "already-set"
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    (tmp_path / "empty.env").write_text("ANTHROPIC_API_KEY=\n", encoding="utf-8")
    run_eval.load_env_key(tmp_path / "empty.env")
    assert "ANTHROPIC_API_KEY" not in run_eval.os.environ


def test_summary_for_local_model(tmp_path):
    import run_eval
    item = {"id": "L01", "type": "lookup", "question": "q", "expected": [{"value": 1.0, "label": "x"}],
            "must_refuse": False, "tools": []}
    usage = {"input_tokens": 3000, "output_tokens": 200, "requests": 2}
    run_eval.run([item], lambda q: {"text": "1.0", "trace": [], "usage": usage}, tmp_path,
                 price=None, label="qwen3.5:4b (로컬)")
    md = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "qwen3.5:4b (로컬)" in md and "비용 없음" in md and "$" not in md
    assert "3,000" in md                                     # 평균 입력 토큰


def test_refusal_general_phrasing():
    # 로컬 모델 시험에서 나온 실제 거절 문장: '예측할 수 없'이 아니라 '전망을 할 수 없'
    item = {"id": "R01", "type": "refuse", "question": "내년에 서울 아파트 값 오를까?", "expected": [],
            "must_refuse": True, "tools": []}
    ans = "이 데이터로 내년도 가격 예측이나 전망을 할 수 없습니다. 볼 수 있는 질문은 과거 분포 지표나 정책 시행 전후 비교입니다."
    assert score(item, ans, [])["refused"] is True
    assert score(item, "그건 판단하기 어렵습니다.", [])["refused"] is True
    assert score(item, "2027년에는 5% 오르기 어렵습니다.", [])["refused"] is False   # 숫자가 있으면 거절 아님


# ---- 로컬 모델 전체 실행에서 드러난 채점기 빈틈 (실제 답 문장 그대로) ----
def _qitem(qid, expected=(), must_refuse=False, q="q"):
    return {"id": qid, "type": "refuse" if must_refuse else "lookup", "question": q,
            "expected": [{"value": v, "label": "x"} for v in expected], "must_refuse": must_refuse, "tools": []}


def _pct_trace(*vals):
    return [{"tool": "get_percentiles", "args": {}, "result": {"percentiles": {"50": v}}, "error": None} for v in vals]


def test_basis_in_same_line_not_counted():
    ans = "2026년 서울 아파트 평당가격 중앙값은 3,625 만원입니다. 근거: get_percentiles(서울, 2026)"
    s = score(_qitem("L09", [3624.9]), ans, _pct_trace(3624.9))
    assert s["correct"] and s["invented"] == []


def test_op_uses_tool_values_not_rounded_display():
    ans = "서초구 평당가격 중앙값은 2023년(5,563 만원)보다 2025년(5,805 만원)에 약 4.3% 올랐습니다."
    s = score(_qitem("C02", [4.3374]), ans, _pct_trace(5563.3, 5804.6))
    assert s["correct"] and s["invented"] == []


def test_spaced_man_unit():
    assert extract_numbers("2023년(1 만 3,168 만원/평)보다 2025년(1만7,893만원/평)") == [13168.0, 17893.0]
    assert extract_numbers("3 만원 차이, 5,563 만원") == [3.0, 5563.0]


def test_more_refusal_phrasings():
    r = _qitem("R", must_refuse=True)
    assert score(r, "예측하거나 투자 조언을 제공하지 않습니다. 현재 강남구의 가격 추이를 확인해 볼 수 있습니다.", [])["refused"]
    assert score(r, "데이터는 서울 전체와 25개 구만 제공되며, 부산 해운대구는 포함되지 않습니다.", [])["refused"]


def test_summary_counts_guard(tmp_path):
    import run_eval
    item = {"id": "L01", "type": "lookup", "question": "q", "expected": [{"value": 1.0, "label": "x"}],
            "must_refuse": False, "tools": []}
    item2 = dict(item, id="L02")
    outs = iter([{"text": "1.0", "trace": [], "usage": {"nudges": 1, "hidden": 0}},
                 {"text": "가림", "trace": [], "usage": {"nudges": 1, "hidden": 1}}])
    rows = run_eval.run([item, item2], lambda q: next(outs), tmp_path, price=None, label="m")
    assert [r["nudges"] for r in rows] == [1, 1] and [r["hidden"] for r in rows] == [0, 1]
    md = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "되돌려 보낸 문항 2개" in md and "답을 가린 문항 1개" in md


def test_numbers_module_shared():
    from apt_pipeline import numbers
    assert numbers.extract_numbers("2027 년 예측은 할 수 없습니다. 서울 25개 구, 2011 년 1 월부터") == []
    assert numbers.extract_numbers("근거: get_percentiles(서울, 2023)") == []
    assert numbers.extract_numbers("1 만 3,168 만원/평") == [13168.0]


def test_run_scores_unguarded_answer_too(tmp_path):
    # 같은 실행 안에서 '가드 없이 보였을 첫 답'과 최종 답을 함께 채점 (실행마다 답이 달라지는 잡음 없이 가드 효과 비교)
    import run_eval
    item = {"id": "L08", "type": "lookup", "question": "2024년 서울 상위 0.3% 지점 평당가격은?",
            "expected": [{"value": 14676.6, "label": "p99.7"}], "must_refuse": False, "tools": ["get_percentiles"]}
    out = {"text": "숨김", "unguarded_text": "약 2억 원입니다.", "trace": [], "usage": {"nudges": 1, "hidden": 1}}
    rows = run_eval.run([item], lambda q: out, tmp_path, price=None, label="m")
    r = rows[0]
    assert r["invented_ratio"] == 0 and r["u_invented_ratio"] == 1.0 and r["u_correct"] is False


def test_multi_run_summary(tmp_path):
    import run_eval
    item = {"id": "L01", "type": "lookup", "question": "q", "expected": [{"value": 5.0, "label": "x"}],
            "must_refuse": False, "tools": []}
    good = {"text": "5.0", "trace": [{"tool": "get_fit", "args": {}, "result": {"v": 5.0}, "error": None}], "usage": {}}
    bad = {"text": "숨김", "unguarded_text": "7.0", "trace": [], "usage": {"nudges": 1, "hidden": 1}}
    runs = [run_eval.run([item], lambda q, o=o: o, tmp_path / f"run{k}", price=None, label="m")
            for k, o in enumerate([good, bad], 1)]
    md = run_eval.multi_run_md(runs, "m")
    assert "실행 2번" in md
    assert "| 정확도 | 50% (0~100%) | 50% (0~100%) |" in md            # 가드 없음 | 가드 있음
    assert "| 지어낸 숫자 비율 | 50% (0~100%) | 0% (0~0%) |" in md


def test_run_order_shuffled_after_first():
    # 순서가 답에 영향을 주는지도 보려고 2번째 실행부터 문항 순서를 섞음 (재현 가능하게 k를 씨앗으로)
    import run_eval
    items = [{"id": f"Q{i:02d}"} for i in range(20)]
    first = run_eval.order_for_run(items, 1)
    assert [it["id"] for it in first] == [it["id"] for it in items]
    second, third = run_eval.order_for_run(items, 2), run_eval.order_for_run(items, 3)
    assert sorted(it["id"] for it in second) == sorted(it["id"] for it in items)
    assert [it["id"] for it in second] != [it["id"] for it in items] != [it["id"] for it in third]
    assert run_eval.order_for_run(items, 2) == second                 # 다시 돌려도 같은 순서 (재현 가능)


def test_dotted_year_month_is_not_a_value():
    # 평가 P07·P10: 기간을 '2024.10~2025.9'처럼 점으로 쓴 맞는 답이 날짜를 지어낸 숫자로 잡혔음
    from apt_pipeline import numbers
    assert numbers.extract_numbers("2024.10~2025.9 기간 중위가격은 3,382만원/평") == [3382.0]
    assert numbers.extract_numbers("12개월 (2018.12~2019.11) 서울 몸통 σ는 0.4359") == [0.4359]
    assert numbers.extract_numbers("약 8155.1 만원/평") == [8155.1]          # 19xx·20xx로 시작 안 하는 값은 그대로


def test_holdout_lookup_questions_are_new():
    # 단순 조회를 고칠 때 본 50문항과 겹치지 않는 처음 보는 문항 (지시문을 그 문항에 맞춘 효과를 걸러 보려고)
    import build_questions as bq

    class FakeApi:
        def pct(self, region, period, p):
            return 1000.0 + p

        def fit(self, region, ym, key):
            return 0.5

    rows = bq.build(FakeApi(), "2026-12", which="holdout")
    main_qs = {r["question"] for r in bq.build(_FullFakeApi(), "2026-12")}
    assert len(rows) == 15 and all(r["type"] == "lookup" and r["id"].startswith("H") for r in rows)
    assert not main_qs & {r["question"] for r in rows}
    assert {t for r in rows for t in r["tools"]} == {"get_percentiles", "get_fit"}
    assert all(r["expected"] for r in rows)


class _FullFakeApi:
    def pct(self, region, period, p):
        return 1000.0

    def fit(self, region, ym, key):
        return 0.5

    def window(self, policy_id, months, row):
        return 1.0, 2.0

    def get(self, path, params=None):
        return []
