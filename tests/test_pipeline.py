"""API·Airflow 없이 핵심 로직 검증 (SQLite + 가짜 응답).

실행: PYTHONPATH=src python tests/test_pipeline.py   (pytest로도 실행 가능)
"""
import csv
import os
import tempfile

import numpy as np
import pandas as pd

from apt_pipeline import config, jobs, policies
from apt_pipeline.api import ApiError, parse_items
from apt_pipeline.db import Database
from apt_pipeline.fitting import (compare_decomposition, compare_windows, decompose_log_variance, fit_sample,
                                  histogram_mids, ols_powerlaw, window_summary)
from apt_pipeline.legacy_loader import LEGACY_COLUMNS, read_legacy_csv
from apt_pipeline.records import assign_ids


def item(amount, day, floor="5", cdeal="", area="84.97", apt="테스트아파트"):
    return f"""<item><aptDong></aptDong><aptNm>{apt}</aptNm><aptSeq>11680-1</aptSeq>
<buildYear>2005</buildYear><cdealDay>{'25.02.01' if cdeal else ''}</cdealDay>
<cdealType>{cdeal}</cdealType><dealAmount>{amount}</dealAmount><dealDay>{day}</dealDay>
<dealMonth>1</dealMonth><dealYear>2025</dealYear><excluUseAr>{area}</excluUseAr>
<floor>{floor}</floor><jibun>123</jibun><sggCd>11680</sggCd><umdNm>대치동</umdNm></item>"""


def response(items, total=None):
    total = len(items) if total is None else total
    return (f"<response><header><resultCode>000</resultCode><resultMsg>OK</resultMsg></header>"
            f"<body><items>{''.join(items)}</items><numOfRows>1000</numOfRows>"
            f"<pageNo>1</pageNo><totalCount>{total}</totalCount></body></response>")


def temp_db():
    path = os.path.join(tempfile.mkdtemp(), "t.db")
    return Database(f"sqlite:///{path}")


def test_parse_items_and_price_per_pyeong():
    recs, total, n = parse_items(response([item("250,000", "3"), item("190,000", "10", floor="")]))
    assert total == 2 and n == 2 and len(recs) == 2
    r = recs[0]
    assert r["price"] == 250000 and r["deal_date"] == "2025-01-03"
    assert abs(r["price_per_pyeong"] - 250000 / (84.97 / config.PYEONG)) < 0.01
    assert recs[1]["floor"] is None          # 빈 필드가 있어도 칸이 밀리지 않음


def test_api_error_raises():
    bad = ("<OpenAPI_ServiceResponse><cmmMsgHeader><returnAuthMsg>SERVICE_KEY_IS_NOT_REGISTERED_ERROR"
           "</returnAuthMsg><returnReasonCode>30</returnReasonCode></cmmMsgHeader></OpenAPI_ServiceResponse>")
    try:
        parse_items(bad)
    except ApiError as e:
        assert "30" in str(e)
    else:
        raise AssertionError("오류 응답인데 예외가 안 남")


def test_duplicate_deals_kept():
    recs, _, _ = parse_items(response([item("100,000", "5")] * 2))
    ids = [r["deal_id"] for r in assign_ids(recs)]
    assert len(set(ids)) == 2                 # 똑같은 거래 2건도 둘 다 보존


def test_upsert_updates_cancellation():
    db = temp_db()
    first = assign_ids(parse_items(response([item("100,000", "5"), item("120,000", "6")]))[0])
    db.upsert_deals(first)
    # 다음 날 재수집: 1건은 해제됨, 1건은 늦게 신고된 신규 거래
    second = assign_ids(parse_items(response(
        [item("100,000", "5", cdeal="O"), item("120,000", "6"), item("130,000", "7")]))[0])
    db.upsert_deals(second)
    df = db.query("SELECT price, cdeal_type FROM deals ORDER BY price")
    assert len(df) == 3                                     # 중복 없이 3건
    assert df.loc[df.price == 100000, "cdeal_type"].item() == "O"   # 해제 반영
    assert len(db.month_prices("2025-01")) == 2             # 해제 건은 피팅에서 제외


def test_fitting_recovers_alpha():
    rng = np.random.default_rng(0)
    x = (rng.pareto(2.0, 5000) + 1) * 2000                  # 실제 α = 3
    row = fit_sample(x)
    assert abs(row["pl_tail_frac"] - 0.05) < 0.005           # 꼬리 = 상위 5%
    assert abs(row["pl_alpha"] - 3.0) < 0.35                 # MLE (꼬리 250개)
    assert row["ols_alpha"] is not None                      # 기존 OLS 방식도 계산
    assert 0 < row["gini"] < 1


def test_lognormal_data_not_called_powerlaw():
    rng = np.random.default_rng(1)
    row = fit_sample(rng.lognormal(8, 0.5, 5000))
    # 몸통(하위 95%)만으로 잘린 log-normal을 맞춰도 원래 μ, σ를 복원해야 함
    assert abs(row["ln_mu"] - 8) < 0.03 and abs(row["ln_sigma"] - 0.5) < 0.03
    assert row["ln_ks"] < 0.03
    assert not (row["lr_r"] > 0 and row["lr_p"] < 0.1)      # power-law 우세로 판정하면 안 됨


def test_tail_histogram_midpoints_and_ols():
    rng = np.random.default_rng(4)
    tail = (rng.pareto(3.0, 2000) + 1) * 10000               # 꼬리만, 실제 α = 4
    mids, dens = histogram_mids(tail, 60)
    w = mids[1] - mids[0]
    assert np.isclose(mids[0], tail.min() + w / 2)           # 점 = 구간 가운데
    assert np.isclose((dens * w).sum(), 1.0)                 # 꼬리 안에서 밀도 합 1
    a, c, _, _, used = ols_powerlaw(tail)
    assert 3.0 < a < 4.5 and used.all()
    xmax = np.percentile(tail, 80)
    _, _, m, _, used = ols_powerlaw(tail, xmax=xmax)
    assert (m[used] <= xmax).all() and (m[~used] > xmax).all()   # 상한 넘는 구간만 제외


def test_small_sample_skips_fit():
    row = fit_sample(np.arange(1, 10, dtype=float))
    assert row == {"n": 9}


def test_legacy_csv_seoul_only():
    d = tempfile.mkdtemp()
    path = os.path.join(d, "201904.csv")
    rows = []
    for sgg, amt in [("11680", "  95,000"), ("26110", "  30,000"), ("11110", " 깨진값")]:
        r = {c: "" for c in LEGACY_COLUMNS}
        r.update({"거래금액": amt, "건축년도": "2000", "년": "2019", "월": "4", "일": "12",
                  "법정동": " 대치동", "법정동본번코드": "0123", "법정동부번코드": "0000",
                  "법정동시군구코드": sgg, "아파트": "은마", "전용면적": "76.79"})
        rows.append([r[c] for c in LEGACY_COLUMNS])
    # 기존 코드의 pandas.to_csv처럼 쉼표 있는 값은 따옴표로 감싸서 저장
    with open(path, "w", encoding="cp949", newline="") as f:
        csv.writer(f).writerows(rows)
    recs, dropped = read_legacy_csv(path)
    assert len(recs) == 1 and dropped == 1                  # 부산 제외, 깨진 행 제외
    assert recs[0]["jibun"] == "123" and recs[0]["source"] == "legacy"


def test_end_to_end_collect_check_fit():
    db = temp_db()
    rng = np.random.default_rng(2)

    def fake_fetch(lawd_cd, deal_ymd):
        n = 120
        area = 84.97
        prices = rng.lognormal(np.log(3000), 0.45, n) * area / config.PYEONG
        items = [item(f"{int(p):,}", str(i % 28 + 1), apt=f"단지{i}")
                 .replace("<sggCd>11680", f"<sggCd>{lawd_cd}")
                 .replace("<dealMonth>1<", f"<dealMonth>{int(deal_ymd[4:])}<")
                 for i, p in enumerate(prices)]
        return assign_ids(parse_items(response(items))[0])

    months = ["2025-01", "2025-02"]
    results = [jobs.collect(j["lawd_cd"], j["ym"], db=db, fetch=fake_fetch)
               for j in jobs.plan_jobs(months)]
    assert len(results) == 50
    by_month = jobs.quality_check(results, required_months=months[:1], db=db)
    assert by_month["2025-01"] == 25 * 120
    out = jobs.refit("2025-01", db=db)
    assert out["n"] == 3000 and out["ln_sigma"] > 0.3          # 단지명이 모두 달라 단지 3000개
    fits = db.query("SELECT region FROM fit_params WHERE ym = ?", ("2025-01",))
    assert len(fits) == 26                                  # 서울 전체 + 25개 구
    gu = db.query("SELECT * FROM fit_params WHERE ym = ? AND region = ?", ("2025-01", "11680")).iloc[0]
    assert gu["n"] == 120 and gu["gini"] > 0 and gu["ln_sigma"] is None   # 구는 피팅하지 않음


def test_quality_check_fails_on_empty_month():
    db = temp_db()
    try:
        jobs.quality_check([{"lawd_cd": "11110", "ym": "2025-01", "n": 0}],
                           required_months=["2025-01"], db=db)
    except ValueError as e:
        assert "0건" in str(e)
    else:
        raise AssertionError("0건인데 통과됨")


def test_numpy_values_become_python():
    from apt_pipeline.db import _py
    v = _py(np.float64(0.25))
    assert type(v) is float and repr(v) == "0.25"           # 'np.float64(0.25)'가 아님
    assert _py(np.int64(3)) == 3 and type(_py(np.int64(3))) is int
    assert _py(float("nan")) is None


def test_complex_average_is_unit():
    db = temp_db()
    bulk = [item("50,000", str(d % 28 + 1), area="16.48", apt="일괄단지") for d in range(30)]
    normal = [item(f"{100000 + i * 1000:,}", "5", apt=f"단지{i}") for i in range(10)]
    db.upsert_deals(assign_ids(parse_items(response(bulk + normal))[0]))
    c = db.month_complexes("2025-01")
    assert len(c) == 11                                        # 거래 40건 → 단지 11개
    assert c.loc[c.apt_nm == "일괄단지", "n_deals"].item() == 30
    from apt_pipeline import service
    rows = service.complexes("서울", "2025-01", db=db)
    assert len(rows) == 11 and rows[0]["price_per_pyeong"] <= rows[-1]["price_per_pyeong"]


def test_service_queries():
    from apt_pipeline import service
    db = temp_db()
    db.upsert_fits([dict(ym=ym, region=r, n=100, gini=0.3, ln_mu=8.0, ln_sigma=0.45,
                         ols_alpha=3.2, pl_alpha=float("nan"), updated_at="t")
                    for ym in ("2026-09", "2026-10") for r in ("11000", "11680")])
    db.upsert_fits([dict(ym="2026-10", region="11000", n=100, ln_mu=8.0, ln_sigma=0.45, ols_alpha=3.2,
                         pl_alpha=4.9, pl_alpha_se=0.33, updated_at="t")])
    seoul = service.fit("서울", "2026-10", db=db)
    assert (seoul["alpha"], seoul["alpha_se"], seoul["alpha_ols"]) == (4.9, 0.33, 3.2)  # alpha = 상위 5% 고정 MLE
    assert "alpha_mle" not in seoul
    out = service.fit("강남구", "2026-10", db=db)
    assert out["region_code"] == "11680" and out["sigma"] == 0.45 and out["alpha"] is None
    assert service.fit("11000", "2026-09", db=db)["region"] == "서울 전체"
    assert len(service.trend("서울", start="2026-10", db=db)) == 1
    assert service.latest(db=db)["ym"] == "2026-10"
    assert service.months("강남구", db=db) == ["2026-09", "2026-10"]
    assert out["median_price"] == round(2980.96)
    try:
        service.fit("없는구", "2026-10", db=db)
    except service.NotFound:
        pass
    else:
        raise AssertionError


def test_compare_legacy_flags_truncation():
    from apt_pipeline import compare_legacy
    d = tempfile.mkdtemp()
    rows = []
    # 노원 999건(잘림) · 강남 3건(일치) · 송파 2건(API 없음), 날짜 칸은 10일 구간 형식
    for sgg, n in [("11350", 999), ("11680", 3), ("11710", 2)]:
        for _ in range(n):
            r = {c: "" for c in LEGACY_COLUMNS}
            r.update({"거래금액": "50,000", "년": "2016", "월": "6", "일": "1~10",
                      "법정동시군구코드": sgg, "전용면적": "84.9"})
            rows.append([r[c] for c in LEGACY_COLUMNS])
    with open(os.path.join(d, "201606.csv"), "w", encoding="cp949", newline="") as f:
        csv.writer(f).writerows(rows)

    db = temp_db()
    recs = [item("50,000", str(i % 28 + 1), apt=f"단지{i}").replace("<dealMonth>1<", "<dealMonth>6<")
            .replace("<dealYear>2025<", "<dealYear>2016<") for i in range(1200)]
    nowon = parse_items(response(recs))[0]
    for r in nowon:
        r["sgg_cd"] = "11350"
    gangnam = parse_items(response(recs[:3]))[0]
    db.upsert_deals(assign_ids(nowon) + assign_ids(gangnam))

    out = compare_legacy.main(d, os.path.join(d, "out.csv"), db=db).set_index("sgg_cd")
    assert out.loc["11350", "status"] == "CSV 잘림" and out.loc["11350", "api_n"] == 1200
    assert out.loc["11680", "status"] == "일치"
    assert out.loc["11710", "status"] == "API 없음"


def test_month_add():
    assert jobs.month_add("2025-01", -1) == "2024-12"
    assert jobs.month_add("2024-12", 1) == "2025-01"


def _p(date, targets=()):
    return policies.Policy("t", "테스트", date, "대출", targets)


def test_policy_window_excludes_policy_month():
    before, after = policies.windows(_p("2019-12-16"), 6)
    assert before == ["2019-06", "2019-07", "2019-08", "2019-09", "2019-10", "2019-11"]
    assert after == ["2020-01", "2020-02", "2020-03", "2020-04", "2020-05", "2020-06"]


def test_policy_window_after_not_clipped():
    # 창 계산 자체는 자르지 않는다. 잘라내기는 화면에서 available 월과 교집합으로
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


def test_range_complexes_one_value_per_complex():
    db = temp_db()
    recs = []
    for month, amt in [("1", "100,000"), ("2", "200,000"), ("3", "900,000")]:
        recs += parse_items(response([item(amt, "5")]).replace("<dealMonth>1<", f"<dealMonth>{month}<"))[0]
    cancelled = parse_items(response([item("500,000", "6", cdeal="O")])
                            .replace("<dealMonth>1<", "<dealMonth>2<"))[0]
    db.upsert_deals(assign_ids(recs) + assign_ids(cancelled))
    df = db.range_complexes("2025-01", "2025-02")
    assert len(df) == 1 and df["n_deals"].item() == 2           # 3월·해제 건 제외, 단지 하나
    expect = (100000 + 200000) / 2 / (84.97 / config.PYEONG)
    assert abs(df["price_per_pyeong"].item() - expect) < 0.01
    assert len(db.month_complexes("2025-03")) == 1              # 기존 함수 동작 유지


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


def test_range_complexes_only_listed_months():
    db = temp_db()
    recs = []
    for month, amt in [("1", "100,000"), ("2", "900,000"), ("3", "300,000")]:
        recs += parse_items(response([item(amt, "5")]).replace("<dealMonth>1<", f"<dealMonth>{month}<"))[0]
    db.upsert_deals(assign_ids(recs))
    df = db.range_complexes("2025-01", "2025-03", months=["2025-01", "2025-03"])   # 2월은 창에서 빠진 달
    assert df["n_deals"].item() == 2
    expect = (100000 + 300000) / 2 / (84.97 / config.PYEONG)
    assert abs(df["price_per_pyeong"].item() - expect) < 0.01


def test_effective_windows_drops_missing_months():
    p = _p("2019-12-16")
    avail = ["2019-06", "2019-07", "2019-09", "2019-10", "2019-11", "2020-01", "2020-02"]
    wb, wa = policies.effective_windows(p, 6, avail)
    assert wb == ["2019-06", "2019-07", "2019-09", "2019-10", "2019-11"]   # 가운데 2019-08 빠짐
    assert wa == ["2020-01", "2020-02"]


def test_unmatched_targets_reported():
    df = pd.DataFrame({"sgg_cd": ["11680", "11200"], "umd_nm": ["대치동", "성수동1가"]})
    p = _p("2021-04-27", (("11680", "대치동"), ("11200", "성수동"), "11650"))
    assert policies.unmatched_targets(df, p) == [("11200", "성수동"), "11650"]
    assert policies.unmatched_targets(df, _p("2025-10-20")) == []


def test_complete_months_drops_current_month():
    assert policies.complete_months(["2026-09", "2026-10", "2026-11"], "2026-11") == ["2026-09", "2026-10"]


def test_effective_windows_balanced_lengths():
    p = _p("2026-05-10")
    avail = policies.month_range("2025-01", "2026-07")              # 이후 창은 2개월만 있음
    wb, wa = policies.effective_windows(p, 6, avail, balance=True)
    assert wa == ["2026-06", "2026-07"]
    assert wb == ["2026-03", "2026-04"]                              # 시행 직전 2개월로 맞춤
    wb, wa = policies.effective_windows(p, 6, avail)                 # 기본: 맞추지 않음
    assert len(wb) == 6 and len(wa) == 2


def test_policies_by_month_groups_same_month():
    g = policies.by_month("2025-01", "2025-12")
    assert [q.id for q in g["2025-10"]] == ["loan_2025_10", "lhz_2025_10"]
    assert list(g) == ["2025-03", "2025-06", "2025-10"]


def test_decompose_log_variance_sums_to_total():
    rng = np.random.default_rng(3)
    rows = []
    for g, gmu in (("11680", 8.6), ("11350", 7.6)):
        for dong, dmu in (("A동", 0.1), ("B동", -0.1)):
            for v in rng.normal(gmu + dmu, 0.2, 200):
                rows.append((g, dong, np.exp(v)))
    df = pd.DataFrame(rows, columns=["sgg_cd", "umd_nm", "price_per_pyeong"])
    r = decompose_log_variance(df)
    l = np.log(df["price_per_pyeong"])
    assert abs(r["total"] - l.var(ddof=0)) < 1e-12
    assert abs(r["total"] - (r["between_gu"] + r["between_dong"] + r["within_dong"])) < 1e-12
    assert abs(r["between_gu"] - 0.25) < 0.02            # 구 평균 차이 1.0 → 분산 0.25
    assert abs(r["between_dong"] - 0.01) < 0.005          # 동 평균 ±0.1 → 0.01
    assert abs(r["within_dong"] - 0.04) < 0.008           # 단지 σ 0.2 → 0.04


def test_compare_decomposition_rows():
    a = pd.DataFrame({"sgg_cd": ["1", "1", "2", "2"], "umd_nm": ["a", "b", "c", "c"],
                      "price_per_pyeong": [100.0, 100.0, 400.0, 400.0]})
    t = compare_decomposition(a, a.iloc[:0])
    assert list(t.columns) == ["이전", "이후", "차이"]
    assert abs(t.loc["구 간 비중", "이전"] - 1.0) < 1e-12
    assert np.isnan(t.loc["log 분산 (전체)", "이후"]) and np.isnan(t.loc["log 분산 (전체)", "차이"])


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("통과:", t.__name__)
    print(f"전체 {len(tests)}개 통과")


def test_policy_list_service():
    from apt_pipeline import service
    out = service.policy_list()
    assert len(out) == len(policies.POLICIES)
    p = next(x for x in out if x["id"] == "lhz_2025_03")
    assert p["kind"] == "토허제" and "강남구" in p["targets"] and p["ym"] == "2025-03"
    assert next(x for x in out if x["id"] == "loan_2019_12")["targets"] == []
    dong = next(x for x in out if x["id"] == "lhz_2020_06")["targets"]
    assert "강남구 대치동" in dong and "송파구 잠실동" in dong


def _deals(db, rows):
    """rows: (거래일, 구 코드, 단지명, 평당가격). 테스트용 거래를 바로 넣는다."""
    db.upsert_deals([dict(deal_id=f"t{i}", deal_date=d, sgg_cd=s, umd_nm="테스트동", apt_nm=a,
                          area_m2=84.97, price=1, price_per_pyeong=ppp, source="api")
                     for i, (d, s, a, ppp) in enumerate(rows)])


def test_percentiles_month_and_year():
    from apt_pipeline import service
    db = temp_db()
    _deals(db, [("2025-01-05", "11680", "A", 1000), ("2025-01-06", "11680", "B", 2000),
                ("2025-01-07", "11680", "C", 3000), ("2025-02-03", "11680", "C", 4000),
                ("2025-01-08", "11650", "D", 9000)])          # 서초구 단지는 강남구에 안 들어감
    m = service.percentiles("강남구", "2025-01", ps=(50,), db=db, today_ym="2026-12")
    assert m["basis"] == "월" and m["n_complexes"] == 3 and m["percentiles"]["50"] == 2000.0
    assert m["complete"] is True and m["unit"] == "만원/평"
    y = service.percentiles("강남구", "2025", ps=(50, 99.7), db=db, today_ym="2026-12")
    assert y["basis"] == "연" and y["n_complexes"] == 3 and y["months_with_data"] == 2
    assert y["percentiles"]["50"] == 2000.0                    # C는 연평균 3500 → 중앙 B
    assert set(y["percentiles"]) == {"50", "99.7"}
    assert (y["start_ym"], y["end_ym"]) == ("2025-01", "2025-02")
    assert service.percentiles("서울", "2025-01", ps=(50,), db=db, today_ym="2026-12")["n_complexes"] == 4


def test_percentiles_missing_period_404():
    from apt_pipeline import service
    db = temp_db()
    _deals(db, [("2025-01-05", "11680", "A", 1000)])
    for region, period in (("서울", "2010"), ("서울", "2027-01"), ("서초구", "2025-01")):
        try:
            service.percentiles(region, period, db=db)
        except service.NotFound as e:
            assert "2025-01" in str(e)                          # 데이터가 있는 기간을 알려 줌
        else:
            raise AssertionError(period)
    for bad in ("2025-13", "25-01", "2025-1"):
        try:
            service.percentiles("서울", bad, db=db)
        except ValueError:
            pass
        else:
            raise AssertionError(bad)


def test_percentiles_incomplete_year_flag():
    from apt_pipeline import service
    db = temp_db()
    _deals(db, [(f"2024-{m:02d}-10", "11680", "A", 1000 + m) for m in range(1, 13)]
               + [("2025-01-10", "11680", "A", 2000), ("2025-02-10", "11680", "A", 2100)])
    full = service.percentiles("강남구", "2024", ps=(50,), db=db, today_ym="2026-12")
    assert full["complete"] is True and full["months_with_data"] == 12
    part = service.percentiles("강남구", "2025", ps=(50,), db=db, today_ym="2026-12")
    assert part["complete"] is False and part["months_with_data"] == 2
    # 신고 기한(30일) 때문에 다음 달이 끝나야 완성: 3월 기준으로 1월까지 완성, 2월은 미완성
    # 연 단위는 미완성 달을 빼고, 월 단위는 값을 주되 미완성으로 표시
    now = service.percentiles("강남구", "2025", ps=(50,), db=db, today_ym="2025-03")
    assert now["months_with_data"] == 1 and now["end_ym"] == "2025-01" and now["percentiles"]["50"] == 2000.0
    cur = service.percentiles("강남구", "2025-02", ps=(50,), db=db, today_ym="2025-03")
    assert cur["complete"] is False and cur["percentiles"]["50"] == 2100.0
    assert service.percentiles("강남구", "2025-01", ps=(50,), db=db, today_ym="2025-03")["complete"] is True
    assert service.last_complete_month("2026-12") == "2026-10"


def _seoul_fits(db, months):
    db.upsert_fits([dict(ym=m, region="11000", n=100, gini=0.3, ln_mu=8.0, ln_sigma=0.45,
                         ols_alpha=3.2, pl_alpha=float("nan"), updated_at="t") for m in months])


def test_policy_window_matches_dashboard_rule():
    from apt_pipeline import service
    db = temp_db()
    _seoul_fits(db, policies.month_range("2024-12", "2025-12"))
    _deals(db, [("2025-01-05", "11680", "A", 1000), ("2025-02-05", "11680", "B", 2000),
                ("2025-05-05", "11650", "C", 3000), ("2025-06-28", "11650", "X", 9999),   # 시행 월 거래는 빠짐
                ("2025-08-05", "11680", "A", 1500), ("2025-12-05", "11710", "D", 2500)])
    out = service.policy_window("loan_2025_06", 6, db=db, today_ym="2026-12")
    assert out["policy"]["id"] == "loan_2025_06" and out["months"] == 6
    assert out["before"] == policies.month_range("2024-12", "2025-05")
    assert out["after"] == policies.month_range("2025-07", "2025-12")
    assert out["rows"]["단지 수"] == {"이전": 3, "이후": 2, "차이": -1}
    assert out["rows"]["중위가격"]["이전"] == 2000.0 and out["units"]["중위가격"] == "만원/평"
    assert "loan_2025_10" in {q["id"] for q in out["overlapping"]}
    # 이후 창이 3개월뿐이면 이전 창도 시행 월에 가까운 3개월로 맞춘다
    short = service.policy_window("loan_2025_06", 6, db=db, today_ym="2025-10")
    assert short["after"] == ["2025-07", "2025-08", "2025-09"]
    assert short["before"] == ["2025-03", "2025-04", "2025-05"] and "3개월" in short["note"]


def test_policy_window_after_not_available():
    from apt_pipeline import service
    db = temp_db()
    _seoul_fits(db, policies.month_range("2025-04", "2025-11"))
    out = service.policy_window("lhz_2025_10", 6, db=db, today_ym="2025-11")
    assert out["rows"] == {} and "이후 창 데이터가 아직 없습니다" in out["note"]


def test_policy_window_bad_input():
    from apt_pipeline import service
    db = temp_db()
    _seoul_fits(db, ["2025-01"])
    for bad in (3, 0, 24):
        try:
            service.policy_window("loan_2025_06", bad, db=db)
        except ValueError:
            pass
        else:
            raise AssertionError(bad)
    try:
        service.policy_window("없는정책", 6, db=db)
    except service.NotFound as e:
        assert "loan_2025_06" in str(e)                       # 가능한 id를 알려 줌
    else:
        raise AssertionError
