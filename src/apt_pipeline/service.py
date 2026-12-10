"""API가 돌려줄 값을 만드는 조회 함수 (FastAPI 없이도 테스트 가능)."""
import math
import re
from datetime import date

import numpy as np

from . import config, fitting, policies
from .db import Database, to_complexes
from .jobs import month_add

NAMES = {config.SEOUL: "서울 전체", **config.SEOUL_GU}
CODES = {v: k for k, v in NAMES.items()} | {"서울": config.SEOUL}
FIELDS = {"n": "n", "gini": "gini", "sigma": "ln_sigma", "mu": "ln_mu",
          "alpha": "pl_alpha", "alpha_se": "pl_alpha_se", "alpha_ols": "ols_alpha", "tail_start": "pl_xmin",
          "lr_r": "lr_r", "lr_p": "lr_p"}


class NotFound(LookupError):
    pass


def region_code(region):
    """'강남구', '서울', '11680' 모두 받는다."""
    if region in NAMES:
        return region
    if region in CODES:
        return CODES[region]
    raise NotFound(f"지역을 찾을 수 없음: {region}")


def _clean(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return round(float(v), 4) if isinstance(v, float) else v


def _row(r):
    out = {"ym": r["ym"], "region": NAMES[r["region"]], "region_code": r["region"]}
    out.update({k: _clean(r.get(col)) for k, col in FIELDS.items()})
    out["n"] = int(out["n"]) if out["n"] is not None else None
    # 몸통 log-normal의 중앙값 exp(μ) = 대표 평당가격(만원)
    # (몸통 피팅이 발산한 달은 μ가 비정상적으로 커서 계산하지 않는다)
    mu = out["mu"]
    out["median_price"] = round(math.exp(mu)) if mu is not None and mu < 20 else None
    return out


def regions():
    return [{"code": c, "name": n} for c, n in NAMES.items()]


def fit(region, ym, db=None):
    code = region_code(region)
    df = (db or Database()).query("SELECT * FROM fit_params WHERE region = ? AND ym = ?", (code, ym))
    if df.empty:
        raise NotFound(f"{NAMES[code]} {ym} 피팅 결과 없음")
    return _row(df.iloc[0].to_dict())


def trend(region, start=None, end=None, db=None):
    code = region_code(region)
    sql, params = "SELECT * FROM fit_params WHERE region = ?", [code]
    if start:
        sql += " AND ym >= ?"; params.append(start)
    if end:
        sql += " AND ym <= ?"; params.append(end)
    df = (db or Database()).query(sql + " ORDER BY ym", tuple(params))
    if df.empty:
        raise NotFound(f"{NAMES[code]} 피팅 결과 없음")
    return [_row(r) for r in df.to_dict("records")]


def months(region, db=None):
    code = region_code(region)
    df = (db or Database()).query("SELECT ym FROM fit_params WHERE region = ? ORDER BY ym", (code,))
    if df.empty:
        raise NotFound(f"{NAMES[code]} 피팅 결과 없음")
    return df["ym"].tolist()


def complexes(region, ym, db=None):
    """피팅에 들어간 원자료: 그달 단지별 평균 평당가격 (싼 순)."""
    code = region_code(region)
    df = (db or Database()).month_complexes(ym)
    if code != config.SEOUL and not df.empty:
        df = df[df["sgg_cd"].astype(str) == code]
    if df.empty:
        raise NotFound(f"{NAMES[code]} {ym} 거래 없음")
    df = df.sort_values("price_per_pyeong")
    return [{"umd_nm": r.umd_nm, "apt_nm": r.apt_nm, "price_per_pyeong": round(float(r.price_per_pyeong), 1),
             "n_deals": int(r.n_deals)} for r in df.itertuples()]


def latest(db=None):
    df = (db or Database()).query("SELECT MAX(ym) AS ym FROM fit_params WHERE region = ?", (config.SEOUL,))
    ym = df["ym"].iloc[0]
    if ym is None:
        raise NotFound("피팅 결과 없음")
    return fit(config.SEOUL, ym, db)


def _target_name(t):
    """정책 대상 하나를 사람이 읽는 이름으로: '11680' → '강남구', ('11680', '대치동') → '강남구 대치동'."""
    return config.SEOUL_GU[t] if isinstance(t, str) else f"{config.SEOUL_GU[t[0]]} {t[1]}"


def policy_list():
    """부동산 대책 목록 (시행일 순). targets가 []이면 서울 전역."""
    return [{"id": p.id, "name": p.name, "date": p.date, "ym": p.ym, "kind": p.kind,
             "targets": [_target_name(t) for t in p.targets]} for p in policies.POLICIES]


PERIOD = re.compile(r"^\d{4}(-(0[1-9]|1[0-2]))?$")
DEFAULT_PS = (50, 90, 95, 99.7)


def _data_span(db):
    df = db.query("SELECT MIN(deal_date) AS lo, MAX(deal_date) AS hi FROM deals")
    lo, hi = df["lo"].iloc[0], df["hi"].iloc[0]
    return "거래 데이터 없음" if lo is None or lo != lo else f"데이터 기간 {str(lo)[:7]}~{str(hi)[:7]}"


def last_complete_month(today_ym=None):
    """거래 신고 기한(30일) 때문에 다음 달이 끝나야 그달 거래가 다 들어온다. 2026-12 기준 → 2026-10."""
    return month_add(today_ym or date.today().strftime("%Y-%m"), -2)


def percentiles(region, period, ps=DEFAULT_PS, db=None, today_ym=None):
    """기간 안 단지별 평균 평당가격(만원/평)의 백분위.

    period: 'YYYY-MM'(그달) 또는 'YYYY'(그해 거래로 만든 단지 평균, 미완성 달은 뺌).
    complete: 월이면 그달이 완성됐는지(last_complete_month 이하), 연이면 12개월이 모두 완성됐고 거래가 있는지.
    """
    if not PERIOD.match(period):
        raise ValueError(f"기간은 YYYY-MM 또는 YYYY: {period}")
    ps = tuple(float(p) for p in ps)
    if not ps or any(not 0 < p < 100 for p in ps):
        raise ValueError("백분위는 0보다 크고 100보다 작아야 함")
    code = region_code(region)
    db = db or Database()
    last = last_complete_month(today_ym)
    yearly = len(period) == 4
    df = db.range_prices(*((f"{period}-01", f"{period}-12") if yearly else (period, period)))
    if code != config.SEOUL:
        df = df[df["sgg_cd"].astype(str) == code]
    ym = df["deal_date"].astype(str).str[:7]
    months = sorted(set(ym))
    if yearly:
        months = [m for m in months if m <= last]
        df = df[ym.isin(months)]
    if df.empty:
        raise NotFound(f"{NAMES[code]} {period} 거래 없음 ({_data_span(db)})")
    x = to_complexes(df)["price_per_pyeong"].to_numpy(float)
    vals = np.percentile(x, ps)
    complete = (len(months) == 12 and f"{period}-12" <= last) if yearly else period <= last
    return {"region": NAMES[code], "region_code": code, "period": period,
            "basis": "연" if yearly else "월", "start_ym": months[0], "end_ym": months[-1],
            "months_with_data": len(months), "complete": bool(complete), "n_complexes": int(len(x)),
            "unit": "만원/평", "percentiles": {f"{p:g}": round(float(v), 1) for p, v in zip(ps, vals)}}


WINDOW_UNITS = {"단지 수": "곳", "꼬리 단지 수": "곳", "중위가격": "만원/평", "상위 5% 경계": "만원/평",
                "경계/중위가격": "배", "상위 5% 가격 비중": "비율 (0~1, ×100 하면 %)"}


def _num(v, label):
    if v is None or not np.isfinite(v):
        return None
    return int(round(v)) if WINDOW_UNITS.get(label) == "곳" else round(float(v), 4)


def policy_window(policy_id, months=6, db=None, today_ym=None):
    """대책 시행 전후 months개월 창의 분포 지표 (대시보드 '정책 전후 비교'와 같은 규칙, 서울 전체).

    시행 월과 진행 중인 달은 빼고, 두 창의 길이가 다르면 짧은 쪽에 맞춘다. 시점 비교일 뿐 인과 효과가 아니다.
    """
    if months not in (6, 12):
        raise ValueError("months는 6 또는 12")
    p = next((q for q in policies.POLICIES if q.id == policy_id), None)
    if p is None:
        raise NotFound(f"대책을 찾을 수 없음: {policy_id} (가능한 id: {', '.join(q.id for q in policies.POLICIES)})")
    db = db or Database()
    today_ym = today_ym or date.today().strftime("%Y-%m")
    seoul = db.query("SELECT ym FROM fit_params WHERE region = ? ORDER BY ym", (config.SEOUL,))["ym"].tolist()
    available = policies.complete_months(seoul, today_ym)
    rb, ra = policies.effective_windows(p, months, available)
    wb, wa = policies.effective_windows(p, months, available, balance=True)
    out = {"policy": {"id": p.id, "name": p.name, "date": p.date}, "months": months,
           "before": wb, "after": wa, "rows": {}, "units": WINDOW_UNITS, "note": "",
           "overlapping": [{"id": q.id, "name": q.name, "date": q.date} for q in policies.overlapping(p, months)]}
    if not wa and (not available or policies.windows(p, months)[1][0] > max(available)):
        out["note"] = "이후 창 데이터가 아직 없습니다 (시행 뒤 거래가 다 들어온 달이 없음)"
        return out
    if not wb or not wa:
        out["note"] = "이 기간 데이터가 없습니다"
        return out
    if (len(rb), len(ra)) != (months, months):
        out["note"] = (f"데이터가 있는 달은 이전 {len(rb)}/{months}개월, 이후 {len(ra)}/{months}개월이라 "
                       f"짧은 쪽에 맞춰 각각 {len(wb)}개월만 비교")
    xb, xa = (db.range_complexes(w[0], w[-1], months=w)["price_per_pyeong"].to_numpy(float) for w in (wb, wa))
    t = fitting.compare_windows(xb, xa)
    med = [float(np.median(x)) if len(x) else float("nan") for x in (xb, xa)]
    t.loc["중위가격"] = [med[0], med[1], med[1] - med[0]]
    out["rows"] = {k: {c: _num(t.loc[k, c], k) for c in ("이전", "이후", "차이")} for k in t.index}
    return out
