"""선행연구(Kim, Kim, Ahn, Choi 2017, PLoS ONE e0177071) 방식 그대로 꼬리 α를 모형으로 예측해 데이터와 비교.

입력: 단지-월 평균 평당가격 CSV (ym, sgg_cd, umd_nm, apt_nm, ppp, n)
실행: python analysis/kim2017_replication.py <csv> [출력 폴더]

논문 식
  식 16 (상호작용 없음)  α     = ln(1 + r/λ) / ln(1 + b)
  식 18 (상호작용 c)    α_int = [ln(1 − c²/2) + ln(1 + r/λ)] / ln(1 + b)
  c (논문)              z_{i+1} − z_i = b z_i + c (z̄ − z_i)  →  c = [z_{i+1} − (1+b) z_i] / (z̄ − z_i), 평균
  피팅 α                꼬리의 누적분포 1 − F(x) ~ x^−α 에 OLS (log-log 직선)

모수는 2019년 인턴 코드(updata.py, power_law_growth.py)처럼 꼬리 단지 × 월 평당가격 표에서 구하고,
거래가 없는 달은 직전 거래가로 채운다(1월 1,000 → 9월까지 거래 없음 → 2~8월 1,000). 이웃한 두 달마다
  b_t = 두 달 다 값이 있는 단지의 (다음 달 − 이번 달) / 이번 달 평균  (채운 달의 0% 포함)
  λ_t = 두 달 다 값이 있고 가격이 바뀐 단지 수 / 꼬리 단지 수        (실제 새 거래)
  r_t = 이번 달엔 빈칸이고 다음 달에 값이 생긴 단지 수 / 꼬리 단지 수
연간 값: b, λ = 중앙값, r = 평균 (power_law_growth.py와 같음)

r의 '새로 생김'을 무엇으로 볼지 두 가지
  그해 첫 거래 (논문)  표를 해마다 1월부터 새로 시작(그해 안에서만 채움). 논문 정의 "그 회계연도에 그 기업에 낸 첫 예측"에 대응
  처음 등장 (2011~)    2011-01부터 이어진 표(전년 12월 값 포함). 2011년 이후 처음 거래된 단지만 '새로 생김' (대부분 신축)
c 세 가지
  c(평균)  논문 식 그대로 단지·달마다 c를 구해 평균 (분모 z̄ − z가 0에 가까운 단지 때문에 흔들림)
  c(회귀)  같은 식을 실제 거래가 있었던 달끼리 최소제곱으로 한 번에: z′ − (1+b)z = c (z̄ − z)
꼬리 세 가지: 논문(95.0~99.7% 분위), 95% 위 전부, 2019 인턴(90% 위)
통과 기준: 피팅 α가 모형 α_int(c 회귀)의 부트스트랩 95% 구간 안 (꼬리 단지를 다시 뽑아 b, λ, r, c를 다시 계산)
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from three_markets import yearly_complexes  # noqa: E402

CX = ["sgg_cd", "umd_nm", "apt_nm"]
TAILS = {"논문 95~99.7%": (0.95, 0.997), "95%~ (맨 위 포함)": (0.95, 1.0), "2019 인턴 90%~": (0.90, 1.0)}
R_MODES = ("그해 첫 거래 (논문)", "처음 등장 (2011~)")
REPS = 300
RNG = np.random.default_rng(0)


def monthly_table(csv):
    df = pd.read_csv(csv, dtype={"sgg_cd": str})
    df["year"] = df.ym.str[:4].astype(int)
    df["m"] = df.ym.str[5:7].astype(int)
    full = df.groupby("year").ym.nunique()
    return df[df.year.isin(full[full == 12].index)]


def params(P):
    """P: 꼬리 단지 × 월 평당가격 (직전 거래가로 채움, 첫 거래 전은 NaN)."""
    n = len(P)
    a, nx = P[:, :-1], P[:, 1:]
    both = ~np.isnan(a) & ~np.isnan(nx)
    upd = both & (nx != a)
    with np.errstate(invalid="ignore", divide="ignore"):
        b_t = np.nanmean(np.where(both, (nx - a) / a, np.nan), axis=0)
    lam_t = upd.sum(0) / n
    r_t = (np.isnan(a) & ~np.isnan(nx)).sum(0) / n
    b, lam, r = np.nanmedian(b_t), np.median(lam_t), np.mean(r_t)

    zbar = np.nanmean(P, axis=0)[:-1]                       # 그달 꼬리 평균
    num, den = nx - (1 + b) * a, zbar - a
    with np.errstate(invalid="ignore", divide="ignore"):
        c_it = (num / den)[both]
    c_it = c_it[np.isfinite(c_it)]
    c_ols = (num[upd] * den[upd]).sum() / (den[upd] ** 2).sum() if upd.any() else np.nan
    return dict(b=b, lam=lam, r=r, c_mean=c_it.mean() if len(c_it) else np.nan, c_ols=c_ols)


def a16(b, lam, r):
    return np.log(1 + r / lam) / np.log(1 + b) if (b > 0 and lam > 0) else np.nan


def a18(b, lam, r, c):
    if not (b > 0 and lam > 0) or not np.isfinite(c) or c * c >= 2:
        return np.nan
    return (np.log(1 - c * c / 2) + np.log(1 + r / lam)) / np.log(1 + b)


def c_needed(alpha, b, lam, r):
    """α_int = alpha 가 되려면 필요한 c (c는 α를 낮추기만 하므로 모형 α가 피팅 α보다 클 때만 존재)."""
    if not (b > 0 and lam > 0):
        return np.nan
    v = 2 * (1 - np.exp(alpha * np.log(1 + b) - np.log(1 + r / lam)))
    return np.sqrt(v) if v >= 0 else np.nan


def alpha_ols(x, lo_q, hi_q):
    """논문 방식: 서울 전체 누적분포에서 꼬리 구간 점들로 log(1−F) ~ log x OLS."""
    x = np.sort(x)
    n = len(x)
    ccdf = (n - np.arange(n)) / n                           # P(X ≥ x)
    lo, hi = np.quantile(x, lo_q), np.quantile(x, hi_q)
    m = (x >= lo) & (x <= hi)
    return -np.polyfit(np.log10(x[m]), np.log10(ccdf[m]), 1)[0]


def ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) > REPS * .5 else (np.nan, np.nan)


def main(csv, out="analysis/kim2017_replication"):
    os.makedirs(out, exist_ok=True)
    mdf = monthly_table(csv)
    ydf = yearly_complexes(csv)
    months = sorted(mdf.ym.unique())
    raw = mdf.pivot_table(index=CX, columns="ym", values="ppp").reindex(columns=months)
    hist = raw.ffill(axis=1)
    rows = []
    for yr, yd in ydf.groupby("year"):
        if yr == int(months[0][:4]):
            continue                                        # 데이터 첫해: '처음 등장' 정의가 의미 없음
        x = yd.ppp.to_numpy()
        for mode in R_MODES:
            if mode.startswith("그해"):
                cols = [f"{yr}-{m:02d}" for m in range(1, 13)]
                table = raw[cols].ffill(axis=1)
            else:
                cols = [f"{yr - 1}-12"] + [f"{yr}-{m:02d}" for m in range(1, 13)]
                table = hist[cols]
            for name, (lo_q, hi_q) in TAILS.items():
                ids = yd[(yd.ppp >= np.quantile(x, lo_q)) & (yd.ppp <= np.quantile(x, hi_q))].set_index(CX).index
                P = table.reindex(ids).to_numpy(float)
                p = params(P)
                a_fit = alpha_ols(x, lo_q, hi_q)
                boot = []
                for _ in range(REPS):
                    q = params(P[RNG.integers(0, len(P), len(P))])
                    boot.append(a18(q["b"], q["lam"], q["r"], q["c_ols"]))
                lo_ci, hi_ci = ci(boot)
                rows.append(dict(
                    r_mode=mode, tail=name, year=yr, n_tail=len(P), b_pct=100 * p["b"], lam=p["lam"], r=p["r"],
                    alpha_16=a16(p["b"], p["lam"], p["r"]), c_mean=p["c_mean"], c_ols=p["c_ols"],
                    alpha_18_mean=a18(p["b"], p["lam"], p["r"], p["c_mean"]),
                    alpha_18_ols=a18(p["b"], p["lam"], p["r"], p["c_ols"]), ci_lo=lo_ci, ci_hi=hi_ci,
                    alpha_fit=a_fit, c_needed=c_needed(a_fit, p["b"], p["lam"], p["r"])))
    r = pd.DataFrame(rows)
    r["pass"] = (r.alpha_fit >= r.ci_lo) & (r.alpha_fit <= r.ci_hi)
    r["ratio_16"] = r.alpha_16 / r.alpha_fit
    r["ratio_18"] = r.alpha_18_ols / r.alpha_fit
    r.round(4).to_csv(f"{out}/replication.csv", index=False)

    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 30)
    show = ["year", "b_pct", "lam", "r", "alpha_16", "c_mean", "c_ols", "alpha_18_ols", "ci_lo", "ci_hi", "alpha_fit",
            "c_needed", "pass"]
    for mode in R_MODES:
        for name in TAILS:
            t = r[(r.r_mode == mode) & (r["tail"] == name)]
            print(f"\n== r: {mode} | 꼬리: {name} ==")
            print(t[show].round(3).to_string(index=False))
            within = lambda s: int((s.between(0.8, 1.25)).sum())     # noqa: E731
            print(f"통과 {int(t['pass'].sum())}/{len(t)}년 · 모형 α가 피팅 α의 ±20~25% 안: "
                  f"식16 {within(t.ratio_16)}년, 식18 {within(t.ratio_18)}년")


if __name__ == "__main__":
    main(*sys.argv[1:])
