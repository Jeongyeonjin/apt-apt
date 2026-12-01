"""선행연구(Kim et al. 2017)와 같은 방식으로 오차를 붙여 판정: 모수 ± → 오차 전파 → ± 범위가 겹치나.

입력: 단지-월 평균 평당가격 CSV (ym, sgg_cd, umd_nm, apt_nm, ppp, n)
실행: python analysis/kim2017_paper_errors.py <csv> [출력 폴더]

논문이 한 것
  - 모수 b, λ, r에 ±를 붙임 (b는 "예측값 변화율 (z′ − z)/z의 평균")
  - 모형 값의 ±는 오차 전파 (예: α = 1.8 ± 0.7 은 b, λ, r의 ±를 편미분으로 합친 값과 같다)
  - 데이터 α의 ±는 power-law 직선 피팅에서 나온 오차 (1993년 1.00 ± 0.01)
  - 판정: 모형 ± 범위와 데이터 ± 범위가 겹치면 "오차 범위 안에서 일치"
여기서
  - 모수: 월별 값(이웃한 두 달마다 하나, 11개)의 평균 ± 표준오차(표준편차/√11). 논문은 ± 계산법을 적지 않아 표준오차로 둠
  - r = 그해 첫 거래 (논문 정의: 그 회계연도의 첫 예측). 표는 해마다 1월부터, 그해 안에서 직전 거래가로 채움
  - b 두 가지: 월 평균(2019 코드, 거래 없는 달의 0% 포함) / 거래 1번당(논문 정의: 가격이 바뀐 거래들의 변화율 평균)
  - c: 실제 거래가 있었던 달끼리 회귀로 한 번에 구한 값. 논문처럼 c에는 ±를 붙이지 않고 고정
  - 데이터 α: 꼬리 누적분포 OLS 기울기 ± 표준오차
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kim2017_replication import CX, TAILS, monthly_table  # noqa: E402
from three_markets import yearly_complexes  # noqa: E402


def alpha_err(b, sb, lam, slam, r, sr, c=0.0):
    """α = [ln(1 − c²/2) + ln(1 + r/λ)] / ln(1 + b) 와 오차 전파한 ± (c=0이면 식 16)."""
    if not (b > 0 and lam > 0) or c * c >= 2:
        return np.nan, np.nan
    B = np.log(1 + b)
    top = np.log(1 - c * c / 2) + np.log(1 + r / lam)
    a = top / B
    d_r = 1 / ((lam + r) * B)
    d_lam = -r / (lam * (lam + r) * B)
    d_b = -top / (B * B * (1 + b))
    return a, np.sqrt((d_r * sr) ** 2 + (d_lam * slam) ** 2 + (d_b * sb) ** 2)


def check_paper():
    """논문 숫자로 검산: 꼬리 α = 1.8 ± 0.7."""
    a, s = alpha_err(0.30, 0.05, 9.3e-3, 2.6e-3, 5.4e-3, 2.0e-3)
    a2, _ = alpha_err(0.30, 0.05, 9.3e-3, 2.6e-3, 5.4e-3, 2.0e-3, c=0.58)
    print(f"검산(논문 꼬리 모수): 식16 α = {a:.2f} ± {s:.2f} (논문 1.8 ± 0.7), c=0.58 넣으면 {a2:.2f} (논문 ≈ 1.1)")


def monthly_params(P):
    """이웃한 두 달마다 b(월 평균), b(거래 1번당), λ, r와 회귀 c."""
    n = len(P)
    a, nx = P[:, :-1], P[:, 1:]
    both = ~np.isnan(a) & ~np.isnan(nx)
    upd = both & (nx != a)
    with np.errstate(invalid="ignore", divide="ignore"):
        g = (nx - a) / a
        b_month = np.nanmean(np.where(both, g, np.nan), axis=0)
        b_trade = np.nanmean(np.where(upd, g, np.nan), axis=0)
    lam = upd.sum(0) / n
    r = (np.isnan(a) & ~np.isnan(nx)).sum(0) / n
    return b_month, b_trade, lam, r, a, nx, upd


def mean_se(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return v.mean(), v.std(ddof=1) / np.sqrt(len(v))


def c_ols(P, a, nx, upd, b):
    zbar = np.nanmean(P, axis=0)[:-1]
    num, den = nx - (1 + b) * a, zbar - a
    return (num[upd] * den[upd]).sum() / (den[upd] ** 2).sum()


def alpha_fit(x, lo_q, hi_q):
    """꼬리 누적분포 OLS 기울기 ± 표준오차 (논문: error bars estimated from the power-law fit)."""
    x = np.sort(x)
    n = len(x)
    ccdf = (n - np.arange(n)) / n
    m = (x >= np.quantile(x, lo_q)) & (x <= np.quantile(x, hi_q))
    coef, cov = np.polyfit(np.log10(x[m]), np.log10(ccdf[m]), 1, cov=True)
    return -coef[0], np.sqrt(cov[0, 0])


def overlap(a, sa, d, sd):
    if not (np.isfinite(a) and np.isfinite(sa)):
        return np.nan
    return bool(max(a - sa, d - sd) <= min(a + sa, d + sd))


def main(csv, out="analysis/kim2017_replication"):
    os.makedirs(out, exist_ok=True)
    check_paper()
    mdf = monthly_table(csv)
    ydf = yearly_complexes(csv)
    months = sorted(mdf.ym.unique())
    raw = mdf.pivot_table(index=CX, columns="ym", values="ppp").reindex(columns=months)
    rows = []
    for yr, yd in ydf.groupby("year"):
        if yr == int(months[0][:4]):
            continue
        x = yd.ppp.to_numpy()
        table = raw[[f"{yr}-{m:02d}" for m in range(1, 13)]].ffill(axis=1)
        for name, (lo_q, hi_q) in TAILS.items():
            ids = yd[(yd.ppp >= np.quantile(x, lo_q)) & (yd.ppp <= np.quantile(x, hi_q))].set_index(CX).index
            P = table.reindex(ids).to_numpy(float)
            b_m, b_t, lam_t, r_t, a, nx, upd = monthly_params(P)
            lam, slam = mean_se(lam_t)
            r, sr = mean_se(r_t)
            d, sd = alpha_fit(x, lo_q, hi_q)
            for bname, bt in (("월 평균 (2019 코드)", b_m), ("거래 1번당 (논문)", b_t)):
                b, sb = mean_se(bt)
                c = c_ols(P, a, nx, upd, b)
                a16, s16 = alpha_err(b, sb, lam, slam, r, sr)
                a18, s18 = alpha_err(b, sb, lam, slam, r, sr, c)
                rows.append(dict(b_def=bname, tail=name, year=yr, b_pct=100 * b, sb_pct=100 * sb, lam=lam, slam=slam,
                                 r=r, sr=sr, alpha_16=a16, se_16=s16, c=c, alpha_18=a18, se_18=s18,
                                 alpha_fit=d, se_fit=sd, ok_16=overlap(a16, s16, d, sd), ok_18=overlap(a18, s18, d, sd)))
    res = pd.DataFrame(rows)
    res.round(4).to_csv(f"{out}/paper_errors.csv", index=False)

    pd.set_option("display.width", 240)
    for bname in res.b_def.unique():
        for name in TAILS:
            t = res[(res.b_def == bname) & (res["tail"] == name)]
            print(f"\n== b: {bname} | 꼬리: {name} ==")
            out_t = pd.DataFrame({
                "연도": t.year, "b(%)": t.apply(lambda s: f"{s.b_pct:.2f}±{s.sb_pct:.2f}", axis=1),
                "λ": t.apply(lambda s: f"{s.lam:.3f}±{s.slam:.3f}", axis=1),
                "r": t.apply(lambda s: f"{s.r:.4f}±{s.sr:.4f}", axis=1),
                "식16 α": t.apply(lambda s: f"{s.alpha_16:.2f}±{s.se_16:.2f}" if np.isfinite(s.alpha_16) else "식 불가", axis=1),
                "c": t.c.round(3),
                "식18 α": t.apply(lambda s: f"{s.alpha_18:.2f}±{s.se_18:.2f}" if np.isfinite(s.alpha_18) else "식 불가", axis=1),
                "피팅 α": t.apply(lambda s: f"{s.alpha_fit:.2f}±{s.se_fit:.2f}", axis=1),
                "겹침16": t.ok_16, "겹침18": t.ok_18})
            print(out_t.to_string(index=False))
            print(f"± 범위 겹침: 식16 {int((t.ok_16 == True).sum())}/{len(t)}년, 식18 {int((t.ok_18 == True).sum())}/{len(t)}년")  # noqa: E712


if __name__ == "__main__":
    main(*sys.argv[1:])
