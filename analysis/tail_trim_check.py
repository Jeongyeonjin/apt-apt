"""맨 위를 잘라내면 power-law가 더 맞나 (선행연구는 상위 0.3%, 2019 인턴은 상위 1%를 뺐다).

입력: 단지-월 평균 평당가격 CSV (ym, sgg_cd, umd_nm, apt_nm, ppp, n)
실행: python analysis/tail_trim_check.py <csv> [출력 폴더]

위쪽을 자른 power-law vs 위쪽을 자른 log-normal, 같은 구간 [xmin, xmax]에서 비교.
trim = 0 / 0.5% / 1%: xmax = 그 분위수, 그 위 단지는 버림.
- xmin: 잘린 power-law 기준 KS 거리 최소 (Clauset 방식, 꼬리 30개 이상)
- 두 분포 모두 [xmin, xmax]로 잘린 형태로 MLE → KS D 각각, Vuong 비교 (R>0 power-law 쪽)
- α 안정성: 1% 자른 상태에서 꼬리를 상위 20% / 10% / 5%부터 잡을 때 α가 같은가 (power-law면 같아야 함)
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import optimize, stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from three_markets import yearly_complexes  # noqa: E402


def pl_nll(a, x, lo, hi):
    if a <= 1.0001:
        return np.inf
    z = lo ** (1 - a) - hi ** (1 - a)
    return -(len(x) * np.log((a - 1) / z) - a * np.log(x).sum())


def pl_fit(x, lo, hi):
    return optimize.minimize_scalar(pl_nll, bounds=(1.01, 30), args=(x, lo, hi), method="bounded").x


def pl_cdf(x, a, lo, hi):
    return (lo ** (1 - a) - x ** (1 - a)) / (lo ** (1 - a) - hi ** (1 - a))


def pl_logpdf(x, a, lo, hi):
    return np.log((a - 1) / (lo ** (1 - a) - hi ** (1 - a))) - a * np.log(x)


def ln_fit(x, lo, hi):
    lx = np.log(x)

    def nll(p):
        mu, s = p[0], np.exp(p[1])
        mass = stats.norm.cdf((np.log(hi) - mu) / s) - stats.norm.cdf((np.log(lo) - mu) / s)
        if mass <= 1e-300:
            return np.inf
        return -(stats.norm.logpdf(lx, mu, s).sum() - lx.sum() - len(x) * np.log(mass))
    best = None
    for mu0 in (lx.mean(), np.log(lo), np.log(lo) - 1):
        for s0 in (lx.std(), 0.5, 1.0):
            r = optimize.minimize(nll, [mu0, np.log(max(s0, 1e-3))], method="Nelder-Mead",
                                  options=dict(xatol=1e-6, fatol=1e-8, maxiter=4000))
            if best is None or r.fun < best.fun:
                best = r
    return best.x[0], np.exp(best.x[1])


def ln_cdf(x, mu, s, lo, hi):
    a, b = stats.norm.cdf((np.log(lo) - mu) / s), stats.norm.cdf((np.log(hi) - mu) / s)
    return (stats.norm.cdf((np.log(x) - mu) / s) - a) / (b - a)


def ln_logpdf(x, mu, s, lo, hi):
    mass = stats.norm.cdf((np.log(hi) - mu) / s) - stats.norm.cdf((np.log(lo) - mu) / s)
    return stats.norm.logpdf(np.log(x), mu, s) - np.log(x) - np.log(mass)


def ks(x, cdf):
    x = np.sort(x)
    n = len(x)
    c = cdf(x)
    return max((np.arange(1, n + 1) / n - c).max(), (c - np.arange(n) / n).max())


def tail_compare(x, lo, hi):
    t = x[(x >= lo) & (x <= hi)]
    a = pl_fit(t, lo, hi)
    mu, s = ln_fit(t, lo, hi)
    d_pl = ks(t, lambda v: pl_cdf(v, a, lo, hi))
    d_ln = ks(t, lambda v: ln_cdf(v, mu, s, lo, hi))
    diff = pl_logpdf(t, a, lo, hi) - ln_logpdf(t, mu, s, lo, hi)
    R = diff.sum()
    z = R / (np.sqrt(len(t)) * diff.std()) if diff.std() > 0 else 0
    return dict(n_tail=len(t), alpha=a, D_pl=d_pl, D_ln=d_ln, vuong_R=R, vuong_p=2 * stats.norm.sf(abs(z)))


def choose_xmin(x, hi):
    xs = x[x <= hi]
    best = None
    for q in np.linspace(0.50, 0.985, 98):
        lo = np.quantile(xs, q)
        t = xs[xs >= lo]
        if len(t) < 30:
            continue
        a = pl_fit(t, lo, hi)
        d = ks(t, lambda v: pl_cdf(v, a, lo, hi))
        if best is None or d < best[0]:
            best = (d, lo, 100 * len(t) / len(x))
    return best[1], best[2]


def main(csv, out="analysis/tail_trim_check"):
    os.makedirs(out, exist_ok=True)
    y = yearly_complexes(csv)
    rows, drift = [], []
    for yr, d in y.groupby("year"):
        x = np.sort(d.ppp.to_numpy())
        for trim in (0.0, 0.5, 1.0):
            hi = np.quantile(x, 1 - trim / 100) if trim else x.max() * (1 + 1e-9)
            lo, top_pct = choose_xmin(x, hi)
            rows.append(dict(year=yr, trim=trim, top_pct=top_pct, **tail_compare(x, lo, hi)))
        hi = np.quantile(x, 0.99)
        for start in (20, 10, 5):
            lo = np.quantile(x, 1 - start / 100)
            t = x[(x >= lo) & (x <= hi)]
            drift.append(dict(year=yr, start=start, alpha=pl_fit(t, lo, hi)))
    r = pd.DataFrame(rows)
    r["fit_failed"] = r.D_ln > 0.3                     # log-normal 최적화가 실패한 경우 (요약에서 뺌)
    pd.set_option("display.width", 220)
    print("== 위쪽을 자른 뒤 꼬리 비교: D 작을수록 잘 맞음, vuong_R>0 power-law 쪽 / <0 log-normal 쪽 ==")
    print(r.round(3).to_string(index=False))
    ok = r[~r.fit_failed].copy()
    ok["sig_pl"] = (ok.vuong_R > 0) & (ok.vuong_p < .1)
    ok["sig_ln"] = (ok.vuong_R < 0) & (ok.vuong_p < .1)
    print("\n== 잘라낸 정도별 요약 ==")
    print(ok.groupby("trim").agg(years=("year", "size"), D_pl_med=("D_pl", "median"), D_ln_med=("D_ln", "median"),
                                 power_law_sig=("sig_pl", "sum"), lognormal_sig=("sig_ln", "sum"),
                                 R_pos=("vuong_R", lambda s: int((s > 0).sum()))).round(4).to_string())
    dr = pd.DataFrame(drift).pivot(index="year", columns="start", values="alpha")[[20, 10, 5]]
    dr.columns = [f"상위{c}%부터" for c in dr.columns]
    print("\n== 1% 자른 상태에서 꼬리 시작점별 α (power-law면 같아야 함) ==")
    print(dr.round(2).to_string())
    r.round(4).to_csv(f"{out}/trim.csv", index=False)
    dr.round(3).to_csv(f"{out}/alpha_by_start.csv")


if __name__ == "__main__":
    main(*sys.argv[1:])
