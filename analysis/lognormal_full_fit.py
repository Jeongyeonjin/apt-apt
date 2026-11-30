"""전체(몸통+꼬리)를 log-normal 하나로 피팅했을 때 얼마나 맞는지 확인.

입력: 단지-월 평균 평당가격 CSV (ym, sgg_cd, umd_nm, apt_nm, ppp, n)
실행: python analysis/lognormal_full_fit.py <csv> [출력 폴더]

- 단위: 단지. 연 단위는 그해 거래 전체의 단지 평균(거래 수 가중), 월 단위는 파이프라인과 같은 단지 월평균
- 피팅: log 가격의 평균·표준편차 = log-normal MLE (μ, σ)
- 적합도: KS 거리 D. μ, σ를 같은 데이터로 추정했으므로 p값은 parametric bootstrap(Lilliefors 방식)
- 꼬리: 상위 분위수(95, 99, 99.9%)의 실제값 / log-normal 예측값, 상위 5%만 따로 본 KS
- log 가격의 왜도·첨도(정규면 0, 0)
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

RNG = np.random.default_rng(0)


def ks_lilliefors(lx, reps=300):
    """log 값이 정규인지: D와 bootstrap p값 (모수 추정 반영)."""
    n = len(lx)
    mu, s = lx.mean(), lx.std()
    d = stats.kstest(lx, "norm", args=(mu, s)).statistic
    sim = RNG.normal(size=(reps, n))
    sim_d = np.array([stats.kstest(r, "norm", args=(r.mean(), r.std())).statistic for r in sim])
    return d, float((sim_d >= d).mean())


def summarize(x, reps=300):
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    lx = np.log(x)
    mu, s = lx.mean(), lx.std()
    d, p = ks_lilliefors(lx, reps)
    row = dict(n=len(x), mu=mu, sigma=s, median=np.exp(mu), ks_d=d, ks_p=p,
               skew=stats.skew(lx), ex_kurt=stats.kurtosis(lx))
    for q in (95, 99, 99.9):
        row[f"q{q}_ratio"] = np.percentile(x, q) / np.exp(mu + stats.norm.ppf(q / 100) * s)
    # 상위 5%만: 전체 log-normal을 x >= p95로 자른 조건부 분포와 비교
    cut = np.percentile(x, 95)
    tail = np.log(x[x >= cut])
    zc = (np.log(cut) - mu) / s
    cdf = lambda v: (stats.norm.cdf((v - mu) / s) - stats.norm.cdf(zc)) / stats.norm.sf(zc)
    row["tail_ks_d"], row["tail_ks_p"] = stats.kstest(tail, cdf)
    return row


def main(csv, out="analysis/lognormal_full_fit"):
    os.makedirs(out, exist_ok=True)
    df = pd.read_csv(csv, dtype={"sgg_cd": str})
    df["year"] = df["ym"].str[:4].astype(int)
    key = ["sgg_cd", "umd_nm", "apt_nm"]

    # 연 단위: 단지별 연평균 (월평균을 거래 수로 가중)
    df["w"] = df["ppp"] * df["n"]
    yearly = df.groupby(["year"] + key).agg(w=("w", "sum"), n=("n", "sum")).reset_index()
    yearly["ppp"] = yearly["w"] / yearly["n"]
    years = [y for y in sorted(yearly["year"].unique()) if df[df.year == y]["ym"].nunique() == 12]
    yr = pd.DataFrame([dict(year=y, **summarize(yearly.loc[yearly.year == y, "ppp"], reps=300))
                       for y in years])
    yr.to_csv(f"{out}/yearly.csv", index=False)

    # 월 단위: 파이프라인과 같은 단지 월평균
    mo = pd.DataFrame([dict(ym=ym, **summarize(g["ppp"], reps=200))
                       for ym, g in df.groupby("ym") if len(g) >= 30])
    mo.to_csv(f"{out}/monthly.csv", index=False)

    pd.set_option("display.width", 200)
    cols = ["n", "sigma", "ks_d", "ks_p", "skew", "ex_kurt", "q95_ratio", "q99_ratio", "q99.9_ratio",
            "tail_ks_d", "tail_ks_p"]
    print("== 연 단위 (단지 연평균) ==")
    print(yr.set_index("year")[cols].round(3).to_string())
    print("\n== 월 단위 (단지 월평균) 요약 ==")
    print(f"달 수 {len(mo)}, KS p>=0.05 인 달 비율 {(mo.ks_p >= .05).mean():.1%}, "
          f"꼬리 KS p>=0.05 비율 {(mo.tail_ks_p >= .05).mean():.1%}")
    print(mo[["n", "sigma", "ks_d", "skew", "ex_kurt", "q99_ratio", "tail_ks_d"]].describe().round(3).to_string())

    plot(yearly, yr, mo, out)


def plot(yearly, yr, mo, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager, rc
    try:
        rc("font", family=font_manager.FontProperties(fname="c:/Windows/Fonts/malgun.ttf").get_name())
    except Exception:
        pass
    matplotlib.rcParams["axes.unicode_minus"] = False

    show = [y for y in (2012, 2016, 2019, 2021, 2023, 2025) if y in set(yr.year)]
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax, y in zip(axes.ravel(), show):
        lx = np.sort(np.log(yearly.loc[yearly.year == y, "ppp"].to_numpy()))
        z = (lx - lx.mean()) / lx.std()
        th = stats.norm.ppf((np.arange(1, len(z) + 1) - 0.5) / len(z))
        ax.plot(th, z, ".", ms=2, color="#2a78d6")
        ax.plot([-4, 4], [-4, 4], color="#e34948", lw=1)
        ax.axvline(stats.norm.ppf(.95), color="gray", ls=":", lw=1)
        r = yr.set_index("year").loc[y]
        ax.set_title(f"{y}  n={int(r.n):,}  σ={r.sigma:.3f}  KS D={r.ks_d:.3f}")
        ax.set_xlabel("정규 이론 분위수")
        ax.set_ylabel("log 평당가격 (표준화)")
        ax.set_xlim(-4, 4)
        ax.set_ylim(-5, 5)
    fig.suptitle("QQ plot: 단지 연평균 평당가격 vs log-normal (점선 = 상위 5% 경계, 빨간 선 위면 log-normal과 일치)")
    fig.tight_layout()
    fig.savefig(f"{out}/qq_yearly.png", dpi=110)

    fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    t = pd.to_datetime(mo.ym)
    ax[0].plot(t, mo.ks_d, color="#2a78d6", label="전체 KS D")
    ax[0].plot(t, mo.tail_ks_d, color="#eb6834", label="상위 5% KS D")
    ax[0].legend()
    ax[0].set_ylabel("KS 거리")
    ax[1].plot(t, mo.q99_ratio, color="#2a78d6", label="99% 분위 실제/예측")
    ax[1].plot(t, mo["q99.9_ratio"], color="#eb6834", label="99.9% 분위 실제/예측")
    ax[1].axhline(1, color="gray", lw=1)
    ax[1].legend()
    ax[1].set_ylabel("실제 / log-normal 예측")
    fig.suptitle("월별 log-normal 적합도 (단지 월평균)")
    fig.tight_layout()
    fig.savefig(f"{out}/monthly_fit.png", dpi=110)


if __name__ == "__main__":
    main(*sys.argv[1:])
