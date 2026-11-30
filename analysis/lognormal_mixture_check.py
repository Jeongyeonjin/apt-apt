"""고가 꼬리가 log-normal보다 두꺼운 게 '하위 시장이 섞여서'인지 확인.

입력: 단지-월 평균 평당가격 CSV (ym, sgg_cd, umd_nm, apt_nm, ppp, n)
실행: python analysis/lognormal_mixture_check.py <csv> [출력 폴더]

세 가지를 본다 (단위: 단지 연평균)
1. 강남3구(강남·서초·송파)와 나머지를 나눴을 때 각 그룹 안의 왜도·KS·99% 분위 실제/예측
2. 자치구 25개 각각의 log-normal을 단지 수 비율로 섞은 '지역 혼합' 분포가
   서울 전체의 꼬리(99% 분위 실제/예측, 왜도)를 재현하는지
3. 자치구 안(within-gu) 왜도 분포: 섞임을 걷어내도 치우침이 남는지
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

GANGNAM3 = {"11680", "11650", "11710"}


def q_ratio(x, q):
    lx = np.log(x)
    return np.percentile(x, q) / np.exp(lx.mean() + stats.norm.ppf(q / 100) * lx.std())


def group_stats(x):
    lx = np.log(np.asarray(x, float))
    d = stats.kstest(lx, "norm", args=(lx.mean(), lx.std())).statistic
    return dict(n=len(lx), sigma=lx.std(), skew=stats.skew(lx), ks_d=d, q99=q_ratio(np.exp(lx), 99))


def mixture_quantile(params, weights, q):
    """자치구별 log-normal 혼합의 q 분위수 (log 공간에서 이분법)."""
    mus, sds = np.array([p[0] for p in params]), np.array([p[1] for p in params])
    w = np.asarray(weights, float) / np.sum(weights)
    lo, hi = (mus - 6 * sds).min(), (mus + 6 * sds).max()
    for _ in range(80):
        mid = (lo + hi) / 2
        if (w * stats.norm.cdf((mid - mus) / sds)).sum() < q:
            lo = mid
        else:
            hi = mid
    return np.exp((lo + hi) / 2)


def main(csv, out="analysis/lognormal_mixture_check"):
    os.makedirs(out, exist_ok=True)
    df = pd.read_csv(csv, dtype={"sgg_cd": str})
    df["year"] = df["ym"].str[:4].astype(int)
    full = df.groupby("year")["ym"].nunique()
    df = df[df.year.isin(full[full == 12].index)]
    key = ["sgg_cd", "umd_nm", "apt_nm"]
    df["w"] = df["ppp"] * df["n"]
    y = df.groupby(["year"] + key).agg(w=("w", "sum"), n=("n", "sum")).reset_index()
    y["ppp"] = y["w"] / y["n"]
    y["g3"] = y["sgg_cd"].isin(GANGNAM3)

    rows, gu_rows = [], []
    for yr, d in y.groupby("year"):
        x = d["ppp"].to_numpy()
        lx = np.log(x)
        row = dict(year=yr, all_skew=stats.skew(lx), all_q99=q_ratio(x, 99))
        for name, part in (("g3", d[d.g3]), ("rest", d[~d.g3])):
            for k, v in group_stats(part["ppp"]).items():
                row[f"{name}_{k}"] = v
        # 자치구 혼합: 각 구의 log-normal(μ, σ)을 단지 수 비율로 섞음
        params, weights = [], []
        for gu, g in d.groupby("sgg_cd"):
            lg = np.log(g["ppp"].to_numpy())
            if len(lg) >= 20:
                params.append((lg.mean(), lg.std()))
                weights.append(len(lg))
                gu_rows.append(dict(year=yr, gu=gu, n=len(lg), skew=stats.skew(lg), q99=q_ratio(np.exp(lg), 99)))
        mix99 = mixture_quantile(params, weights, 0.99)
        row["mix_q99_pred"] = mix99 / np.exp(lx.mean() + stats.norm.ppf(.99) * lx.std())   # 혼합이 예측하는 비율
        row["mix_q99_fit"] = np.percentile(x, 99) / mix99                                   # 실제 / 혼합 예측
        rows.append(row)

    r = pd.DataFrame(rows).set_index("year")
    gu = pd.DataFrame(gu_rows)
    r.to_csv(f"{out}/by_year.csv")
    gu.to_csv(f"{out}/within_gu.csv", index=False)

    pd.set_option("display.width", 220)
    print("== 강남3구 / 나머지 각각 (log 왜도, KS D, 99% 분위 실제/단일 log-normal 예측) ==")
    print(r[["all_skew", "all_q99", "g3_n", "g3_skew", "g3_ks_d", "g3_q99",
             "rest_n", "rest_skew", "rest_ks_d", "rest_q99"]].round(3).to_string())
    print("\n== 자치구 25개 log-normal 혼합으로 서울 전체 99% 분위를 재현하나 ==")
    print("all_q99 = 실제/단일 log-normal, mix_q99_pred = 혼합/단일 log-normal, mix_q99_fit = 실제/혼합 (1이면 재현)")
    print(r[["all_q99", "mix_q99_pred", "mix_q99_fit"]].round(3).to_string())
    print("\n== 자치구 안 log 왜도 (구-연도별) ==")
    print(gu.groupby("year")["skew"].describe()[["count", "mean", "25%", "50%", "75%"]].round(3).to_string())

    plot(y, r, out)


def plot(y, r, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager, rc
    try:
        rc("font", family=font_manager.FontProperties(fname="c:/Windows/Fonts/malgun.ttf").get_name())
    except Exception:
        pass
    matplotlib.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    ax = axes[0]
    ax.plot(r.index, r.all_skew, "o-", color="#8a8984", label="서울 전체")
    ax.plot(r.index, r.g3_skew, "o-", color="#e34948", label="강남3구")
    ax.plot(r.index, r.rest_skew, "o-", color="#2a78d6", label="나머지 22개 구")
    ax.axhline(0, color="gray", lw=1)
    ax.set_title("log 평당가격 왜도 (0 = log-normal)")
    ax.legend()
    ax = axes[1]
    ax.plot(r.index, r.all_q99, "o-", color="#8a8984", label="실제 / 단일 log-normal")
    ax.plot(r.index, r.mix_q99_pred, "o-", color="#eb6834", label="자치구 혼합 / 단일 log-normal")
    ax.plot(r.index, r.mix_q99_fit, "o-", color="#1a9e5c", label="실제 / 자치구 혼합")
    ax.axhline(1, color="gray", lw=1)
    ax.set_title("99% 분위: 자치구 혼합이 꼬리를 재현하나")
    ax.legend(fontsize=9)
    ax = axes[2]
    for yr, c in ((2016, "#2a78d6"), (2021, "#1a9e5c"), (2025, "#e34948")):
        d = y[y.year == yr]
        lx = np.log(d["ppp"])
        bins = np.linspace(lx.min(), lx.max(), 60)
        ax.hist(lx[~d.g3], bins=bins, histtype="step", color=c, lw=1.2, label=f"{yr} 나머지")
        ax.hist(lx[d.g3], bins=bins, histtype="stepfilled", alpha=.35, color=c, label=f"{yr} 강남3구")
    ax.set_title("log 평당가격 분포: 강남3구(채움) vs 나머지(선)")
    ax.set_xlabel("log 평당가격")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{out}/mixture_check.png", dpi=110)


if __name__ == "__main__":
    main(*sys.argv[1:])
