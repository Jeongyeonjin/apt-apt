"""피팅 그림: 단일 log-normal / 자치구 25개 log-normal 혼합 / 상위 5% power-law 를 데이터와 비교.

입력: 단지-월 평균 평당가격 CSV (ym, sgg_cd, umd_nm, apt_nm, ppp, n)
실행: python analysis/fit_figures.py <csv> [출력 폴더]

위 줄: log 평당가격 히스토그램(밀도) + 단일 log-normal + 자치구 혼합 → 몸통이 얼마나 맞나
아래 줄: CCDF P(X ≥ x), log-log → 꼬리가 얼마나 맞나 (power-law는 상위 5%에서 MLE)
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

YEARS = (2016, 2021, 2025)


def yearly_complexes(csv):
    df = pd.read_csv(csv, dtype={"sgg_cd": str})
    df["year"] = df["ym"].str[:4].astype(int)
    df["w"] = df["ppp"] * df["n"]
    y = df.groupby(["year", "sgg_cd", "umd_nm", "apt_nm"]).agg(w=("w", "sum"), n=("n", "sum")).reset_index()
    y["ppp"] = y["w"] / y["n"]
    return y


def main(csv, out="analysis/fit_figures"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager, rc
    try:
        rc("font", family=font_manager.FontProperties(fname="c:/Windows/Fonts/malgun.ttf").get_name())
    except Exception:
        pass
    matplotlib.rcParams["axes.unicode_minus"] = False
    from matplotlib.ticker import FuncFormatter
    plain = FuncFormatter(lambda v, _: f"{v:g}")   # 맑은 고딕엔 수학 기호 '−'가 없어 10^-1 대신 0.1로 표기
    os.makedirs(out, exist_ok=True)
    y = yearly_complexes(csv)

    C_DATA, C_LN, C_MIX, C_PL = "#2a78d6", "#e34948", "#1a9e5c", "#8b3fd1"
    fig, axes = plt.subplots(2, len(YEARS), figsize=(5.2 * len(YEARS), 9))
    for j, yr in enumerate(YEARS):
        d = y[y.year == yr]
        x = d["ppp"].to_numpy()
        lx = np.log(x)
        mu, s = lx.mean(), lx.std()
        gus = [(np.log(g.ppp).mean(), np.log(g.ppp).std(), len(g)) for _, g in d.groupby("sgg_cd") if len(g) >= 20]
        w = np.array([g[2] for g in gus], float)
        w /= w.sum()

        # 위: log 공간 밀도
        ax = axes[0, j]
        grid = np.linspace(lx.min(), lx.max(), 400)
        ax.hist(lx, bins=60, density=True, color=C_DATA, alpha=.35, label="데이터 (단지 연평균)")
        ax.plot(grid, stats.norm.pdf(grid, mu, s), color=C_LN, lw=2, label=f"단일 log-normal (σ={s:.3f})")
        mix = sum(wi * stats.norm.pdf(grid, m, sd) for wi, (m, sd, _) in zip(w, gus))
        ax.plot(grid, mix, color=C_MIX, lw=2, ls="--", label="자치구 25개 혼합")
        ax.axvline(np.log(np.percentile(x, 95)), color="gray", ls=":", lw=1)
        ax.set_title(f"{yr}  단지 {len(x):,}곳")
        ax.set_xlabel("log 평당가격 (만원/평)")
        ax.set_ylabel("밀도")
        ax.legend(fontsize=8, loc="upper left")

        # 아래: CCDF log-log
        ax = axes[1, j]
        xs = np.sort(x)
        ccdf = 1 - (np.arange(len(xs))) / len(xs)
        ax.loglog(xs, ccdf, ".", ms=2, color=C_DATA, label="데이터")
        gx = np.geomspace(xs.min(), xs.max() * 1.2, 400)
        ax.loglog(gx, stats.norm.sf((np.log(gx) - mu) / s), color=C_LN, lw=2, label="단일 log-normal")
        mix_sf = sum(wi * stats.norm.sf((np.log(gx) - m) / sd) for wi, (m, sd, _) in zip(w, gus))
        ax.loglog(gx, mix_sf, color=C_MIX, lw=2, ls="--", label="자치구 혼합")
        xmin = np.percentile(x, 95)
        tail = x[x >= xmin]
        a = 1 + len(tail) / np.log(tail / xmin).sum()          # 밀도 지수 (MLE)
        tx = np.geomspace(xmin, xs.max() * 1.2, 100)
        ax.loglog(tx, 0.05 * (tx / xmin) ** (1 - a), color=C_PL, lw=2, ls="-.",
                  label=f"power-law 상위 5% (밀도 α={a:.2f})")
        ax.axvline(xmin, color="gray", ls=":", lw=1)
        ax.set_ylim(1 / len(xs) / 2, 1.2)
        ax.set_xlim(xs.min() * .9, xs.max() * 1.3)
        ax.set_xlabel("평당가격 (만원/평)")
        ax.set_ylabel("P(X ≥ x)")
        ax.yaxis.set_major_formatter(plain)
        ax.legend(fontsize=8, loc="lower left")
        ax.grid(True, which="major", alpha=.2)

    fig.suptitle("서울 단지별 평당가격 피팅 비교 — 위: 몸통(log 밀도), 아래: 꼬리(CCDF, log-log). 점선 = 상위 5% 경계")
    fig.tight_layout()
    fig.savefig(f"{out}/fit_comparison.png", dpi=110)

    # 꼬리 확대: 상위 10%만
    fig, axes = plt.subplots(1, len(YEARS), figsize=(5.2 * len(YEARS), 4.4))
    for ax, yr in zip(axes, YEARS):
        d = y[y.year == yr]
        x = d["ppp"].to_numpy()
        lx = np.log(x)
        mu, s = lx.mean(), lx.std()
        gus = [(np.log(g.ppp).mean(), np.log(g.ppp).std(), len(g)) for _, g in d.groupby("sgg_cd") if len(g) >= 20]
        w = np.array([g[2] for g in gus], float)
        w /= w.sum()
        xs = np.sort(x)
        ccdf = 1 - np.arange(len(xs)) / len(xs)
        keep = ccdf <= 0.10
        ax.loglog(xs[keep], ccdf[keep], "o", ms=3, mfc="none", color=C_DATA, label="데이터")
        gx = np.geomspace(xs[keep].min(), xs.max() * 1.2, 300)
        ax.loglog(gx, stats.norm.sf((np.log(gx) - mu) / s), color=C_LN, lw=2, label="단일 log-normal")
        ax.loglog(gx, sum(wi * stats.norm.sf((np.log(gx) - m) / sd) for wi, (m, sd, _) in zip(w, gus)),
                  color=C_MIX, lw=2, ls="--", label="자치구 혼합")
        xmin = np.percentile(x, 95)
        tail = x[x >= xmin]
        a = 1 + len(tail) / np.log(tail / xmin).sum()
        tx = np.geomspace(xmin, xs.max() * 1.2, 100)
        ax.loglog(tx, 0.05 * (tx / xmin) ** (1 - a), color=C_PL, lw=2, ls="-.", label=f"power-law (α={a:.2f})")
        ax.set_ylim(1 / len(xs) / 2, 0.12)
        ax.set_title(f"{yr} 상위 10% 꼬리")
        ax.set_xlabel("평당가격 (만원/평)")
        ax.set_ylabel("P(X ≥ x)")
        ax.yaxis.set_major_formatter(plain)
        ax.legend(fontsize=8, loc="lower left")
        ax.grid(True, which="both", alpha=.2)
    fig.tight_layout()
    fig.savefig(f"{out}/tail_zoom.png", dpi=110)


if __name__ == "__main__":
    main(*sys.argv[1:])
