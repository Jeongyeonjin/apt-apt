"""자치구별 log-normal 피팅: 구 하나하나에 log-normal을 맞춘 그림과 연도별 적합 여부.

입력: 단지-월 평균 평당가격 CSV (ym, sgg_cd, umd_nm, apt_nm, ppp, n)
실행: python analysis/gu_lognormal_fit.py <csv> [연도=2025] [출력 폴더]

단위는 단지 연평균 평당가격(12개월이 다 있는 해만). 구마다 log 가격의 평균·표준편차(μ, σ)로 log-normal을 맞추고,
Shapiro–Wilk 검정으로 "log 가격이 정규분포와 모순되지 않는가"(p ≥ 0.05 = 통과)를 본다.
검정은 표본이 클수록 작은 어긋남도 잡으므로, 서울 전체에서 구와 같은 크기로 무작위로 뽑아 검정한 통과율을 함께 낸다.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from apt_pipeline.config import SEOUL_GU  # noqa: E402
from three_markets import yearly_complexes  # noqa: E402

ALPHA = 0.05
REPS = 500
C_DATA, C_FIT, C_PASS, C_FAIL, C_SEOUL = "#2a78d6", "#e34948", "#1a9e5c", "#e2e8f0", "#8a8984"
INK, MUTED = "#1f2937", "#64748b"


def gu_stats(y):
    rows = []
    for (yr, gu), g in y.groupby(["year", "sgg_cd"]):
        lx = np.log(g.ppp.to_numpy())
        rows.append(dict(year=yr, sgg_cd=gu, gu=SEOUL_GU[gu], n=len(lx), mu=lx.mean(), sigma=lx.std(),
                         median=np.exp(np.median(lx)), skew=stats.skew(lx), kurt=stats.kurtosis(lx),
                         p=stats.shapiro(lx).pvalue))
    r = pd.DataFrame(rows)
    r["pass"] = r.p >= ALPHA
    return r


def seoul_baseline(y, r, seed=0):
    """서울 전체에서 그해 구 크기(중위값)만큼 뽑아 검정했을 때의 통과율."""
    rng = np.random.default_rng(seed)
    out = []
    for yr, d in y.groupby("year"):
        lx = np.log(d.ppp.to_numpy())
        m = int(r[r.year == yr].n.median())
        ok = np.mean([stats.shapiro(rng.choice(lx, m, replace=False)).pvalue >= ALPHA for _ in range(REPS)])
        out.append(dict(year=yr, n_sub=m, seoul_pass_rate=ok, seoul_skew=stats.skew(lx)))
    return pd.DataFrame(out)


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager, rc
    try:
        rc("font", family=font_manager.FontProperties(fname="c:/Windows/Fonts/malgun.ttf").get_name())
    except Exception:
        pass
    matplotlib.rcParams.update({"axes.unicode_minus": False, "axes.edgecolor": "#cbd5e1", "axes.labelcolor": INK,
                                "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
    import matplotlib.pyplot as plt
    return plt


def price_ticks(ax, lo, hi):
    ticks = [v for v in (1000, 2000, 4000, 8000, 16000, 32000) if lo <= np.log(v) <= hi]
    ax.set_xticks(np.log(ticks))
    ax.set_xticklabels([f"{v:,}" for v in ticks])


def plot_year(y, r, year, out):
    plt = setup_mpl()
    d = y[y.year == year]
    ry = r[r.year == year].sort_values("median", ascending=False)
    lo, hi = np.log(d.ppp).min() - .05, np.log(d.ppp).max() + .05
    grid = np.linspace(lo, hi, 400)

    fig, axes = plt.subplots(5, 5, figsize=(17, 14.5), sharex=True, sharey=True)
    for ax, (_, s) in zip(axes.flat, ry.iterrows()):
        lx = np.log(d[d.sgg_cd == s.sgg_cd].ppp.to_numpy())
        bins = np.histogram_bin_edges(lx, "fd")
        ax.hist(lx, bins=bins, density=True, color=C_DATA, alpha=.45, edgecolor="white", linewidth=.8)
        ax.plot(grid, stats.norm.pdf(grid, s.mu, s.sigma), color=C_FIT, lw=2)
        ax.set_title(s.gu, loc="left", fontsize=13, fontweight="bold", pad=4)
        ax.set_title(f"n {s.n} · σ {s.sigma:.2f}", loc="right", fontsize=10, color=MUTED, pad=5)
        ok = "통과" if s["pass"] else "기각"
        ax.plot([.05], [.9], "o", transform=ax.transAxes, ms=8,
                mfc=C_PASS if s["pass"] else "white", mec=C_PASS if s["pass"] else MUTED, mew=1.5)
        ax.text(.1, .9, f"{ok}  p {s.p:.2f}" if s.p >= .01 else f"{ok}  p < 0.01", transform=ax.transAxes,
                va="center", fontsize=10.5, color=INK if s["pass"] else MUTED)
        ax.grid(axis="x", color="#f1f5f9")
        ax.set_yticks([])
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
    price_ticks(axes[0, 0], lo, hi)
    ax.set_xlim(lo, hi)
    for ax in axes[-1]:
        ax.tick_params(axis="x", labelsize=10)

    n_ok = int(ry["pass"].sum())
    fig.suptitle(f"{year}년 자치구별 log-normal 피팅", x=.012, y=.995, ha="left", fontsize=20, fontweight="bold")
    fig.text(.012, .962, f"막대 = 단지 연평균 평당가격 분포, 빨간 선 = 그 구의 log-normal(μ, σ).  "
             f"통과 = Shapiro–Wilk p ≥ 0.05 (log 가격이 정규분포와 모순되지 않음) · 25개 구 중 {n_ok}개 통과 · "
             f"평당가격 중위값이 높은 구부터", fontsize=11.5, color=MUTED)
    fig.supxlabel("단지 평당가격 (만원, log 축)", fontsize=12, color=INK)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=C_DATA, alpha=.45, label="데이터 (단지 연평균)"),
                        Line2D([], [], color=C_FIT, lw=2, label="log-normal 피팅")],
               loc="upper right", bbox_to_anchor=(.995, .995), ncol=2, frameon=False, fontsize=12)
    fig.tight_layout(rect=(0, .01, 1, .955), h_pad=1.6, w_pad=1.2)
    fig.savefig(f"{out}/gu_fit_{year}.png", dpi=110)
    plt.close(fig)


def plot_years(r, base, out):
    plt = setup_mpl()
    years = sorted(r.year.unique())
    cnt = r.groupby("year")["pass"].sum().reindex(years)
    exp = (base.set_index("year").seoul_pass_rate * 25).reindex(years)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(17, 7.2), gridspec_kw=dict(width_ratios=[1, 1.45]))
    a1.bar(years, cnt, width=.62, color=C_DATA, label="구별로 맞췄을 때")
    a1.plot(years, exp, "o-", color=C_SEOUL, lw=2, ms=8, mfc="white", mew=2,
            label="서울 전체에서 같은 크기로 뽑았을 때 (기대값)")
    for x, v in zip(years, cnt):
        a1.text(x, v + .35, f"{int(v)}", ha="center", fontsize=10.5, color=INK)
    a1.set_ylim(0, 25)
    a1.set_yticks([0, 5, 10, 15, 20, 25])
    a1.set_xticks(years)
    a1.set_xticklabels([f"'{str(v)[2:]}" for v in years])
    a1.set_title("통과한 구 수 (25개 중)", loc="left", fontsize=15, fontweight="bold")
    a1.legend(loc="upper left", frameon=False, fontsize=11)
    a1.grid(axis="y", color="#f1f5f9")
    a1.set_axisbelow(True)
    for sp in ("top", "right"):
        a1.spines[sp].set_visible(False)

    piv = r.pivot(index="gu", columns="year", values="pass").astype(int)
    piv = piv.loc[piv.sum(axis=1).sort_values(ascending=False).index]
    from matplotlib.colors import ListedColormap
    a2.pcolormesh(np.arange(len(years) + 1), np.arange(len(piv) + 1), piv.to_numpy(),
                  cmap=ListedColormap([C_FAIL, C_PASS]), edgecolors="white", linewidth=2)
    a2.set_yticks(np.arange(len(piv)) + .5)
    a2.set_yticklabels([f"{g}  {piv.loc[g].sum()}/{len(years)}" for g in piv.index], fontsize=10)
    a2.invert_yaxis()
    a2.set_xticks(np.arange(len(years)) + .5)
    a2.set_xticklabels([f"'{str(v)[2:]}" for v in years])
    a2.set_title("구별 통과 여부 (초록 = 통과)", loc="left", fontsize=15, fontweight="bold")
    for sp in a2.spines.values():
        sp.set_visible(False)
    a2.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(f"{out}/gu_fit_years.png", dpi=110)
    plt.close(fig)


def main(csv, year="2025", out="analysis/gu_lognormal_fit"):
    os.makedirs(out, exist_ok=True)
    y = yearly_complexes(csv)
    r = gu_stats(y)
    base = seoul_baseline(y, r)
    r.round(4).to_csv(f"{out}/gu_year.csv", index=False)
    base.round(4).to_csv(f"{out}/seoul_baseline.csv", index=False)

    pd.set_option("display.width", 200)
    summ = r.groupby("year").agg(n_pass=("pass", "sum"), n_med=("n", "median"),
                                 abs_skew_med=("skew", lambda s: s.abs().median()))
    summ = summ.join(base.set_index("year"))
    summ["seoul_expected_pass"] = summ.seoul_pass_rate * 25
    print("== 연도별: 통과한 구 수 vs 서울 전체에서 같은 크기로 뽑았을 때 기대 통과 수 ==")
    print(summ.round(3).to_string())
    print(f"\n== {year}년 구별 ==")
    print(r[r.year == int(year)].sort_values("p")[["gu", "n", "sigma", "skew", "kurt", "p", "pass"]].round(3).to_string())

    plot_year(y, r, int(year), out)
    plot_years(r, base, out)


if __name__ == "__main__":
    main(*sys.argv[1:])
