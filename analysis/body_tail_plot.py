"""몸통·꼬리 따로 피팅 그림: ① 연도별 예시(몸통 히스토그램 + 꼬리 누적분포), ② 15년 요약, ③ 꼬리 지표 추이.

입력: body_tail_split.py 결과 폴더, 단지-월 CSV
실행: python analysis/body_tail_plot.py <csv> [폴더]  →  body_tail_examples.png, body_tail_summary.png, tail_trend.csv, tail_trend.png
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import optimize, stats

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
SP = "analysis/body_tail_split"
import body_tail_split as bts  # noqa: E402
LO, HI = bts.LO, bts.HI
from three_markets import yearly_complexes  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager, rc  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

rc("font", family=font_manager.FontProperties(fname="c:/Windows/Fonts/malgun.ttf").get_name())
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#8a8984"
C_LN, C_PL, C_EX = "#2a78d6", "#eb6834", "#1baf7a"     # 기본 팔레트 1~3번 (세 색끼리 검증된 조합)
C_DATA = "#c9c8c3"
DASH = (0, (5, 3))
matplotlib.rcParams.update({"axes.unicode_minus": False, "axes.edgecolor": "#cfcfcb", "xtick.color": INK2,
                            "ytick.color": INK2, "text.color": INK, "axes.labelcolor": INK2, "font.size": 10.5})
YEARS = (2015, 2021, 2025)


def clean(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def body_panel(ax, x, yr, info):
    med = np.median(x)
    y = np.log(x / med)
    c = np.quantile(y, bts.LO)
    yb = np.sort(y[y <= c])
    t_ln = bts.body_fit("log-normal", yb, c)[0]
    cand = {}
    for fam in ("log-skew-normal", "Dagum", "Singh-Maddala", "GB2"):
        t, ll, k = bts.body_fit(fam, yb, c)
        cand[fam] = (k * np.log(len(yb)) - 2 * ll, t)
    best = min(cand, key=lambda f: cand[f][0])
    ax.hist(yb, bins=np.histogram_bin_edges(yb, "fd"), density=True, color=C_DATA, edgecolor="white", linewidth=1.0,
            label=f"데이터: 몸통 {len(yb):,}개 단지")
    g = np.linspace(yb.min() - .05, c, 600)
    for fam, t, col, ls, lab in (("log-normal", t_ln, C_LN, "-", "log-normal"),
                                 (best, cand[best][1], INK2, DASH, f"{best} (모수 3~4개 중 1위)")):
        lp, lc = bts.BODY[fam][1], bts.BODY[fam][2]
        ax.plot(g, np.exp(lp(g, t) - lc(c, t)), color=col, lw=2, ls=ls, label=lab)
    ticks = [v for v in (500, 750, 1000, 1500, 2000, 3000, 4000, 6000, 8000)
             if yb.min() <= np.log(v / med) <= c + .02]
    ax.set_xticks(np.log(np.array(ticks) / med))
    ax.set_xticklabels([f"{v:,}" for v in ticks])
    ax.set_yticks([])
    ax.set_xlabel("단지 평당가격 (만원, log 축)")
    ax.set_title(f"{yr}년 · 몸통 (하위 95%)", loc="left", fontsize=13, fontweight="bold")
    q1 = 100 * (info.q1 - 1)
    p = "p < 0.01" if info.p_ln < .01 else f"p = {info.p_ln:.2f}"
    ymax = max([p_.get_height() for p_ in ax.patches] + [ln.get_ydata().max() for ln in ax.lines])
    ax.set_ylim(0, ymax * 1.62)
    ax.legend(frameon=False, fontsize=9.6, loc="upper left")
    ax.text(.02, .80, f"log-normal 검정 {p}\n가장 싼 1%: 실제가 예측보다 {q1:+.0f}%\n10~90% 구간: 예측과 ±5% 안",
            transform=ax.transAxes, ha="left", va="top", fontsize=9.6, color=INK, linespacing=1.5)
    clean(ax)


def tail_panel(ax, x, yr, info):
    n = len(x)
    xs = np.sort(x)
    cc = (n - np.arange(n)) / n
    lo, hi = np.quantile(x, bts.LO), np.quantile(x, bts.HI)
    m = (xs >= lo) & (xs <= hi)
    xt, ct = xs[m], cc[m]
    u, U, nt = xt / lo, hi / lo, m.sum()
    lu, LU = np.log(u), np.log(hi / lo)

    a = optimize.minimize_scalar(lambda v: -(nt * np.log(v) - (v + 1) * lu.sum() - nt * np.log1p(-U ** (-v))),
                                 bounds=(.05, 200), method="bounded").x
    lam = optimize.minimize_scalar(lambda v: -(nt * np.log(v) - v * (u - 1).sum() - nt * np.log(-np.expm1(-v * (U - 1)))),
                                   bounds=(1e-4, 500), method="bounded").x

    def ln_logz(mu, s):
        a_, b_ = stats.norm.logsf(0, mu, s), stats.norm.logsf(LU, mu, s)
        return a_ + np.log1p(-np.exp(b_ - a_))

    def ln_nll(t):
        if abs(t[0]) > 25 or abs(t[1]) > 25:
            return 1e18
        mu, s = t[0], np.exp(t[1])
        v = (stats.norm.logpdf(lu, mu, s) - lu).sum() - nt * ln_logz(mu, s)
        return -v if np.isfinite(v) else 1e18
    r = bts.nm(ln_nll, [[0.0, np.log(.3)], [-1.0, np.log(.5)], [-3.0, np.log(1.0)]])
    mu, s = r.x[0], np.exp(r.x[1])

    gu = np.geomspace(1, U, 300)
    gx = gu * lo
    top, bot = ct.max(), ct.min()
    F_pl = (1 - gu ** (-a)) / (1 - U ** (-a))
    F_ex = np.expm1(-lam * (gu - 1)) / np.expm1(-lam * (U - 1))
    a0 = stats.norm.logsf(0, mu, s)
    with np.errstate(divide="ignore"):
        F_ln = np.exp(a0 + np.log1p(-np.exp(stats.norm.logsf(np.log(gu), mu, s) - a0)) - ln_logz(mu, s))
    co = np.polyfit(np.log10(xt), np.log10(ct), 1)

    ax.loglog(xt, ct, "o", ms=5, mfc="white", mec=INK2, mew=1.1, label=f"데이터: 꼬리 {nt}개 단지", zorder=4)
    ax.loglog(gx, top - (top - bot) * F_pl, color=C_PL, lw=2, label=f"power-law (최대우도 α = {a:.2f})", zorder=3)
    ax.loglog(gx, top - (top - bot) * F_ln, color=C_LN, lw=2, label="log-normal 꼬리", zorder=3)
    ax.loglog(gx, top - (top - bot) * F_ex, color=C_EX, lw=2, label="지수 꼬리", zorder=3)
    ax.loglog(gx, 10 ** np.polyval(co, np.log10(gx)), color=INK2, lw=1.6, ls=DASH,
              label=f"선행연구 방식 직선 (α = {-co[0]:.2f})", zorder=2)
    step = 500 if hi < 8000 else 1000
    xt_ticks = [v for v in np.arange(step, 40001, step) if lo * .99 <= v <= hi * 1.01]
    ax.xaxis.set_major_locator(FixedLocator(xt_ticks[::int(np.ceil(len(xt_ticks) / 5))]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.set_major_locator(FixedLocator([v for v in (.05, .03, .02, .01, .005, .003) if bot * .9 <= v <= top * 1.1]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.grid(color="#efefed", lw=.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("단지 평당가격 (만원, log 축)")
    ax.set_ylabel("이 가격 이상인 단지 비율")
    ax.set_title(f"{yr}년 · 꼬리 (95~99.7%)", loc="left", fontsize=13, fontweight="bold")
    ax.text(.98, .97, f"검정 p: power-law {info.p_pl:.2f} · log-normal {info.p_lnt:.2f}\n"
                      f"(0.1보다 크면 그 분포로 봐도 됨)\n세 분포끼리 차이: 의미 없음",
            transform=ax.transAxes, ha="right", va="top", fontsize=9.8, color=INK, linespacing=1.5)
    ax.legend(frameon=False, fontsize=9.4, loc="lower left")
    clean(ax)


def examples(Y, B, T):
    fig, axs = plt.subplots(2, len(YEARS), figsize=(18, 10.6))
    for j, yr in enumerate(YEARS):
        x = Y[Y.year == yr].ppp.to_numpy()
        body_panel(axs[0, j], x, yr, B.loc[yr])
        tail_panel(axs[1, j], x, yr, T.loc[yr])
    fig.suptitle("몸통과 꼬리를 따로 피팅한 예시 (서울 단지 연평균 평당가격)", x=.01, ha="left", fontsize=16,
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, .965), h_pad=2.5, w_pad=2.0)
    path = f"{SP}/body_tail_examples.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def summary(B, T):
    yrs = B.index.to_numpy()
    fig, axs = plt.subplots(1, 3, figsize=(18, 5.2))
    ax = axs[0]
    ax.plot(yrs, B.D_ln, "-o", color=C_LN, lw=2, ms=5.5, label="log-normal")
    ax.plot(yrs, B.D_best, "-o", color=INK2, lw=1.6, ls=DASH, ms=5, label="가장 잘 맞는 분포")
    ax.set_ylim(0, B.D_ln.max() * 1.18)
    ax.set_title("몸통: 실제와 모형의 최대 차이 (작을수록 잘 맞음)", loc="left", fontsize=12.5, fontweight="bold")
    ax.set_ylabel("누적분포 최대 차이 D")
    ax.text(yrs[-1], B.D_ln.iloc[-1] + .004, "log-normal 검정은\n15년 모두 기각", ha="right", va="bottom",
            fontsize=9.6, color=INK)

    ax = axs[1]
    ax.axhline(.1, color=MUTED, lw=1, ls=":")
    ax.text(yrs[-1] + .3, .115, "0.1 아래면 기각", fontsize=9.4, color=INK2, va="bottom", ha="right")
    ax.plot(yrs, T.p_pl, "-o", color=C_PL, lw=2, ms=5.5, label="power-law")
    ax.plot(yrs, T.p_lnt, "-o", color=C_LN, lw=2, ms=5.5, label="log-normal 꼬리")
    ax.set_ylim(0, 1.05)
    ax.set_title("꼬리: 검정 p값 (클수록 그 분포와 잘 맞음)", loc="left", fontsize=12.5, fontweight="bold")
    ax.set_ylabel("붓스트랩 KS 검정 p")

    ax = axs[2]
    ax.errorbar(yrs, T.alpha_mle, yerr=T.se_mle, fmt="-o", color=C_PL, ecolor=C_PL, elinewidth=1.2, lw=2, ms=5.5,
                capsize=0, label="최대우도 (± 표준오차)")
    ax.plot(yrs, T.alpha_ols, "-o", color=INK2, lw=1.6, ls=DASH, ms=5, label="선행연구 방식 (직선 맞춤)")
    ax.set_ylim(0, 7)
    ax.set_title("꼬리 기울기 α: 두 방법 비교", loc="left", fontsize=12.5, fontweight="bold")
    ax.set_ylabel("α")
    for ax in axs:
        ax.set_xticks(yrs)
        ax.set_xticklabels([f"'{str(v)[2:]}" for v in yrs])
        ax.grid(axis="y", color="#efefed", lw=.8)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=9.8, loc="upper left" if ax is not axs[2] else "lower left")
        clean(ax)
    fig.suptitle("몸통·꼬리 따로 피팅: 15년 요약", x=.01, ha="left", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, .93), w_pad=2.5)
    path = f"{SP}/body_tail_summary.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def tail_trend():
    yrs, alpha, ratio = [], [], []
    for yr, d in yearly_complexes(CSV_).groupby("year"):
        x = d.ppp.to_numpy()
        a, _ = bts_alpha(x)
        yrs.append(yr)
        alpha.append(a)
        ratio.append(np.quantile(x, HI) / np.quantile(x, LO))
    yrs, alpha, ratio = map(np.array, (yrs, alpha, ratio))
    import pandas as pd
    pd.DataFrame({"year": yrs, "alpha_ols": alpha.round(3), "q997_over_q95": ratio.round(4)}).to_csv(f"{SP}/tail_trend.csv", index=False)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.8, 3.3))
    for ax, v, ttl, fmt, lim in ((a1, alpha, "꼬리 기울기 α (낮을수록 꼬리가 두꺼움)", "{:.1f}", (3, 6)),
                                 (a2, ratio, "상위 0.3% 지점 가격 ÷ 상위 5% 지점 가격", "{:.2f}배", (1.5, 2.0))):
        rec = yrs >= 2022
        ax.plot(yrs, v, "-", color=C_LN, lw=2)
        ax.plot(yrs[~rec], v[~rec], "o", color=C_LN, ms=5)
        ax.plot(yrs[rec], v[rec], "o", color=C_LN, ms=7, mec="white", mew=1.2)
        ax.axvspan(2021.5, 2025.5, color="#e8effd", lw=0, zorder=0)
        ax.text(2023.5, lim[0] + (lim[1] - lim[0]) * .03, "2022~2025", ha="center", va="bottom", fontsize=9, color=INK2)
        for i in (0, len(yrs) - 1):
            ax.annotate(fmt.format(v[i]), (yrs[i], v[i]), textcoords="offset points",
                        xytext=(0, 9 if ax is a2 else -16), ha="center", fontsize=9.5, fontweight="bold", color=INK)
        ax.set_ylim(*lim)
        ax.set_xticks(yrs[::2])
        ax.set_xticklabels([f"'{str(t)[2:]}" for t in yrs[::2]])
        ax.set_title(ttl, loc="left", fontsize=11, fontweight="bold")
        ax.grid(axis="y", color="#efefed", lw=.7)
        ax.set_axisbelow(True)
        clean(ax)
    a2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}배"))
    fig.tight_layout(w_pad=2.5)
    fig.savefig(f"{SP}/tail_trend.png", dpi=200)
    plt.close(fig)


def bts_alpha(x):
    """선행연구 방식 α: 상위 5~0.3% 누적분포 직선 기울기 (kim2017_paper_errors.alpha_fit과 같음)."""
    x = np.sort(x)
    n = len(x)
    cc = (n - np.arange(n)) / n
    m = (x >= np.quantile(x, LO)) & (x <= np.quantile(x, HI))
    co = np.polyfit(np.log10(x[m]), np.log10(cc[m]), 1)
    return -co[0], None



if __name__ == "__main__":
    CSV_ = sys.argv[1]
    if len(sys.argv) > 2:
        SP = sys.argv[2]
    Y = yearly_complexes(CSV_)
    B = pd.read_csv(f"{SP}/split_body.csv", index_col="year")
    T = pd.read_csv(f"{SP}/split_tail.csv", index_col="year")
    print(examples(Y, B, T))
    print(summary(B, T))
    tail_trend()
    print(f"{SP}/tail_trend.png")
