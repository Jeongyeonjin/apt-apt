"""log-normal이 '얼마나' 맞나: 다른 2-모수 분포와 비교(AIC)하고, 어긋남을 가격 비율로 잰다.

입력: 단지-월 평균 평당가격 CSV (ym, sgg_cd, umd_nm, apt_nm, ppp, n)
실행: python analysis/distribution_family_check.py <csv> [출력 폴더]

- 검정(KS·Shapiro)은 표본이 수천 개면 아주 작은 어긋남도 기각하므로 "맞다/아니다" 대신 두 가지를 본다
  1. 같은 모수 개수(2개)의 다른 분포보다 나은가: log-normal · log-logistic · gamma · Weibull, AIC (낮을수록 좋음)
  2. 얼마나 틀리나: 분위수(1·10·50·90·99%)의 실제값 / log-normal 예측값
- 단위는 단지 연평균 평당가격 (12개월이 다 있는 해만). 서울 전체와 자치구 25개 각각.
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

FAM = {"log-normal": stats.lognorm, "log-logistic": stats.fisk, "gamma": stats.gamma, "Weibull": stats.weibull_min}
COLOR = {"log-normal": "#2a78d6", "log-logistic": "#8b3fd1", "gamma": "#eb6834", "Weibull": "#a8a29e"}
QS = (1, 10, 50, 90, 99)
INK, MUTED = "#1f2937", "#64748b"


def fit_all(x):
    x = x / np.median(x)                       # 척도만 바꿈 (AIC 차이는 그대로)
    aic = {}
    for k, f in FAM.items():
        p = f.fit(x, floc=0)
        aic[k] = 2 * 2 - 2 * f.logpdf(x, *p).sum()
    lx = np.log(x)
    d = stats.kstest(lx, "norm", args=(lx.mean(), lx.std())).statistic
    return aic, min(aic, key=aic.get), d


def q_ratios(x):
    lx = np.log(x)
    mu, s = lx.mean(), lx.std()
    return {f"q{q}": np.percentile(x, q) / np.exp(mu + stats.norm.ppf(q / 100) * s) for q in QS}


def run(y):
    seoul, gu = [], []
    for yr, d in y.groupby("year"):
        x = d.ppp.to_numpy()
        aic, best, D = fit_all(x)
        seoul.append(dict(year=yr, n=len(x), best=best, D=D, D_crit=0.886 / np.sqrt(len(x)),
                          **{f"dAIC_{k}": aic[k] - aic["log-normal"] for k in FAM}, **q_ratios(x)))
        for g, dg in d.groupby("sgg_cd"):
            xg = dg.ppp.to_numpy()
            aic, best, D = fit_all(xg)
            gu.append(dict(year=yr, gu=SEOUL_GU[g], n=len(xg), best=best, D=D, D_crit=0.886 / np.sqrt(len(xg)),
                           **{f"dAIC_{k}": aic[k] - aic["log-normal"] for k in FAM}))
    return pd.DataFrame(seoul).set_index("year"), pd.DataFrame(gu)


def plot(s, g, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager, rc
    try:
        rc("font", family=font_manager.FontProperties(fname="c:/Windows/Fonts/malgun.ttf").get_name())
    except Exception:
        pass
    matplotlib.rcParams.update({"axes.unicode_minus": False, "axes.edgecolor": "#cbd5e1", "xtick.color": MUTED,
                                "ytick.color": MUTED, "text.color": INK, "axes.labelcolor": INK})
    years = list(s.index)
    xt = [f"'{str(v)[2:]}" for v in years]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(17, 6.8))

    mid = s[["q10", "q50", "q90"]]
    a1.fill_between(years, mid.min(axis=1), mid.max(axis=1), color="#94a3b8", alpha=.35, lw=0)
    a1.plot(years, s.q99, "o-", color="#e34948", lw=2, ms=7)
    a1.plot(years, s.q1, "o-", color="#2a78d6", lw=2, ms=7)
    a1.axhline(1, color=INK, lw=1)
    a1.axhspan(.95, 1.05, color="#f1f5f9", zorder=0)
    a1.text(years[-1] + .35, s.q99.iloc[-1], "상위 1%", va="center", color=INK, fontsize=11)
    a1.text(years[-1] + .35, s.q1.iloc[-1], "하위 1%", va="center", color=INK, fontsize=11)
    a1.text(years[-1] + .35, .965, "가운데\n10~90%", va="center", color=INK, fontsize=11)
    a1.text(years[0] - .3, 1.055, "±5%", va="bottom", color=MUTED, fontsize=10)
    a1.set_xlim(years[0] - .5, years[-1] + 1.6)
    a1.set_ylim(.85, 1.27)
    a1.set_xticks(years)
    a1.set_xticklabels(xt)
    a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.2f}"))
    a1.set_ylabel("실제 가격 / log-normal 예측 (1 = 정확)")
    a1.set_title("서울 전체: log-normal은 얼마나 틀리나", loc="left", fontsize=15, fontweight="bold")
    for sp in ("top", "right"):
        a1.spines[sp].set_visible(False)

    cnt = pd.crosstab(g.year, g.best).reindex(index=years, columns=list(FAM), fill_value=0)
    bottom = np.zeros(len(years))
    for k in FAM:
        a2.bar(years, cnt[k], bottom=bottom, width=.68, color=COLOR[k], edgecolor="white", linewidth=1.5, label=k)
        bottom += cnt[k].to_numpy()
    for x, b in zip(years, s.best):
        a2.plot(x, 26.4, "s", ms=11, color=COLOR[b], mec="white")
    a2.text(years[0] - .45, 27.6, "서울 전체 1위", fontsize=10.5, color=MUTED, ha="left")
    a2.set_ylim(0, 28.5)
    a2.set_yticks([0, 5, 10, 15, 20, 25])
    a2.set_xticks(years)
    a2.set_xticklabels(xt)
    a2.set_ylabel("자치구 수 (25개 중, AIC 1위 분포별)")
    a2.set_title("가장 잘 맞는 분포 (모수 2개끼리 AIC 비교)", loc="left", fontsize=15, fontweight="bold")
    a2.legend(loc="upper center", bbox_to_anchor=(.5, -.09), ncol=4, frameon=False, fontsize=11)
    for sp in ("top", "right"):
        a2.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{out}/family_check.png", dpi=110)
    plt.close(fig)


def main(csv, out="analysis/distribution_family"):
    os.makedirs(out, exist_ok=True)
    y = yearly_complexes(csv)
    s, g = run(y)
    s.round(4).to_csv(f"{out}/seoul_yearly.csv")
    g.round(4).to_csv(f"{out}/gu_yearly.csv", index=False)

    pd.set_option("display.width", 250)
    print("== 서울 전체: dAIC = 그 분포 AIC - log-normal AIC (양수면 log-normal이 나음), 분위수 실제/log-normal 예측 ==")
    print(s.round(3).to_string())
    print("\n== 자치구-연도 375개: AIC 1위 분포 ==")
    print(g.best.value_counts().to_string())
    others = [f"dAIC_{k}" for k in FAM if k != "log-normal"]
    tie = (g[others].min(axis=1) > -2).mean()
    print(f"log-normal이 1위이거나 1위와 AIC 차이 2 이내: {tie:.1%}")
    print(f"KS D / 5% 임계값 중위값: 구 {np.median(g.D / g.D_crit):.2f}, 서울 {np.median(s.D / s.D_crit):.2f}")
    plot(s, g, out)


if __name__ == "__main__":
    main(*sys.argv[1:])
