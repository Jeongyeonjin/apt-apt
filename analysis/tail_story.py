"""꼬리 이야기: log-normal 하나 + 고가 지역(자치구 혼합) + 강남·서초 안 최상위.

입력: 단지-월 평균 평당가격 CSV (ym, sgg_cd, umd_nm, apt_nm, ppp, n)
실행: python analysis/tail_story.py <csv> [출력 폴더=analysis/tail_story]

단위는 단지 연평균 평당가격(three_markets.yearly_complexes), 2011~2025년.
- 꼬리 기울기 α: 상위 5%를 꼬리로 고정한 최대우도(Hill) α = 1 + n / Σ ln(x/x_min). 낮을수록 꼬리가 두꺼움.
  시작점을 고정해서 해마다 비교할 수 있다. power-law라는 뜻은 아님
- 꼬리 초과분: 상위 0.3% 실제 가격 ÷ log-normal 하나(log 평균·표준편차)의 같은 분위 − 1
- 자치구 혼합: 구마다 log-normal(μ, σ)을 맞추고 단지 수 비율로 가중해서 더한 분포 (단지 5개 미만 구는 뺌)
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import optimize, stats

HERE = os.path.dirname(os.path.abspath(__file__))
MIN_GU = 5


def _drop_after(y, last):
    return y[y.year <= last]


def load_years(csv, last=2025):
    """단지 연평균 + 구 이름. 12개월 다 찬 해 중 last까지."""
    sys.path.insert(0, HERE)
    sys.path.insert(0, os.path.join(HERE, "..", "src"))
    from three_markets import yearly_complexes
    from apt_pipeline.config import SEOUL_GU
    y = yearly_complexes(csv)
    y["gu"] = y.sgg_cd.map(SEOUL_GU)
    return _drop_after(y, last).reset_index(drop=True)


def hill_alpha(x, q=0.05):
    x = np.asarray(x, float)
    xmin = np.quantile(x, 1 - q)
    t = x[x >= xmin]
    s = np.log(t / xmin).sum()
    if len(t) < 2 or s <= 0:
        raise ValueError(f"꼬리 단지가 너무 적음 ({len(t)}개)")
    return 1 + len(t) / s


def boot_alpha(x, q=0.05, reps=2000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    return np.array([hill_alpha(rng.choice(x, len(x)), q) for _ in range(reps)])


def cutoff_alphas(x, cuts=(0.30, 0.20, 0.10, 0.05, 0.02)):
    """꼬리 시작점(상위 몇 %)별 α. power-law면 평평, log-normal 계열이면 위로 갈수록 커짐."""
    return {c: hill_alpha(x, c) for c in cuts}


def lognormal_excess(x, p=0.997):
    lx = np.log(np.asarray(x, float))
    pred = np.exp(lx.mean() + lx.std(ddof=1) * stats.norm.ppf(p))
    return np.quantile(np.exp(lx), p) / pred - 1


def gu_params(df):
    """구별 log-normal (index gu, 열 mu, sd, n, w). 단지 5개 미만 구는 뺀다."""
    g = np.log(df.ppp).groupby(df.gu)
    p = pd.DataFrame({"mu": g.mean(), "sd": g.std(ddof=1), "n": g.size()})
    p = p[p.n >= MIN_GU].copy()
    p["w"] = p.n / p.n.sum()
    return p


def _root(f, lo, hi):
    return np.exp(optimize.brentq(f, lo, hi, xtol=1e-10))


def mixture_quantile(params, p):
    mu, sd, w = params.mu.values, params.sd.values, params.w.values
    lo, hi = mu.min() - 10 * sd.max(), mu.max() + 10 * sd.max()
    return _root(lambda t: (w * stats.norm.sf((t - mu) / sd)).sum() - (1 - p), lo, hi)


def hybrid_quantile(df, keep_real, p=0.997):
    """keep_real 구는 실제 단지 그대로, 나머지 구는 log-normal로 바꾼 분포의 p 분위."""
    real = np.log(df[df.gu.isin(keep_real)].ppp.values)
    par = gu_params(df[~df.gu.isin(keep_real)])
    mu, sd, n = par.mu.values, par.sd.values, par.n.values
    N = len(real) + n.sum()
    lo = min([*(mu - 10 * sd), *([real.min()] if len(real) else [])]) - 1
    hi = max([*(mu + 10 * sd), *([real.max()] if len(real) else [])]) + 1
    return _root(lambda t: ((real >= t).sum() + (n * stats.norm.sf((t - mu) / sd)).sum()) / N - (1 - p), lo, hi)


def cohort_index(df_all, base_year, q=0.97, gus=("강남구", "서초구")):
    """base_year의 gus 최상위(q 이상) 단지와 가운데(40~60%) 단지를 그대로 추적. 중앙값, base_year = 100."""
    key = ["sgg_cd", "umd_nm", "apt_nm"]
    d = df_all[df_all.gu.isin(gus)]
    b = d[d.year == base_year]
    groups = {"top": b[b.ppp >= b.ppp.quantile(q)][key],
              "mid": b[(b.ppp >= b.ppp.quantile(0.4)) & (b.ppp <= b.ppp.quantile(0.6))][key]}
    out = {}
    for name, members in groups.items():
        m = d.merge(members, on=key)
        med = m.groupby("year").ppp.median()
        out[name] = med / med[base_year] * 100
        out[name + "_n"] = m.groupby("year").size()
    return pd.DataFrame(out).sort_index()


# ---------------------------------------------------------------- 표

GS = ["강남구", "서초구"]
MID5 = ["용산구", "성동구", "송파구"]
GROUP_COLORS = {"강남구": "#c53030", "서초구": "#dd6b20", "용산·성동·송파": "#d69e2e", "나머지 20개 구": "#a0aec0"}


def _group(gu):
    return gu if gu in GS else ("용산·성동·송파" if gu in MID5 else "나머지 20개 구")


def lognormal_pred(x, p):
    lx = np.log(np.asarray(x, float))
    return np.exp(lx.mean() + lx.std(ddof=1) * stats.norm.ppf(p))


def yearly_table(y, reps=2000):
    """연도별 σ, 지니, α(95% 구간), 꼬리 초과분(실제·혼합·강남·서초만 실제), 강남·서초 안 꼬리. 부트스트랩 표본도 같이 돌려줌."""
    sys.path.insert(0, os.path.join(HERE, "..", "src"))
    from apt_pipeline.fitting import gini
    rows, boots = [], {}
    for yr, d in y.groupby("year"):
        x = d.ppp.values
        bs = boot_alpha(x, reps=reps, seed=int(yr))
        boots[yr] = bs
        pred = lognormal_pred(x, 0.997)
        gs = d[d.gu.isin(GS)].ppp.values
        rows.append(dict(
            year=yr, n=len(x), gs_n=len(gs),
            sigma=np.log(x).std(ddof=1), gini=gini(x),
            alpha=hill_alpha(x), alpha_lo=np.percentile(bs, 2.5), alpha_hi=np.percentile(bs, 97.5),
            excess=np.quantile(x, 0.997) / pred - 1,
            excess_mix=mixture_quantile(gu_params(d), 0.997) / pred - 1,
            excess_gs_real=hybrid_quantile(d, GS) / pred - 1,
            gs_tail_p95=lognormal_excess(gs, 0.95), gs_tail_p97=lognormal_excess(gs, 0.97),
            gs_tail_p99=lognormal_excess(gs, 0.99)))
    return pd.DataFrame(rows), boots


def alpha_diff_table(boots, alpha):
    """α 연도 차이와 95% 구간 (해마다 따로 뽑은 부트스트랩끼리 뺌). 구간이 0을 안 걸치면 흔들림 밖."""
    base = [yr for yr in range(2011, 2022) if yr in boots]
    pairs = {"2025 - 2011~2021 평균": (2025, base), "2024 - 2011~2021 평균": (2024, base),
             "2025 - 2021": (2025, [2021]), "2018 - 2017": (2018, [2017]), "2018 - 2019": (2018, [2019])}
    rows = []
    for name, (a, bs) in pairs.items():
        if a not in boots or any(b not in boots for b in bs):
            continue
        diff = boots[a] - np.mean([boots[b] for b in bs], axis=0)
        point = alpha[a] - np.mean([alpha[b] for b in bs])
        lo, hi = np.percentile(diff, [2.5, 97.5])
        rows.append(dict(비교=name, 차이=point, lo=lo, hi=hi, 흔들림밖=not (lo <= 0 <= hi)))
    return pd.DataFrame(rows)


def composition_table(y):
    """상위 0.3% 가격대를 어느 구가 채우나. 혼합 기준(구별 log-normal이 그 가격 위에 두는 몫)과 실제 단지 수."""
    rows = []
    for yr, d in y.groupby("year"):
        par = gu_params(d)
        q = mixture_quantile(par, 0.997)
        share = par.w * stats.norm.sf((np.log(q) - par.mu) / par.sd)
        share = (share / share.sum()).groupby(_group).sum()
        top = d[d.ppp >= np.quantile(d.ppp, 0.997)]
        cnt = top.gu.map(_group).value_counts()
        rows.append({"year": yr, **{f"혼합_{k}": share.get(k, 0.0) for k in GROUP_COLORS},
                     **{f"실제단지수_{k}": int(cnt.get(k, 0)) for k in GROUP_COLORS}})
    return pd.DataFrame(rows)


def drop_table(y):
    """강남·서초(또는 고가 5개 구)를 빼면 꼬리 초과분이 얼마나 줄어드나."""
    rows = []
    for yr, d in y.groupby("year"):
        rows.append(dict(year=yr, 전체=lognormal_excess(d.ppp),
                         강남서초_뺌=lognormal_excess(d[~d.gu.isin(GS)].ppp),
                         고가5개구_뺌=lognormal_excess(d[~d.gu.isin(GS + MID5)].ppp)))
    return pd.DataFrame(rows)


CUTS = (0.30, 0.20, 0.10, 0.05, 0.02)


def cutoff_table(y, sim=400_000):
    """자르는 위치별 α: 실제, 자치구 혼합(모의 표본), log-normal 하나(모의 표본). Eeckhout(2004) 방식."""
    rows = []
    for yr, d in y.groupby("year"):
        rng = np.random.default_rng(int(yr))
        lx = np.log(d.ppp.values)
        par = gu_params(d)
        k = rng.choice(len(par), sim, p=par.w.values)
        mix = np.exp(rng.normal(par.mu.values[k], par.sd.values[k]))
        ln = np.exp(rng.normal(lx.mean(), lx.std(ddof=1), sim))
        for src, x in (("data", d.ppp.values), ("mixture", mix), ("lognormal", ln)):
            a = cutoff_alphas(x, CUTS)
            rows.append({"year": yr, "src": src, **{f"{int(c * 100)}%": a[c] for c in CUTS}})
    return pd.DataFrame(rows)


def top_complexes(y, years=(2017, 2021, 2025), k=5):
    rows = []
    for yr in years:
        d = y[(y.year == yr) & y.gu.isin(GS)].nlargest(k, "ppp")
        for i, r in enumerate(d.itertuples(), 1):
            rows.append(dict(year=yr, 순위=i, gu=r.gu, umd_nm=r.umd_nm, apt_nm=r.apt_nm, ppp=round(r.ppp)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 대책 시점

# README '대책 전후' 표의 10개. 대책은 발표일, 토허제는 발효일. 내용은 짧게.
# 11·3 https://www.korea.kr/briefing/policyBriefingView.do?newsId=148824250 (청약 조정대상지역, 전매제한·1순위·재당첨 제한)
# 8·2  https://www.korea.kr/briefing/policyBriefingView.do?newsId=148840571 (서울 투기과열지구, 11개 구 투기지역, LTV·DTI 40%, 다주택 양도세 중과)
# 9·13 https://www.dailian.co.kr/news/view/739277/ (종부세 세율·과표 강화, 주택 보유 세대 규제지역 주담대 금지)
# 7·10 https://www.korea.kr/briefing/policyBriefingView.do?newsId=148874567 (다주택 취득세 8·12%, 종부세 최고 6%, 양도세 중과 +10%p)
# 12·16, 토허제 날짜, 6·27, 10·15는 src/apt_pipeline/policies.py 출처 그대로
POLICIES = [
    ("2016-11-03", "11·3 청약 조정지역·전매 제한", "대출", "r"),
    ("2017-08-02", "8·2 투기지역·LTV 40%·양도세 중과", "대출", "r"),
    ("2018-09-13", "9·13 종부세 강화·다주택 주담대 금지", "913", "r"),
    ("2019-12-16", "12·16 15억 초과 주담대 금지", "대출", "r"),
    ("2020-06-23", "토허제 잠실·삼성·청담·대치", "토허", "r"),
    ("2020-07-10", "7·10 다주택 취득·종부·양도세 중과", "대출", "l"),
    ("2021-04-27", "토허제 압구정·여의도·목동·성수", "토허", "r"),
    ("2025-03-24", "토허제 강남3구·용산", "토허", "r"),
    ("2025-06-27", "6·27 주담대 6억 한도", "대출", "r"),
    ("2025-10-15", "10·15 고가주택 대출 축소·토허제 서울 전역", "토허", "l"),
]
POLICY_STYLE = {"대출": ("#718096", "--", 1.0), "토허": ("#805ad5", ":", 1.1), "913": ("#e53e3e", "--", 1.8)}
POLICY_NOTE = ("세로선 = 대책 발표일·토허제 발효일 (회색 파선 대출·세제, 보라 점선 토허제, 빨간 선 9·13). "
               "시점 표시일 뿐 원인을 뜻하지 않음.")


def year_frac(date):
    """'2018-09-13' → 2018.70 (그해 안 위치)."""
    import datetime as dt
    d = dt.date.fromisoformat(date)
    s = dt.date(d.year, 1, 1)
    return d.year + (d - s).days / (dt.date(d.year + 1, 1, 1) - s).days


# ---------------------------------------------------------------- 그림

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def _policy_lines(ax, labels=True):
    tr = ax.get_xaxis_transform()
    for date, name, kind, side in POLICIES:
        c, ls, lw = POLICY_STYLE[kind]
        x = year_frac(date)
        ax.axvline(x, color=c, lw=lw, ls=ls, zorder=1)
        if labels:
            ax.text(x + (-0.03 if side == "r" else 0.1), 0.985, name, transform=tr, rotation=90, fontsize=7.5,
                    color=c, ha="right" if side == "r" else "left", va="top",
                    fontweight="bold" if kind == "913" else "normal")


def _year_axis(ax, first=2011, last=2025, labels=True):
    """눈금은 해 경계, 연도 글자는 칸 가운데. 연 값은 그해 가운데(+0.5)에 찍는다."""
    ax.set_xlim(first, last + 1)
    ax.set_xticks(range(first, last + 2))
    ax.set_xticklabels([])
    ax.tick_params(axis="x", length=6)
    ax.grid(axis="x", color="#edf2f7", lw=0.8)
    if labels:
        tr = ax.get_xaxis_transform()
        for yr in range(first, last + 1):
            ax.text(yr + 0.5, -0.025, str(yr), transform=tr, ha="center", va="top", fontsize=9)


def _pct(ax, sign=True):
    from matplotlib.ticker import FuncFormatter
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0f}%" if sign else f"{v:.0f}%"))


def _loglog(ax, n):
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(0.5 / n, 0.6)
    ax.yaxis.set_major_locator(FixedLocator([0.5, 0.1, 0.01, 0.001, 0.0001]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 100:g}%"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if str(int(round(v)))[0] in "2468" else ""))


def fig_alpha(R, path):
    plt = _plt()
    mid = R.year + 0.5
    fig, a = plt.subplots(figsize=(11.5, 5))
    a.fill_between(mid, R.alpha_lo, R.alpha_hi, color="#bee3f8", alpha=0.8, lw=0, label="95% 신뢰구간")
    a.plot(mid, R.alpha, "-o", color="#2b6cb0", lw=2.4, label="α")
    _policy_lines(a)
    _year_axis(a)
    a.set_ylim(min(4.2, R.alpha_lo.min() - 0.2), max(7.9, R.alpha_hi.max() + 1.0))
    a.set_title("꼬리 기울기 α", loc="left", fontweight="bold")
    a.set_ylabel("낮을수록 꼬리가 두꺼움", fontsize=9)
    a.legend(frameon=False, fontsize=9, loc="lower left")
    a.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.01, "α = 상위 5% 단지로 잰 꼬리 기울기, 점 = 그해 평균. " + POLICY_NOTE, fontsize=8.5, color="#555")
    plt.tight_layout(rect=(0, 0.04, 1, 1))
    plt.savefig(path, dpi=140)
    plt.close(fig)


def fig_between(y, path, years=(2011, 2018, 2025)):
    plt = _plt()
    fig, axes = plt.subplots(1, len(years), figsize=(15, 5), sharey=True)
    for ax, yr in zip(axes, years):
        d = y[y.year == yr]
        x = np.sort(d.ppp.values)
        n, lx = len(x), np.log(x)
        ccdf = 1 - np.arange(n) / n
        grid = np.geomspace(np.quantile(x, 0.5), x.max() * 1.15, 300)
        lg = np.log(grid)
        par = gu_params(d)
        mix = sum(r.w * stats.norm.sf((lg - r.mu) / r.sd) for r in par.itertuples())
        xmin = np.quantile(x, 0.95)
        a = hill_alpha(x)
        pg = grid[grid >= xmin]
        keep = x >= np.quantile(x, 0.5)
        ax.scatter(x[keep], ccdf[keep], s=6, color="#4a5568", label="실제 단지", zorder=3)
        ax.plot(grid, stats.norm.sf((lg - lx.mean()) / lx.std(ddof=1)), color="#2b6cb0", lw=2, label="log-normal 하나")
        ax.plot(pg, 0.05 * (pg / xmin) ** (1 - a), color="#dd6b20", lw=2, label="power-law (상위 5%부터)")
        ax.plot(grid, mix, "--", color="#2f855a", lw=1.6, label="자치구 log-normal 혼합")
        ax.axvline(xmin, color="#999", lw=0.8, ls=":")
        ax.text(xmin * 1.02, 0.4, "상위 5%", fontsize=9, color="#666")
        _loglog(ax, n)
        ax.text(0.97, 0.95, f"α = {a:.2f}", transform=ax.transAxes, ha="right", fontsize=9, color="#dd6b20")
        ax.set_title(f"{yr}년 · 단지 {n:,}곳", loc="left", fontweight="bold")
        ax.set_xlabel("단지 평당가격 (만원, log 축)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("이 가격 이상인 단지 비율 (log 축)")
    axes[0].legend(fontsize=9, frameon=False, loc="lower left")
    fig.suptitle("꼬리는 두 선 사이", x=0.01, ha="left", fontweight="bold", fontsize=14)
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close(fig)


def fig_regions(y, C, path, year=2025):
    plt = _plt()
    from matplotlib.ticker import FuncFormatter
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5))
    cols = [f"혼합_{k}" for k in GROUP_COLORS]
    a.stackplot(C.year + 0.5, (C[cols] * 100).T.values, colors=list(GROUP_COLORS.values()), labels=list(GROUP_COLORS))
    _year_axis(a)
    a.grid(False)
    a.set_ylim(0, 100)
    _pct(a, sign=False)
    a.set_title("상위 0.3% 가격대를 채우는 구", loc="left", fontweight="bold")
    a.legend(frameon=False, loc="lower left", fontsize=9)
    d = y[y.year == year]
    par = gu_params(d)
    x = np.sort(d.ppp.values)
    n, lx = len(x), np.log(x)
    grid = np.geomspace(np.quantile(x, 0.5), x.max() * 1.1, 300)
    lg = np.log(grid)
    parts = {k: np.zeros_like(grid) for k in GROUP_COLORS}
    for g, r in par.iterrows():
        parts[_group(g)] += r.w * stats.norm.sf((lg - r.mu) / r.sd)
    order = list(reversed(GROUP_COLORS))
    b.stackplot(grid, [parts[k] for k in order], colors=[GROUP_COLORS[k] for k in order], alpha=0.85)
    keep = x >= np.quantile(x, 0.5)
    b.scatter(x[keep], (1 - np.arange(n) / n)[keep], s=4, color="k", label="실제 단지", zorder=3)
    b.plot(grid, stats.norm.sf((lg - lx.mean()) / lx.std(ddof=1)), color="#2b6cb0", lw=2, label="log-normal 하나")
    _loglog(b, n)
    b.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    b.set_title(f"{year}년 구별 분포 쌓기", loc="left", fontweight="bold")
    b.set_xlabel("단지 평당가격 (만원, log 축)")
    b.set_ylabel("이 가격 이상인 단지 비율 (log 축)")
    b.legend(frameon=False, loc="lower left", fontsize=9)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.01, "왼쪽: 구마다 log-normal을 맞춰 단지 수 비율로 더한 분포에서, 서울 상위 0.3% 가격 위에 있는 몫을 구별로 나눔. "
             "오른쪽: 색 띠를 쌓은 높이 = 자치구 혼합.", fontsize=8.5, color="#555")
    plt.tight_layout(rect=(0, 0.04, 1, 1))
    plt.savefig(path, dpi=140)
    plt.close(fig)


def fig_residual(R, path):
    plt = _plt()
    mid = R.year + 0.5
    fig, (a, b) = plt.subplots(2, 1, figsize=(11.5, 8.5), sharex=True, gridspec_kw=dict(height_ratios=[1.3, 1]))
    a.plot(mid, R.excess * 100, "-o", color="#2d3748", lw=2.4, label="실제")
    a.plot(mid, R.excess_mix * 100, "--", color="#2f855a", lw=1.8, label="25개 구 모두 log-normal로 바꾼 혼합")
    a.plot(mid, R.excess_gs_real * 100, ":", color="#c53030", lw=2.2, marker="s", ms=4,
           label="강남·서초만 실제 단지, 나머지 23개 구는 log-normal")
    a.axhline(0, color="#999", lw=0.8)
    a.set_title("꼬리 초과분", loc="left", fontweight="bold")
    a.set_ylabel("상위 0.3% 가격 ÷ log-normal 하나 - 1", fontsize=9)
    _pct(a)
    lo = min(R.excess.min(), R.excess_mix.min(), R.excess_gs_real.min()) * 100
    hi = max(R.excess.max(), R.excess_mix.max(), R.excess_gs_real.max()) * 100
    a.set_ylim(lo - 4, hi + 22)
    a.legend(frameon=False, fontsize=9, loc="lower left")
    v = R.gs_tail_p97 * 100
    b.bar(mid, v, width=0.7, color=["#c53030" if t > 0 else "#2b6cb0" for t in v])
    b.axhline(0, color="k", lw=0.8)
    b.set_title("강남·서초 안 꼬리", loc="left", fontweight="bold")
    b.set_ylabel("두 구 상위 3% 가격 ÷ 두 구 log-normal - 1", fontsize=9)
    _pct(b)
    for ax in (a, b):
        _policy_lines(ax, labels=ax is a)
        _year_axis(ax, labels=ax is b)
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.01, "점·막대 = 그해 평균. 빨강 막대 = 두 구 안에서 최상위가 위로 늘어짐, 파랑 = 눌림. " + POLICY_NOTE,
             fontsize=8.5, color="#555")
    plt.tight_layout(rect=(0, 0.03, 1, 1))
    plt.savefig(path, dpi=140)
    plt.close(fig)


def fig_cutoff(T, path, years=(2011, 2018, 2025)):
    plt = _plt()
    cols = [f"{int(c * 100)}%" for c in CUTS]
    xs = [int(c * 100) for c in CUTS]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw=dict(width_ratios=[1.2, 1]))
    colors = dict(zip(years, ["#2b6cb0", "#b7791f", "#c53030"]))
    for yr, c in colors.items():
        g = T[T.year == yr].set_index("src")
        a.plot(xs, g.loc["data", cols], "-o", color=c, lw=2.2, label=f"{yr} 실제")
        a.plot(xs, g.loc["mixture", cols], "--", color=c, lw=1.4, label=f"{yr} 자치구 혼합")
        a.plot(xs, g.loc["lognormal", cols], ":", color=c, lw=1.4, label=f"{yr} log-normal 하나")
        a.hlines(g.loc["data", "30%"], 30, 2, color=c, lw=0.8, alpha=0.35)
    a.set_xscale("log")
    a.invert_xaxis()
    a.set_xticks(xs)
    a.set_xticklabels([f"상위 {x}%" for x in xs])
    a.minorticks_off()
    a.set_ylabel("α")
    a.set_title("자르는 위치별 α", loc="left", fontweight="bold")
    a.legend(fontsize=8, ncol=3, loc="upper left", frameon=False)
    d = T[T.src == "data"].set_index("year")
    m = T[T.src == "mixture"].set_index("year")
    rise, mrise = d["5%"] - d["30%"], m["5%"] - m["30%"]
    b.bar(rise.index, rise.values, color="#4a5568", label="실제")
    b.scatter(mrise.index, mrise.values, color="#2f855a", zorder=3, s=22, label="자치구 혼합")
    b.axhline(0, color="k", lw=0.8)
    b.set_title("α(상위 5%) - α(상위 30%)", loc="left", fontweight="bold")
    b.set_xticks(rise.index)
    b.set_xticklabels([f"'{yr % 100:02d}" for yr in rise.index])
    b.legend(frameon=False, fontsize=9)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.01, "power-law면 어디서 잘라도 α가 같아서 왼쪽 선이 옅은 가로선처럼 평평하고, 오른쪽 막대는 0이어야 함 (Eeckhout 2004 방식).",
             fontsize=8.5, color="#555")
    plt.tight_layout(rect=(0, 0.04, 1, 1))
    plt.savefig(path, dpi=140)
    plt.close(fig)


def fig_months(csv, monthly_csv, path, k=4):
    """서울 전체 월별 log-normal이 검정을 통과한 달 k개: log 가격 히스토그램 + 피팅한 log-normal."""
    plt = _plt()
    mo = pd.read_csv(monthly_csv).sort_values("ks_p", ascending=False).head(k).sort_values("ym")
    m = pd.read_csv(csv, usecols=["ym", "ppp"])
    fig, axes = plt.subplots(1, k, figsize=(3.6 * k, 3.4), sharey=True)
    for ax, r in zip(axes, mo.itertuples()):
        lx = np.log(m[m.ym == r.ym].ppp.values)
        mu, sd = lx.mean(), lx.std()
        ax.hist(lx, bins=40, density=True, color="#cbd5e0", edgecolor="white")
        g = np.linspace(lx.min(), lx.max(), 200)
        ax.plot(g, stats.norm.pdf(g, mu, sd), color="#2b6cb0", lw=2)
        ticks = [1000, 2000, 4000, 8000, 16000]
        ax.set_xticks([np.log(t) for t in ticks if lx.min() <= np.log(t) <= lx.max()])
        ax.set_xticklabels([f"{t:,}" for t in ticks if lx.min() <= np.log(t) <= lx.max()])
        y, mth = r.ym.split("-")
        ax.set_title(f"{y}년 {int(mth)}월", loc="left", fontweight="bold")
        ax.text(0.97, 0.95, f"단지 {len(lx):,}곳, p = {r.ks_p:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=9, color="#555")
        ax.set_xlabel("단지 평당가격 (만원, log 축)")
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
    fig.text(0.01, 0.01, "회색 = 실제 단지, 파란 선 = log-normal. p는 KS 검정(Lilliefors 방식), 0.1 이상이면 통과.", fontsize=8.5, color="#555")
    plt.tight_layout(rect=(0, 0.05, 1, 1))
    plt.savefig(path, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------- 실행

def main(csv, out):
    os.makedirs(out, exist_ok=True)
    y = load_years(csv)
    R, boots = yearly_table(y)
    D = alpha_diff_table(boots, R.set_index("year").alpha)
    C = composition_table(y)
    T = cutoff_table(y)
    tables = {"yearly": R, "alpha_diff": D, "composition": C, "drop_gangnam_seocho": drop_table(y),
              "cohort_2017": cohort_index(y, 2017).reset_index(), "cutoff_alpha": T, "top_gs": top_complexes(y)}
    for name, df in tables.items():
        df.to_csv(os.path.join(out, f"{name}.csv"), index=False, encoding="utf-8-sig")
    fig_alpha(R, os.path.join(HERE, "..", "docs", "tail_alpha.png"))
    fig_between(y, os.path.join(out, "fig_b_between.png"))
    fig_regions(y, C, os.path.join(out, "fig_c_regions.png"))
    fig_residual(R, os.path.join(out, "fig_d_residual.png"))
    fig_cutoff(T, os.path.join(out, "fig_e_cutoff.png"))
    monthly = os.path.join(HERE, "lognormal_full_fit", "monthly.csv")  # lognormal_full_fit.py 결과
    if os.path.exists(monthly):
        fig_months(csv, monthly, os.path.join(out, "fig_a_months.png"))
    pd.set_option("display.width", 200)
    print(R.round(3).to_string(index=False))
    print(D.round(2).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("사용법: python analysis/tail_story.py <complex_month.csv> [출력 폴더]")
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "tail_story"))
