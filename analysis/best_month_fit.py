"""가장 잘 맞는 달 찾기: 몸통 log-normal + 꼬리 power-law (선행연구 방식) 그림.

입력: 단지-월 평균 평당가격 CSV (ym, sgg_cd, umd_nm, apt_nm, ppp, n)
실행: python analysis/best_month_fit.py <csv> [출력 폴더]

매달 그달 거래된 단지(2019 인턴과 같은 월 단면)로
  몸통 = 95% 분위 아래 → log-normal MLE (log 가격 평균·표준편차), 적합도 = KS 거리 D
  꼬리 = 95.0~99.7% 분위 (논문) → 누적분포 1 − F(x) ~ x^−α 에 OLS, 적합도 = 잘린 power-law와의 KS 거리 D
점수 = D_몸통·√n_몸통 + D_꼬리·√n_꼬리 (표본 크기가 달라도 비교되게 √n을 곱함), 가장 작은 달 = 가장 잘 맞는 달
그 달의 꼬리는 같은 구간에서 power-law와 log-normal을 둘 다 MLE로 맞춰 Vuong 비교도 한다.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import optimize, stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kim2017_replication import monthly_table  # noqa: E402

LO_Q, HI_Q = 0.95, 0.997
C_DATA, C_LN, C_PL, INK, MUTED = "#2a78d6", "#e34948", "#8b3fd1", "#1f2937", "#64748b"


def ks(x, cdf):
    x = np.sort(x)
    n = len(x)
    c = cdf(x)
    return max((np.arange(1, n + 1) / n - c).max(), (c - np.arange(n) / n).max())


def ccdf_ols(x, lo, hi):
    xs = np.sort(x)
    n = len(xs)
    cc = (n - np.arange(n)) / n
    m = (xs >= lo) & (xs <= hi)
    lx, ly = np.log10(xs[m]), np.log10(cc[m])
    coef = np.polyfit(lx, ly, 1)
    r2 = 1 - ((ly - np.polyval(coef, lx)) ** 2).sum() / ((ly - ly.mean()) ** 2).sum()
    return -coef[0], coef[1], r2, xs[m], cc[m]


def pl_trunc_cdf(x, a, lo, hi):        # 누적분포 지수 a (밀도 지수 a+1), [lo, hi]로 잘림
    return (lo ** -a - x ** -a) / (lo ** -a - hi ** -a)


def month_scores(mdf):
    rows = []
    for ym, d in mdf.groupby("ym"):
        x = d.ppp.to_numpy()
        q95, q997 = np.quantile(x, LO_Q), np.quantile(x, HI_Q)
        body = np.log(x[x < q95])
        Db = stats.kstest(body, "norm", args=(body.mean(), body.std())).statistic
        a, _, r2, t, _ = ccdf_ols(x, q95, q997)
        if len(t) < 40:
            continue
        Dt = ks(t, lambda v: pl_trunc_cdf(v, a, q95, q997))
        rows.append(dict(ym=ym, n=len(x), n_body=len(body), n_tail=len(t), mu=body.mean(), sigma=body.std(),
                         D_body=Db, alpha=a, r2=r2, D_tail=Dt,
                         score=Db * np.sqrt(len(body)) + Dt * np.sqrt(len(t))))
    return pd.DataFrame(rows).sort_values("score")


# ---- 꼬리 Vuong: 같은 구간 [lo, hi]에서 잘린 power-law vs 잘린 log-normal, 둘 다 MLE ----
def pl_mle(t, lo, hi):
    def nll(a):
        return -(len(t) * np.log(a / (lo ** -a - hi ** -a)) - (a + 1) * np.log(t).sum())
    return optimize.minimize_scalar(nll, bounds=(0.05, 30), method="bounded").x


def pl_logpdf(t, a, lo, hi):
    return np.log(a / (lo ** -a - hi ** -a)) - (a + 1) * np.log(t)


def ln_mle(t, lo, hi):
    lt = np.log(t)

    def nll(p):
        mu, s = p[0], np.exp(p[1])
        mass = stats.norm.cdf((np.log(hi) - mu) / s) - stats.norm.cdf((np.log(lo) - mu) / s)
        return np.inf if mass <= 1e-300 else -(stats.norm.logpdf(lt, mu, s).sum() - lt.sum() - len(t) * np.log(mass))
    best = min((optimize.minimize(nll, [m0, np.log(s0)], method="Nelder-Mead", options=dict(maxiter=4000))
                for m0 in (lt.mean(), np.log(lo), np.log(lo) - 1) for s0 in (0.3, 0.6, 1.0)), key=lambda r: r.fun)
    return best.x[0], np.exp(best.x[1])


def ln_logpdf(t, mu, s, lo, hi):
    mass = stats.norm.cdf((np.log(hi) - mu) / s) - stats.norm.cdf((np.log(lo) - mu) / s)
    return stats.norm.logpdf(np.log(t), mu, s) - np.log(t) - np.log(mass)


def vuong(t, lo, hi):
    a = pl_mle(t, lo, hi)
    mu, s = ln_mle(t, lo, hi)
    diff = pl_logpdf(t, a, lo, hi) - ln_logpdf(t, mu, s, lo, hi)
    z = diff.sum() / (np.sqrt(len(t)) * diff.std())
    return a, mu, s, diff.sum(), 2 * stats.norm.sf(abs(z))


def plot(d, row, vu, body_p, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager, rc
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    rc("font", family=font_manager.FontProperties(fname="c:/Windows/Fonts/malgun.ttf").get_name())
    matplotlib.rcParams.update({"axes.unicode_minus": False, "axes.edgecolor": "#cbd5e1", "xtick.color": MUTED,
                                "ytick.color": MUTED, "text.color": INK, "axes.labelcolor": INK})
    x = d.ppp.to_numpy()
    q95, q997 = np.quantile(x, LO_Q), np.quantile(x, HI_Q)
    body = x[x < q95]
    mu, s = np.log(body).mean(), np.log(body).std()
    a_ols, icpt, r2, t, cc = ccdf_ols(x, q95, q997)
    a_mle, mu_t, s_t, R, p = vu

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.2))
    # 몸통: log 가격 히스토그램(밀도) + log-normal
    lb = np.log(body)
    bins = np.histogram_bin_edges(lb, "fd")
    ax1.hist(lb, bins=bins, density=True, color=C_DATA, alpha=.45, edgecolor="white", linewidth=.8,
             label=f"데이터: 몸통 {len(body):,}개 단지")
    g = np.linspace(lb.min(), lb.max(), 400)
    ax1.plot(g, stats.norm.pdf(g, mu, s), color=C_LN, lw=2.4, label=f"log-normal MLE (μ={mu:.2f}, σ={s:.3f})")
    ticks = [v for v in (500, 750, 1000, 1500, 2000, 3000, 4000, 6000) if lb.min() <= np.log(v) <= lb.max()]
    ax1.set_xticks(np.log(ticks))
    ax1.set_xticklabels([f"{v:,}" for v in ticks])
    ax1.set_yticks([])
    ax1.set_xlabel("단지 평당가격 (만원, log 축)")
    ax1.set_title(f"몸통 (95% 분위 아래) → log-normal  ·  KS D = {row.D_body:.3f} (p = {body_p:.2f})", loc="left",
                  fontsize=13.5, fontweight="bold")
    ax1.legend(frameon=False, fontsize=10.5, loc="upper left")

    # 꼬리: 누적분포 log-log + power-law OLS + 같은 구간 log-normal
    ax2.loglog(t, cc, "o", ms=6, mfc="white", mec=C_DATA, mew=1.4, label=f"데이터: 꼬리 {len(t)}개 단지 (95~99.7%)")
    gx = np.geomspace(t.min(), t.max(), 200)
    ax2.loglog(gx, 10 ** (icpt - a_ols * np.log10(gx)), color=C_PL, lw=2.4,
               label=f"power-law OLS (α = {a_ols:.2f}, R² = {r2:.3f})")
    # 같은 구간에 MLE로 맞춘 잘린 log-normal을 누적분포 눈금에 맞춰 그림
    F = lambda v: (stats.norm.cdf((np.log(v) - mu_t) / s_t) - stats.norm.cdf((np.log(q95) - mu_t) / s_t)) / (  # noqa: E731
        stats.norm.cdf((np.log(q997) - mu_t) / s_t) - stats.norm.cdf((np.log(q95) - mu_t) / s_t))
    top, bot = cc.max(), cc.min()
    ax2.loglog(gx, top - (top - bot) * F(gx), color=C_LN, lw=2, ls=(0, (5, 3)), label="같은 구간 log-normal (MLE)")
    xt = [v for v in np.arange(1000, 40001, 500) if t.min() * .98 <= v <= t.max() * 1.02]
    ax2.xaxis.set_major_locator(FixedLocator(xt[::max(1, len(xt) // 6)]))
    ax2.xaxis.set_minor_locator(NullLocator())
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax2.yaxis.set_major_locator(FixedLocator([v for v in (0.05, 0.03, 0.02, 0.01, 0.005, 0.003)
                                              if cc.min() * .9 <= v <= cc.max() * 1.1]))
    ax2.yaxis.set_minor_locator(NullLocator())
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax2.grid(color="#f1f5f9")
    ax2.set_xlabel("단지 평당가격 (만원, log 축)")
    ax2.set_ylabel("P(X ≥ x)  (서울 전체 기준)")
    ax2.set_title(f"꼬리 → power-law  ·  KS D = {row.D_tail:.3f}", loc="left", fontsize=13.5, fontweight="bold")
    ax2.legend(frameon=False, fontsize=10.5, loc="lower left")
    side = "power-law" if R > 0 else "log-normal"
    ax2.text(.98, .97, f"같은 구간 직접 비교(Vuong): {side} 쪽, p = {p:.2f}\n"
                       f"{'구분 안 됨 (p ≥ 0.1)' if p >= .1 else '구분됨'}", transform=ax2.transAxes,
             ha="right", va="top", fontsize=10.5, color=INK)
    for ax in (ax1, ax2):
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    y, m = row.ym.split("-")
    fig.suptitle(f"{y}년 {int(m)}월: 몸통 log-normal · 꼬리 power-law가 가장 잘 맞은 달 (서울 {row.n:,}개 단지)",
                 x=.01, ha="left", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, .95))
    path = f"{out}/best_month_{row.ym}.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def plot_2019style(x, ym, out):
    """2019 인턴 그림과 같은 모양: 몸통 = 보통 축 밀도 점 + log-normal, 꼬리 = log-log 밀도 + OLS 점선(α, MSE)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"xtick.direction": "in", "ytick.direction": "in", "font.size": 11,
                         "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "axes.unicode_minus": True,
                         "axes.edgecolor": "black", "xtick.color": "black", "ytick.color": "black",
                         "text.color": "black", "axes.labelcolor": "black"})
    tag = ym.replace("-", "")
    n = len(x)
    q95, q997 = np.quantile(x, LO_Q), np.quantile(x, HI_Q)
    body = x[x < q95]
    mu, s = np.log(body).mean(), np.log(body).std()
    cnt, edges = np.histogram(body, bins=45, density=True)
    mid = (edges[:-1] + edges[1:]) / 2
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.plot(mid[cnt > 0], cnt[cnt > 0], "o", color="blue", ms=6)
    g = np.linspace(0, body.max(), 500)
    ax.plot(g, stats.lognorm.pdf(g, s, scale=np.exp(mu)), color="red", lw=4, label="lognormal")
    ax.set_xlim(0, body.max() * 1.25)
    ax.set_ylim(0, cnt.max() * 2)
    ax.set_title(tag, fontsize=24)
    ax.set_xlabel("$p$", fontsize=20)
    ax.set_ylabel("$f$", fontsize=20)
    ax.legend(loc="upper right")
    ax.text(.03, .95, f"$\\mu$ = {mu:.4f}\n$\\sigma$ = {s:.4f}\nbody n = {len(body)}", transform=ax.transAxes,
            va="top", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{out}/{tag}_body_2019style.png", dpi=110)
    plt.close(fig)

    tail = x[(x >= q95) & (x <= q997)]
    e = np.geomspace(q95, q997, 13)
    c, _ = np.histogram(tail, bins=e)
    f = c / (n * np.diff(e))                      # 서울 전체 기준 밀도
    m = np.sqrt(e[:-1] * e[1:])
    k = f > 0
    coef = np.polyfit(np.log10(m[k]), np.log10(f[k]), 1)
    pred = 10 ** np.polyval(coef, np.log10(m[k]))
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.loglog(m[k], f[k], "o", mfc="none", mec="blue", ms=7, label="data")
    ax.loglog(m[k], pred, "--", color="red", lw=1.5,
              label=f"alpha = {-coef[0]:.6f}\n MSE = {np.mean((f[k] - pred) ** 2):.6e}")
    ax.set_xlim(q95 * .7, q997 * 1.4)
    ax.set_ylim(f[k].min() / 5, f[k].max() * 5)
    ax.set_title(f"{tag} Power law tail Fitting 95 percent", fontsize=13)
    ax.set_xlabel("$p$", fontsize=20)
    ax.set_ylabel("$f$", fontsize=20)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(f"{out}/{tag}_tail_2019style.png", dpi=110)
    plt.close(fig)

    # 2019년 초안에 적힌 방법대로 누적분포 1 − F(p)에 직선(OLS)을 맞춘 그림
    xs = np.sort(x)
    cc = (n - np.arange(n)) / n
    mm = (xs >= q95) & (xs <= q997)
    lx, ly = np.log10(xs[mm]), np.log10(cc[mm])
    co = np.polyfit(lx, ly, 1)
    r2 = 1 - ((ly - np.polyval(co, lx)) ** 2).sum() / ((ly - ly.mean()) ** 2).sum()
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.loglog(xs[mm], cc[mm], "o", mfc="none", mec="blue", ms=6, label="data")
    g = np.geomspace(xs[mm].min(), xs[mm].max(), 50)
    ax.loglog(g, 10 ** np.polyval(co, np.log10(g)), "--", color="red", lw=1.8,
              label=f"alpha = {-co[0]:.4f}\n R$^2$ = {r2:.4f}")
    ax.set_xlim(q95 * .85, q997 * 1.2)
    ax.set_ylim(cc[mm].min() / 2, cc[mm].max() * 2)
    ax.set_title(f"{tag} Power law tail Fitting 95 percent (CDF)", fontsize=13)
    ax.set_xlabel("$p$", fontsize=20)
    ax.set_ylabel("$1-F(p)$", fontsize=16)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(f"{out}/{tag}_tail_cdf_2019style.png", dpi=110)
    plt.close(fig)


def main(csv, out="analysis/best_month_fit"):
    os.makedirs(out, exist_ok=True)
    mdf = monthly_table(csv)
    sc = month_scores(mdf)
    sc.round(4).to_csv(f"{out}/month_scores.csv", index=False)
    pd.set_option("display.width", 200)
    print("== 가장 잘 맞는 달 10개 (점수 작을수록 좋음) ==")
    print(sc.head(10).round(4).to_string(index=False))
    print(f"\n180개월 중 앙값: 몸통 D {sc.D_body.median():.3f}, 꼬리 D {sc.D_tail.median():.3f}, α {sc.alpha.median():.2f}")
    best = sc.iloc[0]
    d = mdf[mdf.ym == best.ym]
    x = d.ppp.to_numpy()
    q95, q997 = np.quantile(x, LO_Q), np.quantile(x, HI_Q)
    t = x[(x >= q95) & (x <= q997)]
    vu = vuong(t, q95, q997)
    lx = np.log(x[x < q95])
    rng = np.random.default_rng(0)
    d0 = best.D_body
    boot = [stats.kstest(z, "norm", args=(z.mean(), z.std())).statistic >= d0
            for z in (rng.normal(lx.mean(), lx.std(), len(lx)) for _ in range(500))]
    print(f"\n{best.ym}: 몸통 log-normal Lilliefors p = {np.mean(boot):.2f}, 꼬리 power-law α(OLS) = {best.alpha:.2f}, "
          f"R² = {best.r2:.3f}, Vuong R = {vu[3]:.2f} (양수면 power-law 쪽), p = {vu[4]:.2f}")
    print(plot(d, best, vu, np.mean(boot), out))
    plot_2019style(x, best.ym, out)


if __name__ == "__main__":
    main(*sys.argv[1:])
