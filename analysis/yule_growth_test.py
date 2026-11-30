"""율 과정 가정 검정 1: 비례 성장(Gibrat)과 상호작용 c(herding)를 단지 패널에서 직접 추정.

입력: 단지 × 평형 × 연도 패널 CSV (export_unit_year.py 결과)
실행: python analysis/yule_growth_test.py <csv> [출력 폴더]

단위 = (자치구, 법정동, 단지, 평형). l_t = 그해 log 평당가격 평균, 연간 성장률 g = l_{t+1} − l_t.
가격 수준을 둘로 나눈다.
    w_t = l_t − μ_구,t        같은 구 안에서의 위치
    b_t = μ_구,t − μ_서울,t    그 구가 서울 전체에서 어디에 있는지
회귀: g = a + β_w·w_t + β_b·b_t
    β = 0  → 비례 성장 (율 과정 / Gibrat: 성장률이 가격 수준과 무관)
    β < 0  → 평균 쪽으로 끌려감 (c = −β > 0, 수렴). β_w는 같은 구 평균 쪽, β_b는 서울 평균 쪽
    β > 0  → 비쌀수록 더 오름 (부익부가 비례 성장보다 강함, 발산)

평균으로의 회귀 편향: l_t에 측정 잡음(그해 거래 몇 건)이 있으면 g에 −잡음이 들어가 OLS β가 저절로 음수가 된다.
그래서 l_t를 전년도 위치(w_{t−1}, b_{t−1})로 도구변수(IV) 추정한다. 표준오차는 자치구로 군집(클러스터).
"""
import os
import sys

import numpy as np
import pandas as pd

KEY = ["sgg_cd", "umd_nm", "apt_nm", "ptype"]


def iv(y, X, Z, groups):
    """정확 식별 IV (Z = X면 OLS). 자치구 군집 표준오차."""
    A = np.linalg.inv(Z.T @ X)
    beta = A @ (Z.T @ y)
    u = y - X @ beta
    meat = np.zeros((X.shape[1], X.shape[1]))
    for g in np.unique(groups):
        s = Z[groups == g].T @ u[groups == g]
        meat += np.outer(s, s)
    G = len(np.unique(groups))
    V = A @ meat @ A.T * G / (G - 1)
    return beta, np.sqrt(np.diag(V))


def build(csv):
    p = pd.read_csv(csv, dtype={"sgg_cd": str})
    p = p[np.isfinite(p.mlog)].rename(columns={"mlog": "l"})
    mu_s = p.groupby("year").l.transform("mean")
    mu_g = p.groupby(["year", "sgg_cd"]).l.transform("mean")
    p["w"], p["b"] = p.l - mu_g, mu_g - mu_s
    p["noise"] = p.vlog / p.n                               # 그해 평균의 잡음 분산 (n≥2일 때만 값)
    cur = p[KEY + ["year", "l", "w", "b", "n", "noise", "build_year"]]
    nxt = p[KEY + ["year", "l", "n", "noise"]].assign(year=lambda d: d.year - 1).rename(
        columns={"l": "l_next", "n": "n_next", "noise": "noise_next"})
    lag = p[KEY + ["year", "w", "b", "l"]].assign(year=lambda d: d.year + 1).rename(
        columns={"w": "w_lag", "b": "b_lag", "l": "l_lag"})
    pair = cur.merge(nxt, on=KEY + ["year"])
    pair["g"] = pair.l_next - pair.l
    return pair, pair.merge(lag, on=KEY + ["year"])


def fit_pair(d):
    y = d.g.to_numpy()
    one = np.ones(len(d))
    X = np.c_[one, d.w, d.b]
    Z = np.c_[one, d.w_lag, d.b_lag]
    gr = d.sgg_cd.to_numpy()
    (_, bw, bb), (_, sw, sb) = iv(y, X, Z, gr)
    X1, Z1 = np.c_[one, d.w + d.b], np.c_[one, d.w_lag + d.b_lag]
    (_, b1), (_, s1) = iv(y, X1, Z1, gr)
    (_, o1), _ = iv(y, X1, X1, gr)
    return dict(n=len(d), ols_beta=o1, iv_beta=b1, iv_beta_se=s1,
                beta_w=bw, beta_w_se=sw, beta_b=bb, beta_b_se=sb)


def pooled(d):
    """연도 고정효과(연도별로 빼기) + IV."""
    cols = ["g", "w", "b", "w_lag", "b_lag"]
    dm = d[cols] - d.groupby("year")[cols].transform("mean")
    (bw, bb), (sw, sb) = iv(dm.g.to_numpy(), dm[["w", "b"]].to_numpy(), dm[["w_lag", "b_lag"]].to_numpy(),
                            d.sgg_cd.to_numpy())
    return dict(n=len(d), beta_w=bw, beta_w_se=sw, beta_b=bb, beta_b_se=sb)


def main(csv, out="analysis/yule_growth_test"):
    os.makedirs(out, exist_ok=True)
    pair, d = build(csv)
    last = int(pair.year.max()) + 1
    by_year = pd.DataFrame([dict(pair=f"{t}→{t + 1}", year=t, **fit_pair(g)) for t, g in d.groupby("year")])
    by_year.to_csv(f"{out}/by_year.csv", index=False)

    periods = {"2012→2019": (2012, 2018), "2019→2022": (2019, 2021), f"2022→{last}": (2022, last - 1)}
    pool = pd.DataFrame([dict(period=k, **pooled(d[d.year.between(a, b)])) for k, (a, b) in periods.items()])
    pool.to_csv(f"{out}/pooled.csv", index=False)

    # 성장률의 평균·흩어짐이 가격 수준에 따라 다른가 (Gibrat은 둘 다 무관해야 함). n≥2 두 해 모두, 잡음 분산 보정
    q = d[(d.n >= 2) & (d.n_next >= 2) & d.noise.notna() & d.noise_next.notna()].copy()
    q["dev_lag"] = q.w_lag + q.b_lag
    q["decile"] = q.groupby("year").dev_lag.transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False)) + 1
    q["g_dm"] = q.g - q.groupby("year").g.transform("mean")
    dec = q.groupby("decile").agg(n=("g", "size"), mean_g=("g_dm", "mean"), raw_sd=("g_dm", "std"),
                                  noise=("noise", "mean"), noise_next=("noise_next", "mean"))
    dec["true_sd"] = np.sqrt(np.maximum(dec.raw_sd ** 2 - dec.noise - dec.noise_next, 0))
    dec.to_csv(f"{out}/by_decile.csv")

    # 성장률 흩어짐 s² (연도별, 잡음 보정) → 다음 단계(σ² 분해)에서 사용
    s2 = q.groupby("year").apply(lambda t: pd.Series(dict(
        n=len(t), var_raw=t.g.var(), noise=(t.noise + t.noise_next).mean())))
    s2["s2"] = s2.var_raw - s2.noise
    s2.to_csv(f"{out}/growth_dispersion.csv")

    pd.set_option("display.width", 200)
    print(f"쌍(단위가 두 해 연속 관측) {len(pair):,}개, 그중 전년도까지 관측(IV 표본) {len(d):,}개. "
          f"{last}년은 1~11월만")
    print("\n== 연도별 (IV, 자치구 군집 SE) ==")
    print(by_year.drop(columns="year").round(4).to_string(index=False))
    print("\n== 기간 합산 (연도 고정효과 + IV) ==")
    print(pool.round(4).to_string(index=False))
    print("\n== 전년도 가격 위치 10분위별 성장률 (연도 평균 대비, n≥2, 잡음 보정 sd) ==")
    print(dec[["n", "mean_g", "raw_sd", "true_sd"]].round(4).to_string())
    print("\n== 연도별 성장률 흩어짐 s² (잡음 보정) ==")
    print(s2.round(5).to_string())
    plot(by_year, dec, out)


def plot(by_year, dec, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager, rc
    try:
        rc("font", family=font_manager.FontProperties(fname="c:/Windows/Fonts/malgun.ttf").get_name())
    except Exception:
        pass
    matplotlib.rcParams["axes.unicode_minus"] = False
    sys.path.insert(0, "src")
    try:
        from apt_pipeline import policies
    except Exception:
        policies = None

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    ax = axes[0]
    x = by_year.year + 0.5                                   # t→t+1 쌍을 두 해 사이에 찍음
    for col, se, c, lab in (("beta_w", "beta_w_se", "#2a78d6", "β_w: 같은 구 안 위치 → 성장률"),
                            ("beta_b", "beta_b_se", "#e34948", "β_b: 구의 서울 내 위치 → 성장률")):
        ax.errorbar(x, by_year[col], yerr=1.96 * by_year[se], fmt="o-", color=c, capsize=3, label=lab)
    ax.axhline(0, color="gray", lw=1)
    if policies:
        for p in policies.POLICIES:
            yy = int(p.ym[:4]) + (int(p.ym[5:]) - 1) / 12
            ax.axvline(yy, color="#8b3fd1" if p.kind == "대출" else "#1a9e5c", ls=":", lw=1)
    ax.set_title("연간 성장률을 전년 가격 위치에 회귀 (IV, 95% 구간)\n0 = 비례 성장, 음수 = 평균 쪽으로 수렴, 양수 = 발산")
    ax.set_xlabel("연도 (t→t+1)")
    ax.legend(fontsize=9)
    ax = axes[1]
    ax.bar(dec.index - 0.2, dec.mean_g, width=0.4, color="#2a78d6", label="평균 성장률 (연도 평균 대비)")
    ax2 = ax.twinx()
    ax2.plot(dec.index + 0.2, dec.true_sd, "o-", color="#eb6834", label="성장률 표준편차 (잡음 보정)")
    ax.axhline(0, color="gray", lw=1)
    ax.set_xlabel("전년도 가격 위치 10분위 (1 = 가장 쌈, 10 = 가장 비쌈)")
    ax.set_ylabel("평균 성장률")
    ax2.set_ylabel("표준편차")
    ax2.set_ylim(0, max(dec.true_sd) * 1.4)
    ax.set_title("가격대별 성장률 평균·흩어짐 (Gibrat이면 둘 다 평평)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(f"{out}/growth_vs_level.png", dpi=110)


if __name__ == "__main__":
    main(*sys.argv[1:])
