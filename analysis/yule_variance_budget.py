"""율 과정 검정 3: 서울 전체 격차(σ²)가 해마다 커진 양을 구성 요소로 나눠 맞춰 보기.

입력: 단지 × 평형 × 연도 패널 CSV (export_unit_year.py 결과)
실행: python analysis/yule_variance_budget.py <csv> [출력 폴더]

단위: 단지 (그해 평형별 평균을 거래 수로 가중한 log 평당가격 l). 분산은 모두 단지마다 가중치 1, 측정 잡음 보정.
t년에 거래된 단지 집합 S_t, t+1년 S_{t+1}. 둘 다에 있는 단지 = C(계속), t+1년 신축 = E.

    Δσ² = σ²(S_{t+1}) − σ²(S_t)
        = [σ²_C(t+1) − σ²_C(t)]                 계속 거래된 단지 안에서의 변화
            = 발산/수렴 항  2Cov(l_t, g) + β²σ²_C(t)   (β = Cov/σ², 비싼 단지가 더 오르면 +)
            + 무작위 성장 항 s² = Var(g) − β²σ²_C(t)   (같은 가격대 안에서도 성장률이 제각각인 정도)
        + 신축 진입 효과  σ²(S_{t+1}) − σ²(S_{t+1} \\ E)
        + 거래 구성 효과  [σ²(S_{t+1} \\ E) − σ²_C(t+1)] − [σ²(S_t) − σ²_C(t)]   (그해 어떤 단지가 거래됐나)
네 항의 합은 Δσ²와 정확히 같다 (회계 항등식). 비교용 단순 율 과정(모든 단지 같은 b) 예측은 λ·ln²(1+b) ≈ 0.0002/년
(RE_Summary 2016년 평균 b = 0.0066, λ = 0.42, 월 단위).

발산/수렴과 무작위 성장의 나눔: 단지 평균은 그해 어떤 평형이 거래됐는지에 따라 흔들리고 다음 해 되돌아가는데
(일시적 잡음), 이 잡음은 위 잡음 보정으로 다 잡히지 않아 β를 음수로, s²를 양수로 같은 양만큼 치우치게 한다.
그래서 β는 전년도 위치를 도구변수로 쓴 β_IV = Cov(g, d_{t−1}) / Cov(d_t, d_{t−1})로 구하고
(d = 그해 서울 평균 대비 l, t−1·t·t+1 세 해 모두 거래된 단지),
발산/수렴 = (2β_IV + β_IV²)·σ²_C(t), 무작위 성장 = 계속 단지 변화 − 발산/수렴 으로 나눈다. 합계(항등식)는 그대로다.

측정 잡음: 단지 평균 l의 잡음 분산 e = Σ n_u·v_u / N² (v_u = 평형별 log 가격 분산, 1건뿐이면 그해 중앙값으로 대체).
    참 분산 = 관측 분산 − 평균(e),  Cov(l_t, g) 참값 = 관측 + 평균(e_t),  Var(g) 참값 = 관측 − 평균(e_t) − 평균(e_{t+1})
"""
import os
import sys

import numpy as np
import pandas as pd

CX = ["sgg_cd", "umd_nm", "apt_nm"]
YULE_CONST_B = 12 * 0.420345 * np.log1p(0.006647) ** 2      # 연간, 비교용


def complex_panel(csv):
    p = pd.read_csv(csv, dtype={"sgg_cd": str})
    p = p[np.isfinite(p.mlog)]
    med = p.groupby("year").vlog.transform("median")
    p["v"] = p.vlog.fillna(med)
    p["wl"], p["nv"] = p.mlog * p.n, p.n * p.v
    c = p.groupby(["year"] + CX).agg(wl=("wl", "sum"), n=("n", "sum"), nv=("nv", "sum"),
                                      build_year=("build_year", "max")).reset_index()
    c["l"], c["e"] = c.wl / c.n, c.nv / c.n ** 2
    c["first_year"] = c.groupby(CX).year.transform("min")
    c["is_new"] = (c.year == c.first_year) & (c.year >= 2012) & (c.year - c.build_year).between(0, 1)
    return c


def tvar(d):
    """잡음 보정 분산 (모분산)."""
    return d.l.var(ddof=0) - d.e.mean()


def budget(c, t):
    a, b = c[c.year == t].set_index(CX), c[c.year == t + 1].set_index(CX)
    z = c[c.year == t - 1].set_index(CX)
    cont = a.index.intersection(b.index)
    ca, cb = a.loc[cont], b.loc[cont]
    g = cb.l - ca.l
    cov = np.cov(ca.l, g, ddof=0)[0, 1] + ca.e.mean()
    var_g = g.var(ddof=0) - ca.e.mean() - cb.e.mean()
    s2c = tvar(ca)
    beta_naive = cov / s2c
    d_cont = (2 * cov + var_g)                                    # = σ²_C(t+1) − σ²_C(t), 잡음 보정
    lag = cont.intersection(z.index)
    if len(lag) >= 200:
        dt = a.l - a.l.mean()
        dz = z.l - z.l.mean()
        gl, dtl, dzl = g.loc[lag], dt.loc[lag], dz.loc[lag]
        beta = np.cov(gl, dzl, ddof=0)[0, 1] / np.cov(dtl, dzl, ddof=0)[0, 1]
    else:                                                          # 첫 해는 전년도가 없음
        beta = np.nan
    div = (2 * beta + beta ** 2) * s2c
    b_noentry = b[~b.is_new]
    row = dict(year=t, pair=f"{t}→{t + 1}", n_t=len(a), n_t1=len(b), n_cont=len(cont), n_new=int(b.is_new.sum()),
               sigma2_t=tvar(a), sigma2_t1=tvar(b), beta=beta, beta_naive=beta_naive,
               divergence=div, random_growth=d_cont - div,
               entry=tvar(b) - tvar(b_noentry),
               composition=(tvar(b_noentry) - tvar(cb)) - (tvar(a) - s2c))
    row["delta"] = row["sigma2_t1"] - row["sigma2_t"]
    row["check"] = row["delta"] - (row["divergence"] + row["random_growth"] + row["entry"] + row["composition"])
    return row


def main(csv, out="analysis/yule_variance_budget"):
    os.makedirs(out, exist_ok=True)
    c = complex_panel(csv)
    last = int(c.year.max())
    r = pd.DataFrame([budget(c, t) for t in range(int(c.year.min()) + 1, last)]).set_index("year")
    assert r.check.abs().max() < 1e-10, "항등식이 맞지 않음"
    r.to_csv(f"{out}/by_year.csv")

    comp = ["divergence", "random_growth", "entry", "composition"]
    full = r.loc[:last - 2]                                      # 마지막 쌍(부분 연도) 제외
    tot = full[comp + ["delta"]].sum()
    pd.set_option("display.width", 220)
    print(f"{last}년은 1~11월만 (마지막 쌍은 합계에서 제외)\n")
    print("== 연도별 σ² 변화 분해 (잡음 보정) ==")
    print(r[["pair", "n_cont", "n_new", "sigma2_t", "sigma2_t1", "delta", "beta_naive", "beta"] + comp].round(4).to_string(index=False))
    print(f"\n== {full.index.min()}→{full.index.max() + 1} 누적 ==")
    print(f"σ² 변화 합계 {tot.delta:+.4f} (연평균 {tot.delta / len(full):+.4f})")
    for k, name in zip(comp, ["발산/수렴 (가격 수준에 따른 성장 차이)", "무작위 성장 (같은 가격대 안 성장률 흩어짐)",
                              "신축 진입", "거래 구성 (그해 어떤 단지가 거래됐나)"]):
        print(f"  {name:32s} {tot[k]:+.4f}  ({tot[k] / tot.delta:6.1%})")
    print(f"\n비교: 단순 율 과정(모든 단지 같은 b) 예측 연 {YULE_CONST_B:.5f} → {len(full)}년 {YULE_CONST_B * len(full):.4f}")
    print(f"무작위 성장 항 연평균 {full.random_growth.mean():.4f} = 단순 율 과정 예측의 {full.random_growth.mean() / YULE_CONST_B:.0f}배")

    plot(r, comp, out)


def plot(r, comp, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager, rc
    try:
        rc("font", family=font_manager.FontProperties(fname="c:/Windows/Fonts/malgun.ttf").get_name())
    except Exception:
        pass
    matplotlib.rcParams["axes.unicode_minus"] = False
    colors = dict(divergence="#e34948", random_growth="#2a78d6", entry="#1a9e5c", composition="#c3c2b7")
    labels = dict(divergence="발산/수렴 (β)", random_growth="무작위 성장 (s²)", entry="신축 진입", composition="거래 구성")

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    ax = axes[0]
    x = r.index + 0.5
    pos, neg = np.zeros(len(r)), np.zeros(len(r))
    for k in comp:
        v = r[k].to_numpy()
        base = np.where(v >= 0, pos, neg)
        ax.bar(x, v, bottom=base, width=.7, color=colors[k], label=labels[k])
        pos, neg = pos + np.maximum(v, 0), neg + np.minimum(v, 0)
    ax.plot(x, r.delta, "ko-", label="실제 σ² 변화 (합계)")
    ax.axhline(0, color="gray", lw=1)
    ax.axhline(YULE_CONST_B, color="#8b3fd1", ls="--", lw=1, label="단순 율 과정 예측")
    ax.set_title("해마다 σ²가 변한 양의 분해 (t→t+1, 잡음 보정)")
    ax.set_xlabel("연도")
    ax.legend(fontsize=8, ncol=2)

    ax = axes[1]
    full = r.iloc[:-1]
    cum = full[comp].cumsum()
    xs = full.index + 1
    ax.plot(xs, full.sigma2_t.iloc[0] + full.delta.cumsum(), "ko-", label="실제 σ²")
    ax.plot(xs, full.sigma2_t.iloc[0] + cum.sum(axis=1) - cum.composition, "s--", color="#8a8984",
            label="거래 구성 효과를 뺀 σ²")
    ax.plot(xs, full.sigma2_t.iloc[0] + cum.random_growth + cum.entry, "^--", color="#2a78d6",
            label="발산/수렴 없이 (무작위 성장 + 신축만)")
    ax.plot(xs, full.sigma2_t.iloc[0] + YULE_CONST_B * np.arange(1, len(full) + 1), ":", color="#8b3fd1", lw=2,
            label="단순 율 과정 예측")
    ax.set_title("누적: 각 요인만으로 σ²가 어디까지 가나")
    ax.set_xlabel("연도")
    ax.set_ylabel("σ² (잡음 보정)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{out}/variance_budget.png", dpi=110)


if __name__ == "__main__":
    main(*sys.argv[1:])
