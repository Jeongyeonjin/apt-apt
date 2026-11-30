"""율 과정 가정 검정 2: 새 단지가 어떤 가격으로 들어오나 (진입 분포 g)와 진입률 r.

입력: 단지 × 평형 × 연도 패널 CSV (export_unit_year.py 결과)
실행: python analysis/yule_entry_test.py <csv> [출력 폴더]

- 신축 단지: 데이터에 처음 나타난 해가 2012년 이후이고, 그해 − 건축년도(build_year) ≤ 1 인 단지.
  2011년부터 데이터가 있으므로 '처음 보인 단지'만으로는 오래된 단지와 구분이 안 돼 건축년도로 거른다.
- 진입 가격: 처음 나타난 해의 단지 평균 log 평당가격 (평형별 평균을 거래 수로 가중)
- 기존 단지: 그해 거래된 단지 중 건축년도가 그해 − 2 이하인 단지
- 진입 위치 u = 기존 단지 분포에서 신축 단지 가격의 백분위 (서울 전체 기준, 같은 구 기준 둘 다)
    g = f (기존 분포와 같은 모양으로 진입) → u가 0~1에 고르게 (평균 0.5)  → log-normal 해
    g = δ (한 가격대로 진입)             → u가 한곳에 몰림                    → power-law 해
- 진입률 r = 그해 신축 단지 수 / 그해 거래된 기존 단지 수
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

CX = ["sgg_cd", "umd_nm", "apt_nm"]


def complexes(csv):
    p = pd.read_csv(csv, dtype={"sgg_cd": str})
    p = p[np.isfinite(p.mlog)]
    p["wl"] = p.mlog * p.n
    c = p.groupby(["year"] + CX).agg(wl=("wl", "sum"), n=("n", "sum"), build_year=("build_year", "max")).reset_index()
    c["l"] = c.wl / c.n
    first = c.groupby(CX).year.min().rename("first_year")
    c = c.join(first, on=CX)
    c["age"] = c.year - c.build_year
    return c


def pct_in(ref, v):
    """v가 ref 분포에서 몇 백분위인지 (0~1, 같은 값은 절반)."""
    ref = np.sort(ref)
    return (np.searchsorted(ref, v, "left") + np.searchsorted(ref, v, "right")) / 2 / len(ref)


def main(csv, out="analysis/yule_entry_test"):
    os.makedirs(out, exist_ok=True)
    c = complexes(csv)
    last = int(c.year.max())
    new = c[(c.year == c.first_year) & (c.year >= 2012) & (c.age.between(0, 1))].copy()
    old = c[c.age >= 2]

    rows, recs = [], []
    for t, nt in new.groupby("year"):
        ot = old[old.year == t]
        nt = nt.assign(u_seoul=pct_in(ot.l.to_numpy(), nt.l.to_numpy()))
        nt["u_gu"] = [pct_in(ot.loc[ot.sgg_cd == g, "l"].to_numpy(), v) if (ot.sgg_cd == g).sum() >= 20 else np.nan
                      for g, v in zip(nt.sgg_cd, nt.l)]
        recs.append(nt)
        rows.append(dict(year=t, n_new=len(nt), n_old=len(ot), r=len(nt) / len(ot),
                         mean_u_seoul=nt.u_seoul.mean(), mean_u_gu=nt.u_gu.mean(),
                         sd_new=nt.l.std(), sd_old=ot.l.std(),
                         new_in_top5=(nt.u_seoul >= .95).mean(), new_in_bottom50=(nt.u_seoul < .5).mean()))
    by_year = pd.DataFrame(rows).set_index("year")
    ent = pd.concat(recs)
    ent[CX + ["year", "build_year", "n", "l", "u_seoul", "u_gu"]].to_csv(f"{out}/entries.csv", index=False)
    by_year.to_csv(f"{out}/by_year.csv")

    u_s, u_g = ent.u_seoul.to_numpy(), ent.u_gu.dropna().to_numpy()
    ks_s, ks_g = stats.kstest(u_s, "uniform"), stats.kstest(u_g, "uniform")
    # 진입 분포가 기존 분포를 위로 평행이동한 것(g = f, 위치만 다름)인지: 같은 구 안 log 가격 차이
    ent["gap_gu"] = [l - old.loc[(old.year == t) & (old.sgg_cd == g), "l"].mean() for l, t, g in zip(ent.l, ent.year, ent.sgg_cd)]

    pd.set_option("display.width", 200)
    print(f"신축 단지 {len(ent):,}곳 (2012~{last}, {last}년은 1~11월)")
    print("\n== 연도별 ==")
    print(by_year.round(3).to_string())
    print("\n== 진입 위치 u (g = f면 평균 0.5, 0~1 고르게) ==")
    for name, u, ks in (("서울 전체 기준", u_s, ks_s), ("같은 구 기준", u_g, ks_g)):
        q = np.percentile(u, [10, 25, 50, 75, 90])
        print(f"{name}: n={len(u):,} 평균 {u.mean():.3f}, 분위(10/25/50/75/90%) {np.round(q, 3)}, "
              f"균등분포 KS D={ks.statistic:.3f} p={ks.pvalue:.2g}")
    print(f"\n같은 구 기존 단지 평균 대비 신축 log 가격 차이: 평균 {ent.gap_gu.mean():+.3f} "
          f"(약 {np.exp(ent.gap_gu.mean()):.2f}배), 중앙값 {ent.gap_gu.median():+.3f}")
    print(f"신축 단지 log 가격 표준편차 / 기존 단지 (연도별 평균): {(by_year.sd_new / by_year.sd_old).mean():.2f}")
    print(f"평균 진입률 r = {by_year.r.mean():.3f}/년 (신축 단지 / 그해 거래된 기존 단지)")

    plot(ent, by_year, old, out)


def plot(ent, by_year, old, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager, rc
    try:
        rc("font", family=font_manager.FontProperties(fname="c:/Windows/Fonts/malgun.ttf").get_name())
    except Exception:
        pass
    matplotlib.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    ax = axes[0]
    bins = np.linspace(0, 1, 21)
    ax.hist(ent.u_seoul, bins=bins, density=True, alpha=.5, color="#2a78d6", label="서울 전체 기준")
    ax.hist(ent.u_gu.dropna(), bins=bins, density=True, histtype="step", lw=2, color="#e34948", label="같은 구 기준")
    ax.axhline(1, color="gray", ls="--", lw=1, label="g = f (고르게)")
    ax.set_xlabel("신축 단지 진입 가격의 기존 분포 내 백분위")
    ax.set_ylabel("밀도")
    ax.set_title("신축 단지는 기존 분포의 어디로 들어오나")
    ax.legend(fontsize=9, loc="upper left")

    ax = axes[1]
    ax.plot(by_year.index, by_year.mean_u_seoul, "o-", color="#2a78d6", label="평균 백분위 (서울 기준)")
    ax.plot(by_year.index, by_year.mean_u_gu, "o-", color="#e34948", label="평균 백분위 (같은 구 기준)")
    ax.axhline(.5, color="gray", ls="--", lw=1)
    ax.set_ylim(0, 1)
    ax2 = ax.twinx()
    ax2.bar(by_year.index, by_year.n_new, alpha=.25, color="#8a8984", label="신축 단지 수")
    ax2.set_ylabel("신축 단지 수")
    ax.set_title("연도별 진입 위치와 신축 단지 수")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=9, loc="lower left")

    ax = axes[2]
    for t, c in ((2016, "#2a78d6"), (2025, "#e34948")):
        if t not in by_year.index:
            continue
        o = old.loc[old.year == t, "l"]
        e = ent.loc[ent.year == t, "l"]
        b = np.linspace(min(o.min(), e.min()), max(o.max(), e.max()), 40)
        ax.hist(o, bins=b, density=True, histtype="step", lw=1.5, color=c, label=f"{t} 기존 단지")
        ax.hist(e, bins=b, density=True, alpha=.35, color=c, label=f"{t} 신축 단지 ({len(e)}곳)")
    ax.set_xlabel("log 평당가격")
    ax.set_title("기존 단지(선) vs 신축 단지(채움)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{out}/entry.png", dpi=110)


if __name__ == "__main__":
    main(*sys.argv[1:])
