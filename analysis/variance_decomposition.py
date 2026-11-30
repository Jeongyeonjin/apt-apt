"""서울 전체 log 평당가격 분산을 지역 간 / 지역 안으로 나눈다 (σ² = 구 간 + 구 안 동 간 + 동 안 단지 간).

입력: 단지-월 평균 평당가격 CSV (ym, sgg_cd, umd_nm, apt_nm, ppp, n)
실행: python analysis/variance_decomposition.py <csv> [출력 폴더]

- 단위: 단지 (연 단위 = 그해 거래 수 가중 단지 평균, 월 단위 = 단지 월평균). 단지마다 가중치 1
- 분산은 모분산(ddof=0)이라 세 부분의 합이 전체 분산과 정확히 같다
  전체   = mean((l - l̄)²)
  구 간  = mean((l̄_구 - l̄)²)                 각 단지에 자기 구 평균을 넣은 값의 분산
  동 간  = mean((l̄_동 - l̄_구)²)              같은 구 안에서 동 평균끼리의 차이
  단지 간 = mean((l - l̄_동)²)                 같은 동 안의 단지끼리의 차이
"""
import os
import sys

import numpy as np
import pandas as pd


def decompose(d):
    l = np.log(d["ppp"].to_numpy())
    gu_mean = d.assign(l=l).groupby("sgg_cd")["l"].transform("mean").to_numpy()
    dong_mean = d.assign(l=l).groupby(["sgg_cd", "umd_nm"])["l"].transform("mean").to_numpy()
    total = np.mean((l - l.mean()) ** 2)
    between_gu = np.mean((gu_mean - l.mean()) ** 2)
    between_dong = np.mean((dong_mean - gu_mean) ** 2)
    within_dong = np.mean((l - dong_mean) ** 2)
    assert abs(total - (between_gu + between_dong + within_dong)) < 1e-9
    return dict(n=len(l), sigma=np.sqrt(total), total=total, between_gu=between_gu,
                between_dong=between_dong, within_dong=within_dong,
                share_gu=between_gu / total, share_dong=between_dong / total, share_complex=within_dong / total)


def main(csv, out="analysis/variance_decomposition"):
    os.makedirs(out, exist_ok=True)
    df = pd.read_csv(csv, dtype={"sgg_cd": str})
    df["year"] = df["ym"].str[:4].astype(int)
    full = df.groupby("year")["ym"].nunique()
    key = ["sgg_cd", "umd_nm", "apt_nm"]

    dy = df[df.year.isin(full[full == 12].index)].copy()
    dy["w"] = dy["ppp"] * dy["n"]
    y = dy.groupby(["year"] + key).agg(w=("w", "sum"), n=("n", "sum")).reset_index()
    y["ppp"] = y["w"] / y["n"]
    yr = pd.DataFrame([dict(year=k, **decompose(g)) for k, g in y.groupby("year")]).set_index("year")
    mo = pd.DataFrame([dict(ym=k, **decompose(g)) for k, g in df.groupby("ym") if len(g) >= 30]).set_index("ym")
    yr.to_csv(f"{out}/yearly.csv")
    mo.to_csv(f"{out}/monthly.csv")

    pd.set_option("display.width", 200)
    t = yr[["n", "sigma", "total", "between_gu", "between_dong", "within_dong"]].copy()
    t["σ_구간"] = np.sqrt(yr.between_gu)
    t["σ_구안"] = np.sqrt(yr.between_dong + yr.within_dong)
    t["구 간 %"] = yr.share_gu * 100
    t["동 간 %"] = yr.share_dong * 100
    t["단지 간 %"] = yr.share_complex * 100
    print(t.round(4).to_string())
    a, b = yr.index.min(), yr.index.max()
    print(f"\n{a} → {b} 분산 증가 {yr.total[b] - yr.total[a]:+.4f} 중 "
          f"구 간 {yr.between_gu[b] - yr.between_gu[a]:+.4f}, 동 간 {yr.between_dong[b] - yr.between_dong[a]:+.4f}, "
          f"단지 간 {yr.within_dong[b] - yr.within_dong[a]:+.4f}")

    # 자치구 평균 log 가격 순위 (구 간 격차가 누구 때문인지)
    gm = y.assign(l=np.log(y.ppp)).groupby(["year", "sgg_cd"])["l"].mean().unstack()
    gm.to_csv(f"{out}/gu_mean_log.csv")
    plot(yr, mo, gm, out)


def plot(yr, mo, gm, out):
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
        from apt_pipeline import config, policies
    except Exception:
        policies = None

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    cols = ["#1a3f8a", "#2a78d6", "#9cc3ef"]
    labels = ["구 간", "구 안 동 간", "동 안 단지 간"]
    ax = axes[0]
    ax.stackplot(yr.index, yr.between_gu, yr.between_dong, yr.within_dong, colors=cols, labels=labels)
    ax.set_title("log 평당가격 분산 분해 (연, 단지 단위)")
    ax.set_ylabel("분산 (σ²)")
    ax.legend(loc="upper left")
    ax = axes[1]
    ax.stackplot(yr.index, yr.share_gu * 100, yr.share_dong * 100, yr.share_complex * 100, colors=cols, labels=labels)
    ax.set_ylim(0, 100)
    ax.set_title("비중 (%)")
    ax = axes[2]
    t = pd.to_datetime(mo.index)
    ax.plot(t, mo.between_gu, color=cols[0], label="구 간")
    ax.plot(t, mo.between_dong, color=cols[1], label="구 안 동 간")
    ax.plot(t, mo.within_dong, color=cols[2], label="동 안 단지 간")
    if policies:
        for p in policies.POLICIES:
            ax.axvline(pd.Timestamp(p.ym), color="#8b3fd1" if p.kind == "대출" else "#1a9e5c", ls=":", lw=1)
    ax.set_title("월별 (보라 점선 = 대출규제, 초록 = 토허제)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(f"{out}/variance_decomposition.png", dpi=110)

    if policies:
        names = {**config.SEOUL_GU}
        top = gm.iloc[-1].sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(12, 5))
        center = gm.mean(axis=1)
        strong = list(top.index[:4]) + list(top.index[-3:])
        palette = dict(zip(strong, ["#c0392b", "#eb6834", "#8b3fd1", "#d4a017", "#1a9e5c", "#17becf", "#2a78d6"]))
        for gu in gm.columns:
            dev = gm[gu] - center
            if gu in palette:
                ax.plot(gm.index, dev, lw=2.2, color=palette[gu], label=names.get(gu, gu))
            else:
                ax.plot(gm.index, dev, lw=.8, color="#8a8984", alpha=.4)
        ax.axhline(0, color="gray", lw=1)
        ax.set_title("자치구 평균 log 평당가격 - 서울 구 평균 (굵은 선 = 최근 상위 4개·하위 3개 구)")
        ax.legend(ncol=4, fontsize=9)
        fig.tight_layout()
        fig.savefig(f"{out}/gu_gap.png", dpi=110)


if __name__ == "__main__":
    main(*sys.argv[1:])
