"""세 가지 시장(일반 · 고가 · 초고가)을 데이터로 나누기: Clauset 방법으로 power-law 구간을 찾고, 그것을 꺾는 최상위 동을 확인.

입력: 단지-월 평균 평당가격 CSV (export_complex_month.py 결과)
실행: python analysis/three_markets.py <csv> [출력 폴더]

1. 연도별(단지 연평균) Clauset·Shalizi·Newman(2009):
   상위 50%~1.5% 사이 경계 후보 중 KS 거리가 가장 작은 xmin을 고르고(꼬리는 MLE α),
   반모수 부트스트랩으로 적합도 p (p ≥ 0.1이면 power-law 가능), 꼬리에서 power-law vs log-normal 우도비(Vuong)
2. 동별 단지 평당가격 중위값이 높은 동(단지 5곳 이상)부터 하나씩 빼며 1을 반복 → 몇 개를 빼야 power-law로 돌아오나
3. 그 동들(초고가)이 나머지 서울의 power-law 구간(고가) 안 어디에 있는지

부트스트랩은 시드 고정(numpy default_rng(0)). 경계(p = 0.1) 근처 값은 반복 횟수에 따라 조금 흔들린다.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from apt_pipeline import config  # noqa: E402
from apt_pipeline.fitting import compare_tail  # noqa: E402

rng = np.random.default_rng(0)
MIN_TAIL = 30
GRID = np.linspace(0.50, 0.985, 98)
KS = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15]
DROP_YEARS = (2011, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025)   # 서울 전체로 기각된 해 + 비교용 2016
LINE_YEARS = (2016, 2019, 2021, 2025)
CX =["sgg_cd", "umd_nm", "apt_nm"]


def fit_at(t, xmin):
    a = 1 + len(t) / np.log(t / xmin).sum()
    s = np.sort(t)
    emp = np.arange(1, len(s) + 1) / len(s)
    return a, np.max(np.abs(emp - (1 - (s / xmin) ** (1 - a))))


def scan(x, grid):
    best = (np.inf, None, None)
    for xm in grid:
        t = x[x >= xm]
        if len(t) < MIN_TAIL:
            break
        a, d = fit_at(t, xm)
        if d < best[0]:
            best = (d, xm, a)
    return best


def clauset(x, reps=200):
    x = np.sort(np.asarray(x, float))
    d, xmin, a = scan(x, np.quantile(x, GRID))
    n, body = len(x), x[x < xmin]
    n_tail = int((x >= xmin).sum())
    ge = 0
    for _ in range(reps):
        k = rng.binomial(n, n_tail / n)
        y = np.sort(np.r_[rng.choice(body, n - k, replace=True), xmin * (1 - rng.random(k)) ** (-1 / (a - 1))])
        ge += scan(y, np.quantile(y, GRID))[0] >= d
    r, p_lr = compare_tail(x[x >= xmin], xmin, a)
    return dict(n=n, xmin=xmin, top_pct=100 * n_tail / n, n_tail=n_tail, alpha=a, ks=d,
                p_gof=ge / reps if reps else np.nan, vuong_R=r, vuong_p=p_lr)


def yearly_complexes(csv):
    df = pd.read_csv(csv, dtype={"sgg_cd": str})
    df["year"] = df.ym.str[:4].astype(int)
    full = df.groupby("year").ym.nunique()
    df = df[df.year.isin(full[full == 12].index)]
    df["w"] = df.ppp * df.n
    y = df.groupby(["year"] + CX).agg(w=("w", "sum"), n=("n", "sum")).reset_index()
    y["ppp"] = y.w / y.n
    return y


def ranked_dongs(d):
    med = d.groupby(["sgg_cd", "umd_nm"]).ppp.agg(["median", "size"])
    return med[med["size"] >= 5].sort_values("median", ascending=False).index.tolist()


def without(d, drop):
    return d[~d.set_index(["sgg_cd", "umd_nm"]).index.isin(set(drop))]


def needed_dongs(dd):
    """처음으로 p ≥ 0.1이 되는 최소 제외 개수 (처음부터 가능하면 0, 끝까지 안 되면 None).

    '그 뒤로 계속 p ≥ 0.1'을 요구하면 부트스트랩 p가 경계 근처에서 흔들리는 탓에 개수가 크게 부풀려져서
    (예: 2017년 1개에서 p 0.77인데 3·5개에서 0.08·0.07) 처음 넘는 지점을 쓴다. 이 값은 ±1~2개 흔들릴 수 있다.
    """
    need = {}
    for year, s in dd.groupby("year"):
        s = s.set_index("k").p
        need[year] = next((k for k in KS if s.loc[k] >= 0.1), None)
    return need


def main(csv, out="analysis/three_markets", reuse=""):
    """reuse='reuse'면 저장된 clauset_yearly.csv · dong_drop.csv를 다시 쓰고 표·그림만 새로 만든다."""
    os.makedirs(out, exist_ok=True)
    y = yearly_complexes(csv)
    dongs = {year: ranked_dongs(y[y.year == year])[:15] for year in DROP_YEARS}

    reusing = reuse == "reuse" and os.path.exists(f"{out}/clauset_yearly.csv")
    if reusing:
        yr = pd.read_csv(f"{out}/clauset_yearly.csv")
    else:
        yr = pd.DataFrame([dict(year=k, **clauset(g.ppp)) for k, g in y.groupby("year")])
        yr.to_csv(f"{out}/clauset_yearly.csv", index=False)
    dd = pd.read_csv(f"{out}/dong_drop.csv") if reusing and os.path.exists(f"{out}/dong_drop.csv") else pd.DataFrame()
    rows = []
    for year in DROP_YEARS:                                   # 저장된 결과에 없는 해만 새로 계산
        if len(dd) and year in set(dd.year):
            continue
        d = y[y.year == year]
        for k in KS:
            r = clauset(without(d, dongs[year][:k]).ppp, reps=100)
            rows.append(dict(year=year, k=k, p=r["p_gof"], alpha=r["alpha"], top_pct=r["top_pct"], xmin=r["xmin"]))
    if rows:
        dd = pd.concat([dd, pd.DataFrame(rows)], ignore_index=True).sort_values(["year", "k"])
        dd.to_csv(f"{out}/dong_drop.csv", index=False)
    need = needed_dongs(dd)
    # 동을 빼지 않아도 power-law가 가능한 해(2012~2016 등)는 초고가 동 0개
    n_top = {int(r.year): (0 if r.p_gof >= 0.1 else need.get(int(r.year), "미검정")) for r in yr.itertuples()}
    pd.Series(n_top, name="n_top_dongs").rename_axis("year").to_csv(f"{out}/top_dong_count.csv")

    where = []
    for year, k in need.items():
        if not k:
            continue
        d = y[y.year == year].copy()
        drop = set(dongs[year][:k])
        d["top"] = d.set_index(["sgg_cd", "umd_nm"]).index.isin(drop)
        rest = d[~d.top]
        r = clauset(rest.ppp, reps=0)
        td = d[d.top]
        p99 = d.ppp.quantile(.99)
        where.append(dict(year=year, n_dongs=k, dongs=", ".join(f"{config.SEOUL_GU[g][:2]} {u}" for g, u in dongs[year][:k]),
                          n_complex=len(td), share=len(td) / len(d), rest_xmin=r["xmin"], rest_top_pct=r["top_pct"],
                          in_high=(td.ppp >= r["xmin"]).mean(), above_rest_max=(td.ppp > rest.ppp.max()).mean(),
                          share_of_top1=d[d.ppp >= p99].top.mean(), median=td.ppp.median()))
    wh = pd.DataFrame(where)
    wh.to_csv(f"{out}/top_dongs.csv", index=False)

    pd.set_option("display.width", 220)
    print("== 연도별 Clauset ==")
    print(yr[["year", "n", "xmin", "top_pct", "n_tail", "alpha", "p_gof", "vuong_p"]].round(3).to_string(index=False))
    print("\n== 비싼 동을 k개 뺐을 때 적합도 p ==")
    print(dd.pivot(index="k", columns="year", values="p").round(2).to_string())
    print("\n처음으로 p ≥ 0.1이 되는 제외 개수:", need)
    print("\n== 초고가 동의 위치 ==")
    print(wh.round(3).to_string(index=False))
    print("\n연도별 초고가 동 수:", n_top)
    plot(y, yr, dd, dongs, need, n_top, out)


def plot(y, yr, dd, dongs, need, n_top, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager, rc
    from matplotlib.ticker import FuncFormatter, NullFormatter
    try:
        rc("font", family=font_manager.FontProperties(fname="c:/Windows/Fonts/malgun.ttf").get_name())
    except Exception:
        pass
    matplotlib.rcParams["axes.unicode_minus"] = False
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    comma = FuncFormatter(lambda v, _: f"{v:,.0f}")
    ok = yr.p_gof >= 0.1

    from matplotlib.patches import Patch
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))
    ax = axes[0]
    ax.bar(yr.year, yr.top_pct, color=np.where(ok, "#1a9e5c", "#c3c2b7"))
    for k, p, t in zip(yr.year, yr.p_gof, yr.top_pct):
        ax.text(k, t + 0.6, f"{p:.2f}", ha="center", fontsize=8, color="#334155")
    ax.set_title("power-law 구간")
    ax.set_ylabel("상위 % (KS 최소 경계)")
    ax.set_xticks(yr.year)
    ax.tick_params(axis="x", labelsize=8)
    ax.legend(handles=[Patch(color="#1a9e5c", label="power-law 가능 (p ≥ 0.1)"), Patch(color="#c3c2b7", label="기각")],
              fontsize=9, title="막대 위 숫자 = 적합도 p", title_fontsize=8.5, loc="upper left")
    ax = axes[1]
    ax.plot(yr.year, yr.alpha, "o-", color="#0f172a", label="α (MLE)")
    ax.scatter(yr.year[ok], yr.alpha[ok], s=80, color="#1a9e5c", zorder=3, label="power-law 가능한 해")
    ax.set_title("꼬리 지수 α")
    ax.set_ylabel("α (밀도 지수)")
    ax.set_xticks(yr.year)
    ax.tick_params(axis="x", labelsize=8)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{out}/clauset_yearly.png", dpi=110)

    col = {2016: "#8a8984", 2019: "#eb6834", 2021: "#2a78d6", 2025: "#e34948"}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw=dict(width_ratios=[1.15, 1.25, 1]))
    ax = axes[0]
    yrs = sorted(n_top)
    vals = [n_top[k] if isinstance(n_top[k], (int, np.integer)) else (16 if n_top[k] is None else 0) for k in yrs]
    ax.bar(yrs, vals, color=["#c3c2b7" if v == 0 else "#dc2626" for v in vals])
    for k, v in zip(yrs, vals):
        lab = ">15" if n_top[k] is None else ("-" if n_top[k] == "미검정" else str(v))
        ax.text(k, v + 0.3, lab, ha="center", fontsize=9)
    ax.set_title("초고가 동 수")
    ax.set_ylabel("power-law를 꺾는 최상위 동 (개)")
    ax.set_xticks(yrs)
    ax.tick_params(axis="x", labelsize=8)
    ax.set_ylim(0, max(vals) + 2)
    ax = axes[1]
    ax.axhspan(0.1, 1.0, color="#dcfce7", alpha=.6, lw=0)
    for k in LINE_YEARS:
        s = dd[dd.year == k]
        ax.plot(s.k, s.p, "o-", color=col[k], lw=2, label=str(k))
    ax.axhline(0.1, color="#15803d", ls="--", lw=1)
    ax.set_xticks(KS)
    ax.set_ylim(-0.03, 1.0)
    ax.set_xlabel("뺀 최상위 동 개수 (동별 중위 평당가격 순)")
    ax.set_ylabel("적합도 p (초록 = power-law 가능)")
    ax.set_title("최상위 동 제외 후 적합도")
    ax.legend(fontsize=9, loc="center right")
    ax = axes[2]
    k = 2025
    d = y[y.year == k]
    n = need[k] or 15
    for label, sub, c in (("서울 전체", d, "#0f172a"), (f"초고가 동 {n}개 제외", without(d, dongs[k][:n]), col[k])):
        x = np.sort(sub.ppp.to_numpy(float))
        r = clauset(x, reps=0)
        t = x[x >= r["xmin"]]
        ax.loglog(t, 1 - np.arange(len(t)) / len(t), ".", ms=3, color=c, label=label)
        g = np.geomspace(r["xmin"], t.max() * 1.1, 100)
        ax.loglog(g, (g / r["xmin"]) ** (1 - r["alpha"]), "--", color=c, lw=1.3)
    ax.set_title("2025 꼬리")
    ax.set_xlabel("평당가격 (만원/평)")
    ax.set_ylabel("P(X ≥ x | 꼬리), 점선 = power-law")
    ax.yaxis.set_major_formatter(plain)
    ax.xaxis.set_major_formatter(comma)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.legend(fontsize=9, loc="lower left")
    ax.grid(True, which="major", alpha=.2)
    fig.tight_layout()
    fig.savefig(f"{out}/dong_drop.png", dpi=110)


if __name__ == "__main__":
    main(*sys.argv[1:])
