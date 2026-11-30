"""부동산 대책 직후 2개월 단기 반응: 가격 변화율(하위 95% / 상위 5%)과 거래 비율, 가짜 시점(placebo)과 비교.

입력: 단지 × 평형 × 월 패널 CSV (export_unit_month.py 결과)
실행: python analysis/policy_short_term.py <csv> [출력 폴더]

월 t의 지표 (t−1월 → t월):
- 가격 변화율: t−1월과 t월에 모두 거래된 같은 단지·같은 평형의 평당가격 변화율 exp(Δlog) − 1의 평균 (±50%로 자름).
  t−1월 가격이 그달 거래된 단지·평형 중 상위 5% 이상이면 '상위 5%', 아니면 '하위 95%'
- 거래 비율: t−1월에 거래된 단지 중 t월에도 거래된 단지 비율
대책 전후: 시행 월은 빼고, 직전 2개월(P−2, P−1) 평균 vs 직후 2개월(P+1, P+2) 평균.
가짜 시점: 대책 ±3개월 밖의 모든 달을 '대책'으로 놓고 같은 차이를 계산한 분포 → 5~95% 범위 밖이면 이례적 변화.
"""
import os
import sys

import numpy as np
import pandas as pd

UNIT = ["sgg_cd", "umd_nm", "apt_nm", "ptype"]
CX = ["sgg_cd", "umd_nm", "apt_nm"]
# (시행 월, 이름). 같은 달 대책은 하나로 묶는다 (2025-10: 10·15 대책 + 10·20 토허제 서울 전역)
POLICIES = [
    ("2016-11", "11·3 대책"), ("2017-08", "8·2 대책"), ("2018-09", "9·13 대책"),
    ("2019-12", "12·16 대책 (15억 초과 주담대 금지)"), ("2020-06", "토허제 잠실·삼성·청담·대치"),
    ("2020-07", "7·10 대책"), ("2021-04", "토허제 압구정·여의도·목동·성수"),
    ("2025-03", "토허제 강남·서초·송파·용산"), ("2025-06", "6·27 대책 (주담대 6억 한도)"),
    ("2025-10", "10·15 대책 + 토허제 서울 전역"),
]
METRICS = [("b_rest", "가격 변화율 (하위 95%)"), ("lam", "거래 비율"), ("b_top", "가격 변화율 (상위 5%)")]


def month_add(ym, k):
    y, m = map(int, ym.split("-"))
    t = y * 12 + (m - 1) + k
    return f"{t // 12:04d}-{t % 12 + 1:02d}"


def monthly(csv):
    p = pd.read_csv(csv, dtype={"sgg_cd": str})
    p = p[np.isfinite(p.mlog)]
    months = sorted(p.ym.unique())
    by = {m: g for m, g in p.groupby("ym")}
    rows = []
    for prev, cur in zip(months[:-1], months[1:]):
        if month_add(prev, 1) != cur:
            continue
        a, b = by[prev], by[cur]
        ca, cb = set(map(tuple, a[CX].values)), set(map(tuple, b[CX].values))
        lam = len(ca & cb) / len(ca)
        thr = a.mlog.quantile(0.95)
        u = a[UNIT + ["mlog"]].merge(b[UNIT + ["mlog"]], on=UNIT, suffixes=("_0", "_1"))
        r = np.clip(np.exp(u.mlog_1 - u.mlog_0) - 1, -0.5, 0.5)
        top = u.mlog_0 >= thr
        rows.append(dict(ym=cur, lam=lam, b_rest=r[~top].mean(), b_top=r[top].mean(),
                         n_rest=int((~top).sum()), n_top=int(top.sum())))
    return pd.DataFrame(rows).set_index("ym")


def window_change(s, center):
    before = [month_add(center, -2), month_add(center, -1)]
    after = [month_add(center, 1), month_add(center, 2)]
    if not all(m in s.index for m in before + after):
        return None
    return s.loc[before].mean(), s.loc[after].mean()


def main(csv, out="analysis/policy_short_term"):
    os.makedirs(out, exist_ok=True)
    s = monthly(csv)
    s.to_csv(f"{out}/monthly.csv")

    near = {month_add(p, k) for p, _ in POLICIES for k in range(-3, 4)}
    placebo = {k: [] for k, _ in METRICS}
    for m in s.index:
        if m in near:
            continue
        for k, _ in METRICS:
            w = window_change(s[k], m)
            if w:
                placebo[k].append(w[1] - w[0])
    band = {k: np.percentile(v, [5, 95]) for k, v in placebo.items()}

    rows = []
    for ym, name in POLICIES:
        row = dict(ym=ym, policy=name)
        for k, _ in METRICS:
            before, after = window_change(s[k], ym)
            d = after - before
            lo, hi = band[k]
            row.update({f"{k}_before": before, f"{k}_after": after, f"{k}_diff": d,
                        f"{k}_flag": "이례적 하락" if d < lo else "이례적 상승" if d > hi else ""})
        row["n_top_after"] = int(s.loc[[month_add(ym, 1), month_add(ym, 2)], "n_top"].mean())
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(f"{out}/policies.csv", index=False)

    pd.set_option("display.width", 220)
    print(f"월별 지표 {len(s)}개월, 가짜 시점 {len(placebo['lam'])}개")
    for k, label in METRICS:
        print(f"  가짜 시점 5~95% 범위 [{label}]: {band[k][0]:+.4f} ~ {band[k][1]:+.4f}")
    print()
    for _, r in t.iterrows():
        cells = [f"{r[k + '_before']:.4f}→{r[k + '_after']:.4f} ({r[k + '_diff']:+.4f}{' ' + r[k + '_flag'] if r[k + '_flag'] else ''})"
                 for k, _ in METRICS]
        print(f"{r.ym} {r.policy:28s} | " + " | ".join(cells) + f" | 상위5% 표본/월 {r.n_top_after}")
    pd.DataFrame(band, index=["p5", "p95"]).to_csv(f"{out}/placebo_band.csv")


if __name__ == "__main__":
    main(*sys.argv[1:])
