"""선행연구(Kim et al. 2017) 방식의 몸통(log-normal) 검증: 월별 μ·σ 기울기 대 모형 예측 기울기.

입력: 단지-월 평균 평당가격 CSV (ym, sgg_cd, umd_nm, apt_nm, ppp, n)
실행: python analysis/kim2017_body_check.py <csv> [출력 폴더]

논문이 한 것 (몸통 = 0~95% 분위)
  1. 한 해 안에서 3~12월 매달 몸통에 log-normal MLE → μ_t, σ_t (오차 막대 = 데이터 흩어짐에서)
  2. μ_t = A·t + μ0,  σ_t = B·√t + σ0 로 직선 → A ± , B ± (데이터 기울기)
  3. 모형(새 값이 기존 분포처럼 들어오는 성장 과정)의 예측: A = λ·ln(1+b),  B = √λ·|ln(1+b)|
     몸통 모수 b, λ의 ±를 오차 전파 → 모형 A ± , B ±
  4. ± 범위가 겹치면 "오차 범위 안에서 일치"
여기서
  - 매달 단면: 최근 12개월 안에 거래된 단지의 최신 가격 (2011-01부터 이어진 표에서 직전 거래가로 채움).
    논문의 '오래되지 않은(non-stale) 예측'에 대응. 단면마다 95% 분위 아래가 몸통.
    (그해 1월부터 쌓는 단면은 3월 2~4천 곳 → 12월 4~6천 곳으로 늘며 늦게 거래된 단지가 더해져
     μ 기울기가 실제 가격 변화보다 크게 낮아진다. 2023~2025년엔 가격이 올랐는데도 음수. 그래서 쓰지 않음)
  - μ, σ = log 가격의 평균·표준편차 (log-normal MLE), 오차 = σ/√n, σ/√(2n)
  - 시간 t = 월(3~12), λ도 월 단위
  - 몸통 모수: 그해 연평균이 95% 분위 아래인 단지들. 월별 값 11개의 평균 ± 표준오차
    b 두 가지: 거래 1번당(논문 정의, λ와 짝이 맞음) / 월 평균(2019 코드, 거래 없는 달 0% 포함)
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kim2017_paper_errors import mean_se, monthly_params  # noqa: E402
from kim2017_replication import CX, monthly_table  # noqa: E402
from three_markets import yearly_complexes  # noqa: E402

MONTHS = range(3, 13)        # 논문: 3~12월


def model_slopes(b, sb, lam, slam):
    """A = λ ln(1+b), B = √λ |ln(1+b)| 와 오차 전파한 ±."""
    if b <= -1 or lam <= 0:
        return (np.nan,) * 4
    L = np.log(1 + b)
    A = lam * L
    sA = np.sqrt((L * slam) ** 2 + (lam * sb / (1 + b)) ** 2)
    B = np.sqrt(lam) * abs(L)
    sB = np.sqrt((abs(L) / (2 * np.sqrt(lam)) * slam) ** 2 + (np.sqrt(lam) * sb / (1 + b)) ** 2)
    return A, sA, B, sB


def check_paper():
    A, sA, B, sB = model_slopes(-0.12, 0.04, 1.11e-2, 0.48e-2)
    print(f"검산(논문 몸통 모수): 모형 A = {A:.4f} ± {sA:.4f} (논문 −0.0015 ± 0.0008), "
          f"B = {B:.4f} ± {sB:.4f} (논문 0.014 ± 0.006)")


def body_mu_sigma(v):
    v = v[np.isfinite(v) & (v > 0)]
    body = v[v < np.quantile(v, 0.95)]
    lx = np.log(body)
    n = len(lx)
    return lx.mean(), lx.std(), lx.std() / np.sqrt(n), lx.std() / np.sqrt(2 * n), n


def slope(t, y):
    coef, cov = np.polyfit(t, y, 1, cov=True)
    return coef[0], np.sqrt(cov[0, 0])


def overlap(a, sa, d, sd):
    if not all(np.isfinite([a, sa, d, sd])):
        return np.nan
    return bool(max(a - sa, d - sd) <= min(a + sa, d + sd))


def main(csv, out="analysis/kim2017_replication"):
    os.makedirs(out, exist_ok=True)
    check_paper()
    mdf = monthly_table(csv)
    ydf = yearly_complexes(csv)
    months = sorted(mdf.ym.unique())
    raw = mdf.pivot_table(index=CX, columns="ym", values="ppp").reindex(columns=months)
    filled = raw.ffill(axis=1)
    pos = np.arange(len(months))[None, :]
    last = pd.DataFrame(np.where(raw.notna(), pos, np.nan), index=raw.index, columns=months).ffill(axis=1)
    recent = filled.where((pos - last.to_numpy()) < 12)          # 최근 12개월 안에 거래된 단지의 최신 가격
    rows, monthly = [], []
    for yr, yd in ydf.groupby("year"):
        if yr == int(months[0][:4]):
            continue
        cols = [f"{yr}-{m:02d}" for m in range(1, 13)]
        table = raw[cols].ffill(axis=1)
        mu, sg = [], []
        for m in MONTHS:
            a, s, sa, ss, n = body_mu_sigma(recent[cols[m - 1]].to_numpy(float))
            mu.append(a)
            sg.append(s)
            monthly.append(dict(year=yr, month=m, n_body=n, mu=a, mu_se=sa, sigma=s, sigma_se=ss))
        t = np.array(list(MONTHS), float)
        A_d, sA_d = slope(t, np.array(mu))
        B_d, sB_d = slope(np.sqrt(t), np.array(sg))

        x = yd.ppp.to_numpy()
        ids = yd[yd.ppp < np.quantile(x, 0.95)].set_index(CX).index
        b_m, b_t, lam_t, _, _, _, _ = monthly_params(table.reindex(ids).to_numpy(float))
        lam, slam = mean_se(lam_t)
        for bname, bt in (("거래 1번당 (논문)", b_t), ("월 평균 (2019 코드)", b_m)):
            b, sb = mean_se(bt)
            A_m, sA_m, B_m, sB_m = model_slopes(b, sb, lam, slam)
            rows.append(dict(b_def=bname, year=yr, b_pct=100 * b, sb_pct=100 * sb, lam=lam, slam=slam,
                             A_data=A_d, sA_data=sA_d, A_model=A_m, sA_model=sA_m, ok_A=overlap(A_m, sA_m, A_d, sA_d),
                             B_data=B_d, sB_data=sB_d, B_model=B_m, sB_model=sB_m, ok_B=overlap(B_m, sB_m, B_d, sB_d)))
    res = pd.DataFrame(rows)
    res.round(6).to_csv(f"{out}/body_check.csv", index=False)
    pd.DataFrame(monthly).round(5).to_csv(f"{out}/body_monthly.csv", index=False)

    pd.set_option("display.width", 240)
    f = lambda v, s, k=4: f"{v:.{k}f}±{s:.{k}f}" if np.isfinite(v) else "-"   # noqa: E731
    for bname in res.b_def.unique():
        t = res[res.b_def == bname]
        print(f"\n== b: {bname} | A = μ의 월 기울기, B = σ의 √월 기울기 ==")
        print(pd.DataFrame({
            "연도": t.year, "b(%)": [f(v, s, 2) for v, s in zip(t.b_pct, t.sb_pct)],
            "λ": [f(v, s, 3) for v, s in zip(t.lam, t.slam)],
            "A 데이터": [f(v, s) for v, s in zip(t.A_data, t.sA_data)],
            "A 모형": [f(v, s) for v, s in zip(t.A_model, t.sA_model)], "A 겹침": t.ok_A,
            "B 데이터": [f(v, s) for v, s in zip(t.B_data, t.sB_data)],
            "B 모형": [f(v, s) for v, s in zip(t.B_model, t.sB_model)], "B 겹침": t.ok_B}).to_string(index=False))
        both = (t.ok_A == True) & (t.ok_B == True)  # noqa: E712
        print(f"겹침: A {int((t.ok_A == True).sum())}/{len(t)}년, B {int((t.ok_B == True).sum())}/{len(t)}년, "  # noqa: E712
              f"둘 다 {int(both.sum())}/{len(t)}년")


if __name__ == "__main__":
    main(*sys.argv[1:])
