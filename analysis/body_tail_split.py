"""몸통(하위 95%)과 꼬리(95~99.7%)를 따로 피팅해 분포를 비교한다. 단위: 해마다 서울 단지 연평균 평당가격.

입력: 단지-월 평균 평당가격 CSV (ym, sgg_cd, umd_nm, apt_nm, ppp, n), analysis/kim2017_replication/paper_errors.csv(선행연구 방식 α)
실행: python analysis/body_tail_split.py <csv> [출력 폴더]  →  split_body.csv, split_body_families.csv, split_tail.csv

몸통: 95% 지점에서 오른쪽이 잘린 표본으로 보고(절단 최대우도) 분포 8개를 맞춘다. log-normal은 붓스트랩 KS로 검정.
꼬리: 95~99.7% 구간(선행연구와 같음)을 양쪽이 잘린 표본으로 보고
      power-law · log-normal · 지수 · 늘인 지수 · cutoff power-law를 맞춘다.
      power-law와 log-normal은 붓스트랩 KS, power-law와 나머지는 Vuong(겹치지 않는 모형)·LR(cutoff) 검정으로 비교.
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from three_markets import yearly_complexes  # noqa: E402

PE = "analysis/kim2017_replication/paper_errors.csv"
LO, HI = 0.95, 0.997
B_BODY, B_TAIL, B_TAIL_LN = 200, 500, 300
RNG = np.random.default_rng(0)
E = np.exp


def nm(f, starts):
    best = None
    for s in starts:
        r = optimize.minimize(f, np.asarray(s, float), method="Nelder-Mead",
                              options=dict(maxiter=20000, maxfev=20000, xatol=1e-8, fatol=1e-9))
        if best is None or r.fun < best.fun:
            best = r
    return best


def ks(F_sorted):
    n = len(F_sorted)
    i = np.arange(1, n + 1)
    return float(np.max(np.maximum(i / n - F_sorted, F_sorted - (i - 1) / n)))


# ================= 몸통 =================
def gb2_lp(y, a, lb, p, q):
    z = a * (y - lb)
    return np.log(a) + p * z - special.betaln(p, q) - (p + q) * np.logaddexp(0, z)


def gb2_lc(y, a, lb, p, q):
    return np.log(special.betainc(p, q, special.expit(a * (y - lb))))


def _gb2_starts(y, extra):
    a0 = np.log(np.pi / (y.std() * np.sqrt(3)))
    return [[a0, np.median(y)] + list(e) for e in extra]


def _gamma_start(y):
    x = E(y)
    m, v = x.mean(), x.var()
    return [[np.log(m * m / v), np.log(v / m)]]


BODY = {  # 이름: (모수 수, log 밀도(y), log 누적(y), 시작값)  — y = log(가격/중앙값)
    "log-normal": (2, lambda y, t: stats.norm.logpdf(y, t[0], E(t[1])),
                   lambda y, t: stats.norm.logcdf(y, t[0], E(t[1])),
                   lambda y: [[y.mean(), np.log(y.std())]]),
    "log-logistic": (2, lambda y, t: stats.logistic.logpdf(y, t[0], E(t[1])),
                     lambda y, t: stats.logistic.logcdf(y, t[0], E(t[1])),
                     lambda y: [[y.mean(), np.log(y.std() * np.sqrt(3) / np.pi)]]),
    "gamma": (2, lambda y, t: stats.gamma.logpdf(E(y), E(t[0]), scale=E(t[1])) + y,
              lambda y, t: stats.gamma.logcdf(E(y), E(t[0]), scale=E(t[1])), _gamma_start),
    "Weibull": (2, lambda y, t: stats.weibull_min.logpdf(E(y), E(t[0]), scale=E(t[1])) + y,
                lambda y, t: stats.weibull_min.logcdf(E(y), E(t[0]), scale=E(t[1])),
                lambda y: [[np.log(1.28 / y.std()), np.log(E(y).mean())]]),
    "log-skew-normal": (3, lambda y, t: stats.skewnorm.logpdf(y, t[2], t[0], E(t[1])),
                        lambda y, t: stats.skewnorm.logcdf(y, t[2], t[0], E(t[1])),
                        lambda y: [[y.mean() + d * y.std(), np.log(y.std() * f), s]
                                   for d, f, s in ((0, 1, 0), (0.6, 1.3, -2), (-0.6, 1.3, 2))]),
    "Dagum": (3, lambda y, t: gb2_lp(y, E(t[0]), t[1], E(t[2]), 1.0),
              lambda y, t: gb2_lc(y, E(t[0]), t[1], E(t[2]), 1.0),
              lambda y: _gb2_starts(y, [[0.0], [1.0], [-0.7]])),
    "Singh-Maddala": (3, lambda y, t: gb2_lp(y, E(t[0]), t[1], 1.0, E(t[2])),
                      lambda y, t: gb2_lc(y, E(t[0]), t[1], 1.0, E(t[2])),
                      lambda y: _gb2_starts(y, [[0.0], [1.0], [-0.7]])),
    "GB2": (4, lambda y, t: gb2_lp(y, E(t[0]), t[1], E(t[2]), E(t[3])),
            lambda y, t: gb2_lc(y, E(t[0]), t[1], E(t[2]), E(t[3])),
            lambda y: _gb2_starts(y, [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])),
}


def body_fit(fam, y, c):
    k, lp, lc, st = BODY[fam]
    n = len(y)

    def nll(t):
        if not np.all(np.isfinite(t)) or np.any(np.abs(t) > 25):
            return 1e18
        v = lp(y, t).sum() - n * lc(c, t)
        return -v if np.isfinite(v) else 1e18
    r = nm(nll, st(y))
    return r.x, -r.fun, k


def truncnorm_fit(y, c):
    n = len(y)

    def nll(t):
        s = E(t[1])
        return -(stats.norm.logpdf(y, t[0], s).sum() - n * stats.norm.logcdf(c, t[0], s))
    r = nm(nll, [[y.mean(), np.log(y.std())]])
    return r.x[0], E(r.x[1])


def body_year(x):
    y = np.log(x / np.median(x))
    c = np.quantile(y, LO)
    yb = np.sort(y[y <= c])
    n = len(yb)
    rows = {}
    for fam in BODY:
        t, ll, k = body_fit(fam, yb, c)
        lc = BODY[fam][2]
        rows[fam] = dict(k=k, BIC=k * np.log(n) - 2 * ll, D=ks(E(lc(yb, t) - lc(c, t))))
    T = pd.DataFrame(rows).T.astype(float)
    mu, s = truncnorm_fit(yb, c)
    b = (c - mu) / s
    D0 = ks(stats.truncnorm.cdf(yb, -np.inf, b, mu, s))
    Ds = []
    for _ in range(B_BODY):
        z = np.sort(stats.truncnorm.rvs(-np.inf, b, mu, s, size=n, random_state=RNG))
        m2, s2 = truncnorm_fit(z, c)
        Ds.append(ks(stats.truncnorm.cdf(z, -np.inf, (c - m2) / s2, m2, s2)))
    q = {pp: float(E(np.quantile(yb, pp) - (mu + s * stats.norm.ppf(pp * stats.norm.cdf(b)))))
         for pp in (0.01, 0.10, 0.50, 0.90)}
    info = dict(n_body=n, D_ln=D0, p_ln=float(np.mean(np.array(Ds) >= D0)), skew=float(stats.skew(yb)),
                q1=q[0.01], q10=q[0.10], q50=q[0.50], q90=q[0.90], sigma=s)
    return T, info


# ================= 꼬리 =================
def tail_year(x):
    lo, hi = np.quantile(x, LO), np.quantile(x, HI)
    xt = np.sort(x[(x >= lo) & (x <= hi)])
    n = len(xt)
    u, U = xt / lo, hi / lo
    LU = np.log(U)
    S = np.linspace(0, LU, 4001)

    def pl_lp(t, uu):
        a = E(t[0])
        return np.log(a) - (a + 1) * np.log(uu) - np.log1p(-U ** (-a))

    def pl_cdf(t, uu):
        a = E(t[0])
        return (1 - uu ** (-a)) / (1 - U ** (-a))

    def ex_lp(t, uu):
        lam = E(t[0])
        return np.log(lam) - lam * (uu - 1) - np.log(-np.expm1(-lam * (U - 1)))

    def ex_cdf(t, uu):
        lam = E(t[0])
        return np.expm1(-lam * (uu - 1)) / np.expm1(-lam * (U - 1))

    def ln_logz(mu, s):
        a, b = stats.norm.logsf(0, mu, s), stats.norm.logsf(LU, mu, s)
        return a + np.log1p(-E(b - a))

    def ln_lp(t, uu):
        mu, s = t[0], E(t[1])
        return stats.norm.logpdf(np.log(uu), mu, s) - np.log(uu) - ln_logz(mu, s)

    def ln_cdf(t, uu):
        mu, s = t[0], E(t[1])
        a = stats.norm.logsf(0, mu, s)
        with np.errstate(divide="ignore"):
            num = a + np.log1p(-E(stats.norm.logsf(np.log(uu), mu, s) - a))
        return E(num - ln_logz(mu, s))

    def se_lp(t, uu):
        lam, bt = E(t[0]), E(t[1])
        return (np.log(lam) + np.log(bt) + (bt - 1) * np.log(uu) - lam * (uu ** bt - 1)
                - np.log(-np.expm1(-lam * (U ** bt - 1))))

    def se_cdf(t, uu):
        lam, bt = E(t[0]), E(t[1])
        return np.expm1(-lam * (uu ** bt - 1)) / np.expm1(-lam * (U ** bt - 1))

    def plc_dens(a, g):
        return E(-a * S - g * (E(S) - 1))

    def plc_lp(t, uu):
        a, g = t[0], E(t[1])
        return -(a + 1) * np.log(uu) - g * (uu - 1) - np.log(np.trapz(plc_dens(a, g), S))

    def plc_cdf(t, uu):
        d = plc_dens(t[0], E(t[1]))
        cum = np.concatenate([[0], np.cumsum((d[1:] + d[:-1]) / 2 * np.diff(S))])
        return np.interp(np.log(uu), S, cum / cum[-1])

    a0 = 1 / np.mean(np.log(u))
    specs = {
        "power-law": (1, pl_lp, pl_cdf, [[np.log(max(a0, 0.5))]]),
        "exponential": (1, ex_lp, ex_cdf, [[np.log(1 / np.mean(u - 1))]]),
        "log-normal": (2, ln_lp, ln_cdf, [[0.0, np.log(0.3)], [-1.0, np.log(0.5)], [-3.0, np.log(1.0)]]),
        "stretched-exp": (2, se_lp, se_cdf, [[np.log(1 / np.mean(u - 1)), 0.0], [np.log(2.0), np.log(0.5)]]),
        "PL+cutoff": (2, plc_lp, plc_cdf, [[a0, np.log(0.1)], [a0, np.log(1.0)]]),
    }
    M = {}
    for name, (k, lp, cdf, st) in specs.items():
        def nll(t, lp=lp):
            if not np.all(np.isfinite(t)) or np.any(np.abs(t) > 25):
                return 1e18
            v = lp(t, u).sum()
            return -v if np.isfinite(v) else 1e18
        r = nm(nll, st)
        M[name] = dict(k=k, ll=-r.fun, AIC=2 * k + 2 * r.fun, t=r.x, lpi=lp(r.x, u), D=ks(cdf(r.x, u)))

    a_hat = E(M["power-law"]["t"][0])
    lu = np.log(u)

    def pl_nll(a, lz=lu, m=n):
        return -(m * np.log(a) - (a + 1) * lz.sum() - m * np.log1p(-U ** (-a)))
    h = 1e-4 * a_hat
    se_a = 1 / np.sqrt((pl_nll(a_hat + h) - 2 * pl_nll(a_hat) + pl_nll(a_hat - h)) / h ** 2)

    Ds = []
    for _ in range(B_TAIL):
        z = np.sort((1 - RNG.random(n) * (1 - U ** (-a_hat))) ** (-1 / a_hat))
        lz = np.log(z)
        la = optimize.minimize_scalar(lambda v: pl_nll(E(v), lz), bounds=(np.log(0.01), np.log(200)),
                                      method="bounded").x
        Ds.append(ks((1 - z ** (-E(la))) / (1 - U ** (-E(la)))))
    p_pl = float(np.mean(np.array(Ds) >= M["power-law"]["D"]))

    mu, s = M["log-normal"]["t"][0], E(M["log-normal"]["t"][1])
    Ds = []
    for _ in range(B_TAIL_LN):
        z = np.sort(E(stats.truncnorm.rvs((0 - mu) / s, (LU - mu) / s, mu, s, size=n, random_state=RNG)))
        r = nm(lambda t: (-ln_lp(t, z).sum() if np.all(np.abs(t) < 25) else 1e18), [[mu, np.log(s)]])
        Ds.append(ks(ln_cdf(r.x, z)))
    p_lnt = float(np.mean(np.array(Ds) >= M["log-normal"]["D"]))

    def vuong(a, b):
        d = M[a]["lpi"] - M[b]["lpi"]
        sd = d.std(ddof=1)
        return float(d.sum()), float(2 * stats.norm.sf(abs(d.sum() / (sd * np.sqrt(n))))) if sd > 0 else 1.0

    lr = max(0.0, 2 * (M["PL+cutoff"]["ll"] - M["power-law"]["ll"]))
    out = dict(n_tail=n, range_ratio=U, alpha_mle=a_hat, se_mle=se_a,
               D_pl=M["power-law"]["D"], p_pl=p_pl, D_lnt=M["log-normal"]["D"], p_lnt=p_lnt,
               best_AIC=min(M, key=lambda k: M[k]["AIC"]), p_cutoff=float(0.5 * stats.chi2.sf(lr, 1)) if lr > 0 else 1.0)
    for other in ("log-normal", "exponential", "stretched-exp"):
        R, p = vuong("power-law", other)
        out[f"R_vs_{other}"], out[f"p_vs_{other}"] = R, p
    out.update({f"dAIC_{k}": M[k]["AIC"] - M["power-law"]["AIC"] for k in M})
    return out


def main(csv, OUT="analysis/body_tail_split"):
    os.makedirs(OUT, exist_ok=True)
    Y = yearly_complexes(csv)
    pe = pd.read_csv(PE)
    pe = pe[(pe.b_def == "거래 1번당 (논문)") & (pe["tail"] == "논문 95~99.7%")].set_index("year")
    body, fams, tail = [], [], []
    for yr, d in Y.groupby("year"):
        x = d.ppp.to_numpy()
        T, info = body_year(x)
        best = T.BIC.idxmin()
        info.update(year=yr, best=best, dBIC_ln_minus_best=T.loc["log-normal", "BIC"] - T.loc[best, "BIC"],
                    D_best=T.loc[best, "D"])
        body.append(info)
        for fam in T.index:
            fams.append(dict(year=yr, fam=fam, dBIC=T.loc[fam, "BIC"] - T.loc["log-normal", "BIC"], D=T.loc[fam, "D"]))
        tr = tail_year(x)
        tr.update(year=yr, alpha_ols=pe.alpha_fit.get(yr, np.nan), se_ols=pe.se_fit.get(yr, np.nan))
        tail.append(tr)
        print(yr, "끝", flush=True)
    B = pd.DataFrame(body).set_index("year")
    F = pd.DataFrame(fams).pivot(index="year", columns="fam", values="dBIC")
    T = pd.DataFrame(tail).set_index("year")
    B.round(4).to_csv(f"{OUT}/split_body.csv")
    F.round(2).to_csv(f"{OUT}/split_body_families.csv")
    T.round(4).to_csv(f"{OUT}/split_tail.csv")
    pd.set_option("display.width", 260)
    print("\n== 몸통(하위 95%): log-normal 대비 BIC 차이 (음수 = 더 나음) ==")
    print(F.round(0).to_string())
    print("\n== 몸통: log-normal 검정과 어긋남 (q = 실제/모형 분위수, 몸통 안) ==")
    print(B[["n_body", "best", "dBIC_ln_minus_best", "D_ln", "p_ln", "D_best", "skew", "q1", "q10", "q50", "q90"]].round(3).to_string())
    print("몸통 log-normal 붓스트랩 KS 통과(p>0.05):", int((B.p_ln > 0.05).sum()), "/", len(B),
          "| BIC 1위:", B.best.value_counts().to_dict())
    print("\n== 꼬리(95~99.7%) ==")
    cols = ["n_tail", "range_ratio", "alpha_mle", "se_mle", "alpha_ols", "se_ols", "p_pl", "p_lnt", "best_AIC",
            "R_vs_log-normal", "p_vs_log-normal", "R_vs_exponential", "p_vs_exponential",
            "R_vs_stretched-exp", "p_vs_stretched-exp", "p_cutoff"]
    print(T[cols].round(3).to_string())
    print("꼬리 power-law 통과(p>0.1):", int((T.p_pl > 0.1).sum()), "/", len(T),
          "| log-normal 꼬리 통과(p>0.1):", int((T.p_lnt > 0.1).sum()), "/", len(T),
          "| AIC 1위:", T.best_AIC.value_counts().to_dict())
    print("Vuong p<0.1인 해 (power-law vs log-normal):", int((T["p_vs_log-normal"] < 0.1).sum()),
          "| vs 지수:", int((T["p_vs_exponential"] < 0.1).sum()), "| vs 늘인 지수:", int((T["p_vs_stretched-exp"] < 0.1).sum()),
          "| cutoff LR p<0.1:", int((T.p_cutoff < 0.1).sum()))


if __name__ == "__main__":
    main(*sys.argv[1:])
