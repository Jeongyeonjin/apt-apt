import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis"))
import tail_story as ts  # noqa: E402

rng = np.random.default_rng(1)
PARETO = (rng.pareto(3, 200_000) + 1) * 1000          # 밀도 α = 4
LOGN = np.exp(rng.normal(8, 0.4, 200_000))


def two_gu(extra_tiny=False):
    a = pd.DataFrame({"gu": "가구", "ppp": np.exp(rng.normal(7, 0.3, 6000))})
    b = pd.DataFrame({"gu": "나구", "ppp": np.exp(rng.normal(8, 0.4, 4000))})
    parts = [a, b]
    if extra_tiny:
        parts.append(pd.DataFrame({"gu": "다구", "ppp": [1000.0, 1000.0, 1000.0]}))
    return pd.concat(parts, ignore_index=True)


def test_hill_alpha_pareto():
    assert abs(ts.hill_alpha(PARETO) - 4) < 0.2


def test_hill_alpha_too_few():
    with pytest.raises(ValueError):
        ts.hill_alpha(np.arange(1, 11.0), q=0.05)


def test_cutoff_alphas_pareto_flat():
    a = list(ts.cutoff_alphas(PARETO).values())
    assert max(a) - min(a) < 0.3


def test_cutoff_alphas_lognormal_rises():
    a = ts.cutoff_alphas(LOGN)
    vals = [a[c] for c in sorted(a, reverse=True)]       # 30% → 2%
    assert all(x < y for x, y in zip(vals, vals[1:]))


def test_lognormal_excess_zero():
    assert abs(ts.lognormal_excess(LOGN)) < 0.03


def test_mixture_quantile_matches_sample():
    df = two_gu()
    q = ts.mixture_quantile(ts.gu_params(df), 0.99)
    assert q == pytest.approx(np.quantile(df.ppp, 0.99), rel=0.01)


def test_gu_params_skips_tiny_gu():
    p = ts.gu_params(two_gu(extra_tiny=True))
    assert "다구" not in p.index
    assert p.w.sum() == pytest.approx(1)


def test_hybrid_none_real_equals_mixture():
    df = two_gu()
    assert ts.hybrid_quantile(df, []) == pytest.approx(ts.mixture_quantile(ts.gu_params(df), 0.997), rel=1e-6)


def test_hybrid_all_real_equals_empirical():
    df = two_gu()
    assert ts.hybrid_quantile(df, ["가구", "나구"]) == pytest.approx(np.quantile(df.ppp, 0.997), rel=0.005)


def test_cohort_index_missing_year():
    rows = []
    for yr, f in [(2017, 1.0), (2018, 1.1), (2020, 1.3)]:
        for i in range(100):
            rows.append(dict(year=yr, gu="강남구", sgg_cd="11680", umd_nm="가동", apt_nm=f"단지{i}", ppp=(1000 + i * 10) * f))
    out = ts.cohort_index(pd.DataFrame(rows), 2017)
    assert out.loc[2017, "top"] == pytest.approx(100)
    assert out.loc[2018, "top"] == pytest.approx(110)
    assert 2019 not in out.index or np.isnan(out.loc[2019, "top"])


def test_load_years_drops_2026():
    df = pd.DataFrame({"year": [2025, 2026], "ppp": [1.0, 2.0]})
    assert ts._drop_after(df, 2025).year.max() == 2025
