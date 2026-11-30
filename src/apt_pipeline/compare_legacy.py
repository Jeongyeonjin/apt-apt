"""기존 CSV(2011~2018)와 API로 다시 받은 거래의 구-월별 건수 대조.

기존 CSV는 DB에 넣지 않고 이 대조에만 쓴다 (apt_backfill_full 이후).
날짜 칸이 '1~10' 같은 10일 구간인 파일(2015-01~08, 2016~2018)도 건수는 셀 수 있도록
legacy_loader처럼 날짜를 해석하지 않고 '년'·'월' 칸만 본다.

사용: python -m apt_pipeline.compare_legacy [CSV 폴더] [결과 CSV]
  기본값: legacy_data  →  analysis/legacy_vs_api.csv
"""
import sys
from pathlib import Path

import pandas as pd

from . import config
from .legacy_loader import LEGACY_COLUMNS
from .records import to_int

# 예전 수집 코드는 numOfRows=999로 1페이지만 받았다.
# 구-월 건수가 999 근처(실제 파일엔 997·998도 있음)인데 API가 더 많이 주면 잘린 것으로 본다.
LEGACY_PAGE = 999
TRUNC_MIN = 990


def _read_raw(path):
    for enc in ("cp949", "utf-8-sig"):
        try:
            return pd.read_csv(path, header=None, names=LEGACY_COLUMNS, dtype=str,
                               encoding=enc, keep_default_na=False)
        except UnicodeDecodeError:
            if enc == "utf-8-sig":
                raise


def legacy_counts(folder):
    """CSV 폴더 → 서울 구-월별 원본 행 수 (sgg_cd, ym, legacy_n)."""
    frames = []
    for f in sorted(Path(folder).rglob("*.csv")):
        df = _read_raw(f)
        sgg = df["법정동시군구코드"].str.strip()
        y, m = df["년"].map(to_int), df["월"].map(to_int)
        ok = sgg.isin(config.SEOUL_GU.keys()) & y.notna() & m.notna()
        frames.append(pd.DataFrame({
            "sgg_cd": sgg[ok],
            "ym": [f"{int(a):04d}-{int(b):02d}" for a, b in zip(y[ok], m[ok])],
        }))
    if not frames:
        raise FileNotFoundError(f"{folder} 에 CSV가 없습니다.")
    return (pd.concat(frames).groupby(["sgg_cd", "ym"]).size()
              .rename("legacy_n").reset_index())


def api_counts(db, start, end):
    """DB의 API 거래 → 구-월별 건수 (해제 포함 / 해제 제외). start ≤ ym ≤ end."""
    df = db.query(
        "SELECT sgg_cd, SUBSTR(CAST(deal_date AS TEXT), 1, 7) AS ym, "
        "COUNT(*) AS api_n, "
        "SUM(CASE WHEN cdeal_type = 'O' THEN 1 ELSE 0 END) AS api_cancelled "
        "FROM deals WHERE source = 'api' AND deal_date >= ? AND deal_date < ? "
        "GROUP BY sgg_cd, SUBSTR(CAST(deal_date AS TEXT), 1, 7)",
        (f"{start}-01", _next_month_first(end)))
    return df.astype({"api_n": int, "api_cancelled": int})


def _next_month_first(ym):
    y, m = map(int, ym.split("-"))
    return f"{y + (m == 12):04d}-{m % 12 + 1:02d}-01"


def compare(legacy, api):
    """두 건수표를 합쳐 상태를 붙인다. CSV에 있는 달만 대상으로 한다."""
    out = legacy.merge(api, on=["sgg_cd", "ym"], how="left")
    out["api_n"] = out["api_n"].fillna(0).astype(int)
    out["api_cancelled"] = out["api_cancelled"].fillna(0).astype(int)
    out["diff"] = out["api_n"] - out["legacy_n"]
    out["gu"] = out["sgg_cd"].map(config.SEOUL_GU)

    def status(r):
        if r.api_n == 0:
            return "API 없음"
        if TRUNC_MIN <= r.legacy_n <= LEGACY_PAGE and r.api_n > LEGACY_PAGE:
            return "CSV 잘림"
        if r["diff"] == 0:
            return "일치"
        return "차이"

    out["status"] = out.apply(status, axis=1)
    return out[["ym", "sgg_cd", "gu", "legacy_n", "api_n", "api_cancelled", "diff", "status"]] \
        .sort_values(["ym", "sgg_cd"]).reset_index(drop=True)


def summarize(out):
    lines = [f"대조한 구-월 {len(out):,}개 (CSV {out.legacy_n.sum():,}건 / API {out.api_n.sum():,}건)"]
    for s, n in out["status"].value_counts().items():
        lines.append(f"  {s}: {n}개")
    cut = out[out.status == "CSV 잘림"]
    if len(cut):
        lines.append(f"CSV가 {LEGACY_PAGE}건 페이지에서 잘린 구-월 (구별 개월 수):")
        for gu, n in cut["gu"].value_counts().items():
            lines.append(f"  {gu}: {n}개월")
    rest = out[out.status == "차이"]
    if len(rest):
        lines.append(f"차이 비율 중앙값 (잘림 제외): {(rest['diff'].abs() / rest.legacy_n).median():.1%}")
    return "\n".join(lines)


def main(folder="legacy_data", out_path="analysis/legacy_vs_api.csv", db=None):
    from .db import Database
    legacy = legacy_counts(folder)
    api = api_counts(db or Database(), legacy.ym.min(), legacy.ym.max())
    out = compare(legacy, api)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False, encoding="utf-8-sig")   # 엑셀에서 한글이 안 깨지게
    print(summarize(out))
    print(f"저장: {out_path}")
    return out


if __name__ == "__main__":
    main(*sys.argv[1:3])
