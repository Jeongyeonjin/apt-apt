"""율 과정 검정용 패널 내보내기: 단지 × 평형 × 연도별 log 평당가격 평균 CSV.

같은 단지라도 해마다 거래된 평형이 달라 평균이 흔들리므로, 평형(전용면적을 평으로 반올림)까지 같은 단위끼리 비교한다.
열: year, sgg_cd, umd_nm, apt_nm, ptype(평), build_year, n(거래 수), mlog(log 평당가격 평균), vlog(log 평당가격 표본분산)

PostgreSQL 전용. 대시보드 컨테이너는 analysis/를 마운트하지 않으므로 표준입력으로 넘겨 실행한다:
    docker compose exec -T dashboard python - < analysis/export_unit_year.py > analysis/unit_year.csv
"""
import sys

from apt_pipeline.db import Database

db = Database()
df = db.query(
    "SELECT EXTRACT(YEAR FROM deal_date)::int AS year, sgg_cd, umd_nm, apt_nm, "
    "ROUND(area_m2 / 3.305785)::int AS ptype, MAX(build_year) AS build_year, COUNT(*) AS n, "
    "AVG(LN(price_per_pyeong)) AS mlog, VAR_SAMP(LN(price_per_pyeong)) AS vlog FROM deals "
    "WHERE (cdeal_type IS NULL OR cdeal_type <> 'O') AND price_per_pyeong > 0 "
    "GROUP BY 1, 2, 3, 4, 5 ORDER BY 1")
df.to_csv(sys.stdout, index=False)
