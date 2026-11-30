"""정책 단기 비교용 패널 내보내기: 단지 × 평형 × 월별 log 평당가격 평균 CSV.

열: ym, sgg_cd, umd_nm, apt_nm, ptype(평), n(거래 수), mlog(log 평당가격 평균)

PostgreSQL 전용. 대시보드 컨테이너는 analysis/를 마운트하지 않으므로 표준입력으로 넘겨 실행한다:
    docker compose exec -T dashboard python - < analysis/export_unit_month.py > analysis/unit_month.csv
"""
import sys

from apt_pipeline.db import Database

db = Database()
df = db.query(
    "SELECT to_char(deal_date, 'YYYY-MM') AS ym, sgg_cd, umd_nm, apt_nm, "
    "ROUND(area_m2 / 3.305785)::int AS ptype, COUNT(*) AS n, AVG(LN(price_per_pyeong)) AS mlog FROM deals "
    "WHERE (cdeal_type IS NULL OR cdeal_type <> 'O') AND price_per_pyeong > 0 "
    "GROUP BY 1, 2, 3, 4, 5 ORDER BY 1")
df.to_csv(sys.stdout, index=False)
