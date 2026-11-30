"""분포 분석용 원자료 내보내기: 단지-월 평균 평당가격 CSV (ym, sgg_cd, umd_nm, apt_nm, ppp, n).

PostgreSQL 전용 (to_char). 대시보드 컨테이너는 analysis/ 폴더를 마운트하지 않으므로 표준입력으로 넘겨 실행한다:
    docker compose exec -T dashboard python - < analysis/export_complex_month.py > analysis/complex_month.csv
"""
import sys

from apt_pipeline.db import Database

db = Database()
df = db.query(
    "SELECT to_char(deal_date, 'YYYY-MM') AS ym, sgg_cd, umd_nm, apt_nm, "
    "AVG(price_per_pyeong) AS ppp, COUNT(*) AS n FROM deals "
    "WHERE cdeal_type IS NULL OR cdeal_type <> 'O' "
    "GROUP BY 1, 2, 3, 4 ORDER BY 1")
df.to_csv(sys.stdout, index=False)
