"""(수동 실행 1회) 기존 2011~2019 CSV 적재 → 월별 피팅.

legacy_data/ 폴더에 예전 CSV들을 넣고 Airflow 화면에서 이 DAG를 Trigger 하면 된다.

※ 2011~2018년을 API로 다시 받은 뒤(apt_backfill_full)에는 실행하지 않는다.
  CSV 행은 층 정보가 없어 거래 키가 API 행과 달라지므로, 같은 거래가 두 번 들어간다.
  그래서 DB에 2019년 이전 API 거래가 있으면 적재를 멈추도록 막아 두었다.
  CSV는 대조용으로만 쓴다: python -m apt_pipeline.compare_legacy
"""
import pendulum
from airflow.sdk import dag, task

from apt_pipeline import jobs
from apt_pipeline.db import Database
from apt_pipeline.legacy_loader import load_folder

LEGACY_DIR = "/opt/airflow/legacy_data"


@dag(
    dag_id="apt_load_legacy",
    schedule=None,                          # 수동 실행 전용
    start_date=pendulum.datetime(2026, 10, 1, tz="Asia/Seoul"),
    catchup=False,
    tags=["apt", "legacy"],
)
def apt_load_legacy():

    @task
    def load():
        db = Database()
        n_api_old = db.query(
            "SELECT COUNT(*) AS n FROM deals "
            "WHERE source = 'api' AND deal_date < '2019-01-01'")["n"].iloc[0]
        if n_api_old:
            raise ValueError(
                f"2019년 이전 거래가 이미 API로 {int(n_api_old):,}건 들어 있어 CSV를 적재하지 않습니다 "
                "(같은 거래가 중복됨). CSV는 apt_pipeline.compare_legacy로 대조에만 쓰세요.")
        return load_folder(LEGACY_DIR, db)   # 적재된 'YYYY-MM' 목록

    @task(max_active_tis_per_dag=8)
    def fit(ym):
        return jobs.refit(ym)

    fit.expand(ym=load())


apt_load_legacy()
