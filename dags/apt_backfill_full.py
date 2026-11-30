"""2011-01 ~ 2026-10 전 기간 백필 (2026-11부터는 매일 수집 DAG가 담당).

기존 CSV(2011~2018)는 두 가지 문제가 있어 전 기간을 API로 다시 받는다.
  1) 2015-01~08, 2016~2018 파일은 계약일이 '1~10' 같은 10일 구간이라 적재되지 않았다.
  2) 옛 수집 코드가 1페이지(999건)만 받아 거래가 많은 구-월 26곳이 999건에서 잘려 있었다.
기존 CSV는 적재하지 않고, API 결과와 건수를 대조하는 데만 쓴다 (apt_pipeline.compare_legacy).

예전 백필 DAG(apt_backfill_monthly, 2024-01~2026-08)를 대체한다.
dag_id를 새로 만들어야 catchup이 2011-01부터 처음부터 다시 돈다.

월 단위 스케줄 + catchup=True 로 켜두면 Airflow가 지난 달들을 하나씩 실행한다.
max_active_runs=1 이라 한 번에 한 달씩, 순서대로 진행된다.
(서울 25구 × 190개월 ≈ 4,750회 + 1,000건 넘는 달의 추가 페이지 → 하루 한도 10,000회 안)
켜기 전에 DB에 있는 legacy 행을 지울 것: docs/backfill_2011_2026.md 참고
"""
from datetime import timedelta

import pendulum
from airflow.sdk import dag, get_current_context, task

from apt_pipeline import jobs

KST = pendulum.timezone("Asia/Seoul")


@dag(
    dag_id="apt_backfill_full",
    schedule="@monthly",
    start_date=pendulum.datetime(2011, 1, 1, tz=KST),
    end_date=pendulum.datetime(2026, 10, 31, tz=KST),
    catchup=True,
    max_active_runs=1,
    default_args={"retries": 3, "retry_delay": timedelta(minutes=5)},
    tags=["apt", "backfill"],
)
def apt_backfill_full():

    @task
    def target_month():
        # logical_date = 매월 1일 00:00(KST) → 그 달을 담당
        start = get_current_context()["logical_date"].in_timezone(KST)
        return start.format("YYYY-MM")

    @task
    def plan(ym):
        return jobs.plan_jobs([ym])

    @task(max_active_tis_per_dag=4)
    def collect(job):
        return jobs.collect(job["lawd_cd"], job["ym"])

    @task
    def check(results, ym):
        return jobs.quality_check(list(results), required_months=[ym])

    @task
    def fit(ym):
        return jobs.refit(ym)

    ym = target_month()
    results = collect.expand(job=plan(ym))
    check(results, ym) >> fit(ym)


apt_backfill_full()
