"""서울 아파트 분포 지표 API.

실행: uvicorn main:app --host 0.0.0.0 --port 8000  (Docker Compose의 api 서비스)
조회 화면: http://localhost:8000   API 문서: http://localhost:8000/docs
"""
from enum import Enum
from pathlib import Path as FilePath

from fastapi import FastAPI, HTTPException, Path, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from apt_pipeline import config, service
from apt_pipeline.db import Database

app = FastAPI(
    title="서울 아파트 평당가격 분포 API",
    description=("단지별 월평균 평당가격 분포의 피팅 결과(하위 95% Log-normal, 상위 5% Power-law, 지니계수)를 조회합니다.\n\n"
                 "조회 화면은 [http://localhost:8000](/) 에 있습니다."),
    version="1.1.0",
)
db = Database()
STATIC = FilePath(__file__).parent / "static"

# 드롭다운으로 고를 수 있도록 지역을 목록(Enum)으로 정의
Region = Enum("Region", [(n, n) for n in ["서울", *config.SEOUL_GU.values()]], type=str)
YM = Path(pattern=r"^\d{4}-(0[1-9]|1[0-2])$", description="연월 YYYY-MM (예: 2026-10)",
          json_schema_extra={"example": "2026-10"})


class Fit(BaseModel):
    ym: str = Field(description="연월 YYYY-MM")
    region: str = Field(description="지역 이름")
    region_code: str = Field(description="법정동 코드 5자리")
    n: int | None = Field(description="분석한 단지 수 (단지별 월평균 평당가격 사용)")
    median_price: int | None = Field(description="대표 평당가격, 만원 (하위 95% log-normal의 중앙값 exp(μ)) [서울 전체만]")
    tail_start: float | None = Field(description="상위 5%가 시작되는 평당가격, 만원")
    sigma: float | None = Field(description="가격 퍼짐: 하위 95% log-normal의 σ. 클수록 단지 간 가격 차이가 큼 [서울 전체만]")
    mu: float | None = Field(description="하위 95% log-normal의 μ [서울 전체만]")
    gini: float | None = Field(description="지니계수. 0이면 모든 단지 가격이 같고 1에 가까울수록 불평등")
    alpha: float | None = Field(description="꼬리 기울기: 상위 5%부터 최대우도로 잰 α. 작을수록 초고가 단지가 많음 [서울 전체만]")
    alpha_se: float | None = Field(description="alpha의 표준오차. 95% 구간은 ±1.96배 [서울 전체만]")
    alpha_ols: float | None = Field(description="예전 방식(히스토그램 최소제곱) α, 비교용 [서울 전체만]")
    lr_r: float | None = Field(description="꼬리 비교 로그우도비. 양수면 power-law, 음수면 log-normal 쪽 [서울 전체만]")
    lr_p: float | None = Field(description="로그우도비 검정 p값 [서울 전체만]")


def _call(fn, *args, **kw):
    try:
        return fn(*args, db=db, **kw)
    except service.NotFound as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/health", summary="서버 상태")
def health():
    return {"status": "ok"}


@app.get("/regions", summary="조회 가능한 지역 목록")
def regions():
    return service.regions()


@app.get("/months/{region}", summary="지역별 조회 가능한 월 목록", response_model=list[str])
def months(region: Region):
    return _call(service.months, region.value)


@app.get("/complexes/{region}/{ym}", summary="피팅에 쓴 단지별 평균 평당가격 (원자료)")
def complexes(region: Region, ym: str = YM):
    """그달 거래된 단지마다 평균 평당가격(만원)과 거래 건수. 싼 순서."""
    return _call(service.complexes, region.value, ym)


@app.get("/latest", summary="서울 전체 최신 월 지표", response_model=Fit)
def latest():
    return _call(service.latest)


@app.get("/fit/{region}/{ym}", summary="지역·월별 분포 지표", response_model=Fit)
def fit(region: Region, ym: str = YM):
    """분포 피팅은 서울 전체만 합니다. 자치구는 n, gini, tail_start(상위 5% 경계)만 값이 있고 피팅 값은 null이며,
    분포는 /complexes 원자료로 히스토그램을 그려 봅니다. 서울 전체도 단지가 30곳 미만인 달은 피팅하지 않습니다."""
    return _call(service.fit, region.value, ym)


@app.get("/trend/{region}", summary="지역별 월별 지표 추이", response_model=list[Fit])
def trend(region: Region,
          start: str | None = Query(None, description="시작 월 YYYY-MM (비우면 처음부터)"),
          end: str | None = Query(None, description="끝 월 YYYY-MM (비우면 최신까지)")):
    return _call(service.trend, region.value, start=start, end=end)


@app.get("/policies", summary="부동산 대책 목록")
def policy_list():
    """시행일 순. kind는 '대출' 또는 '토허제', targets가 빈 목록이면 서울 전역.
    토허제 대상은 법정동 단위로 근사한 것입니다."""
    return service.policy_list()


@app.get("/percentiles/{region}/{period}", summary="지역·기간별 단지 평당가격 백분위")
def percentiles(region: Region,
                period: str = Path(pattern=r"^\d{4}(-(0[1-9]|1[0-2]))?$",
                                   description="YYYY-MM(그달) 또는 YYYY(그해 거래로 만든 단지 평균)",
                                   json_schema_extra={"example": "2025"}),
                p: list[float] | None = Query(None, description="백분위, 여러 번 지정 가능 (비우면 50, 90, 95, 99.7)")):
    """단지별 평균 평당가격(만원/평)의 백분위. p=50이 중앙값.
    complete가 false면 미완성 기간(신고 기한 30일이 안 지난 달, 또는 12개월이 다 차지 않은 해)이고 start_ym~end_ym이 실제로 쓴 달입니다."""
    return _call(service.percentiles, region.value, period, ps=tuple(p) if p else service.DEFAULT_PS)


@app.get("/policy_window/{policy_id}", summary="대책 시행 전후 분포 비교 (서울 전체)")
def policy_window(policy_id: str, months: int = Query(6, description="창 길이: 6 또는 12개월")):
    """대시보드 '정책 전후 비교'와 같은 규칙: 시행 월·진행 중인 달 제외, 창 길이가 다르면 짧은 쪽에 맞춤.
    시점 비교일 뿐 대책의 인과 효과가 아닙니다. policy_id는 /policies에서 확인합니다."""
    return _call(service.policy_window, policy_id, months)
