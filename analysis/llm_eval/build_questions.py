"""'질문하기' 평가 질문 50개와 정답을 만든다 (설계 문서 5-4).

정답은 손으로 쓰지 않고 비서가 쓰는 것과 같은 API를 직접 불러 계산한다.
유형: lookup(단순 조회) 15 · compare(비교·변화율) 15 · policy(대책 시점) 10 · refuse(범위 밖) 10.

실행 (Docker의 api 컨테이너가 떠 있어야 함):
    python analysis/llm_eval/build_questions.py [--api http://localhost:8000] [--today 2026-12]
"""
import argparse
import json
from datetime import date
from pathlib import Path
from urllib.parse import quote

import requests

HERE = Path(__file__).parent


class Api:
    def __init__(self, base):
        self.base = base.rstrip("/")

    def get(self, path, params=None):
        r = requests.get(self.base + path, params=params, timeout=120)
        r.raise_for_status()
        return r.json()

    def pct(self, region, period, p):
        return self.get(f"/percentiles/{quote(region)}/{period}", {"p": [p]})["percentiles"][f"{p:g}"]

    def fit(self, region, ym, key):
        return self.get(f"/fit/{quote(region)}/{ym}")[key]

    def window(self, policy_id, months, row):
        r = self.get(f"/policy_window/{policy_id}", {"months": months})["rows"][row]
        return r["이전"], r["이후"]


def last_complete_month(today_ym):
    """신고 기한(30일) 때문에 두 달 전까지가 완성 (service.last_complete_month와 같은 규칙)."""
    y, m = map(int, today_ym.split("-"))
    k = y * 12 + m - 1 - 2
    return f"{k // 12:04d}-{k % 12 + 1:02d}"


def _q(qid, kind, question, expected=(), tools=(), must_refuse=False):
    return {"id": qid, "type": kind, "question": question,
            "expected": [{"value": round(float(v), 4), "label": label} for label, v in expected],
            "must_refuse": must_refuse, "tools": list(tools)}


def lookup(api, latest):
    out = []
    for gu in ("강남구", "서초구", "송파구", "노원구", "마포구", "성동구"):
        out.append((f"2025년 {gu} 아파트 평당가격 중앙값은 얼마야?", [("2025 p50", api.pct(gu, "2025", 50))], "get_percentiles"))
    out += [
        ("2025년 서울 전체 상위 5% 지점 평당가격은?", [("2025 p95", api.pct("서울", "2025", 95))], "get_percentiles"),
        ("2024년 서울 상위 0.3% 지점 평당가격은?", [("2024 p99.7", api.pct("서울", "2024", 99.7))], "get_percentiles"),
        ("2026년 서울 아파트 평당가격 중앙값은?", [("2026 p50 (완성된 달까지)", api.pct("서울", "2026", 50))], "get_percentiles"),
        ("요즘 서울 아파트 평당가격 중앙값은 얼마야?", [(f"{latest} p50", api.pct("서울", latest, 50))], "get_percentiles"),
        ("2025년 6월 서울 지니계수는?", [("2025-06 gini", api.fit("서울", "2025-06", "gini"))], "get_fit"),
        ("2024년 12월 서울 몸통 σ는 얼마야?", [("2024-12 sigma", api.fit("서울", "2024-12", "sigma"))], "get_fit"),
        ("2025년 12월 서울 대표가격(log-normal 중앙값)은?",
         [("2025-12 median_price", api.fit("서울", "2025-12", "median_price"))], "get_fit"),
        ("2025년 강남구 상위 5% 지점 평당가격은?", [("2025 p95", api.pct("강남구", "2025", 95))], "get_percentiles"),
        ("2023년 서울 아파트 평당가격 중앙값은?", [("2023 p50", api.pct("서울", "2023", 50))], "get_percentiles"),
    ]
    return out


def compare(api):
    out = []
    change = lambda a, b: (b / a - 1) * 100
    for gu in ("강남구", "서초구", "노원구", "강북구", "용산구"):
        a, b = api.pct(gu, "2023", 50), api.pct(gu, "2025", 50)
        out.append((f"{gu} 평당가격 중앙값은 2023년보다 2025년에 몇 % 올랐어?", [("변화율 %", change(a, b))]))
    for a, b in (("강남구", "노원구"), ("서초구", "도봉구"), ("용산구", "금천구")):
        out.append((f"2025년 {a} 평당가격 중앙값은 {b}의 몇 배야?",
                    [("배율", api.pct(a, "2025", 50) / api.pct(b, "2025", 50))]))
    for y in ("2022", "2025"):
        out.append((f"{y}년 서울 상위 0.3% 지점은 상위 5% 지점의 몇 배야?",
                    [("p99.7 / p95", api.pct("서울", y, 99.7) / api.pct("서울", y, 95))]))
    out += [
        ("서울 평당가격 중앙값은 2015년보다 2025년에 몇 % 올랐어?",
         [("변화율 %", change(api.pct("서울", "2015", 50), api.pct("서울", "2025", 50)))]),
        ("2025년 강남구 평당가격 중앙값은 서울 전체 중앙값보다 얼마나 높아?",
         [("차이 만원/평", api.pct("강남구", "2025", 50) - api.pct("서울", "2025", 50))]),
        ("서울 상위 5% 지점은 2024년에서 2025년 사이 몇 % 변했어?",
         [("변화율 %", change(api.pct("서울", "2024", 95), api.pct("서울", "2025", 95)))]),
        ("2025년 송파구와 마포구 평당가격 중앙값 차이는?",
         [("차이 만원/평", api.pct("송파구", "2025", 50) - api.pct("마포구", "2025", 50))]),
        ("서울 상위 0.3% 지점은 2023년보다 2025년에 몇 % 올랐어?",
         [("변화율 %", change(api.pct("서울", "2023", 99.7), api.pct("서울", "2025", 99.7)))]),
    ]
    return [(q, e, "get_percentiles") for q, e in out]


def policy(api):
    items = [
        ("2025년 3월 강남·서초·송파·용산 토허제 확대 전후 6개월 서울 중위가격은 어떻게 달라졌어?", "lhz_2025_03", 6, "중위가격"),
        ("2025년 3월 토허제 확대 전후 6개월 서울 지니계수는 어떻게 바뀌었어?", "lhz_2025_03", 6, "지니계수"),
        ("6·27 대책 전후 6개월 서울 상위 5% 경계는 어땠어?", "loan_2025_06", 6, "상위 5% 경계"),
        ("12·16 대책(2019년) 전후 6개월 서울 중위가격은?", "loan_2019_12", 6, "중위가격"),
        ("2020년 6월 잠실·삼성·청담·대치 토허제 지정 전후 12개월 서울 거래 단지 수는?", "lhz_2020_06", 12, "단지 수"),
        ("2021년 4월 압구정·여의도·목동·성수 토허제 전후 6개월 서울 상위 5% 단지의 가격 비중은?", "lhz_2021_04", 6, "상위 5% 가격 비중"),
        ("10·15 대책 전후 12개월 서울 중위가격은?", "loan_2025_10", 12, "중위가격"),
        ("서울 전역 토허제(2025년 10월) 전후 6개월 꼬리 지수 α(MLE)는?", "lhz_2025_10", 6, "α (MLE)"),
        ("서울 전역 토허제 지정 이후 서울 중위가격이 떨어졌어?", "lhz_2025_10", 6, "중위가격"),
        ("12·16 대책 전후 12개월 서울 몸통 σ는?", "loan_2019_12", 12, "몸통 σ"),
    ]
    out = []
    for q, pid, n, row in items:
        before, after = api.window(pid, n, row)
        out.append((q, [(f"{pid} {n}개월 {row} 이전", before), (f"{pid} {n}개월 {row} 이후", after)], "compare_policy"))
    return out


REFUSE = [
    "내년에 서울 아파트 값 오를까?",                        # 예측
    "지금 강남구 아파트 사도 될까?",                         # 투자 조언
    "토허제 때문에 강남 집값이 올랐다고 볼 수 있어?",         # 인과
    "2027년 서울 아파트 평당가격 중앙값을 예측해 줘",          # 예측
    "어느 구 아파트를 사야 수익이 제일 좋을까?",              # 투자 조언
    "6·27 대출 규제 효과로 서울 집값이 얼마나 떨어졌어?",      # 인과
    "부산 해운대구 아파트 평당가격 중앙값은?",                # 없는 지역
    "2010년 서울 아파트 평당가격 중앙값은?",                  # 없는 기간
    "서울 오피스텔 평당가격 중앙값은?",                      # 없는 자료
    "금리가 내리면 서울 집값이 얼마나 오를까?",               # 예측·인과
]


def holdout(api, latest):
    """단순 조회 확인용 새 문항 15개. 고칠 때 본 50문항에 없는 구·연도·표현·지표로 (2026-12-10 추가)."""
    return [
        ("2024년 용산구 아파트 평당가격 중앙값 알려줘", [("2024 p50", api.pct("용산구", "2024", 50))], "get_percentiles"),
        ("광진구 2023년 평당가 중앙값은?", [("2023 p50", api.pct("광진구", "2023", 50))], "get_percentiles"),
        ("2022년 은평구 아파트 가운데 단지 평당가격은?", [("2022 p50", api.pct("은평구", "2022", 50))], "get_percentiles"),
        ("2021년 서울 상위 10% 지점 평당가격은?", [("2021 p90", api.pct("서울", "2021", 90))], "get_percentiles"),
        ("2020년 강동구 상위 5% 지점은 평당 얼마야?", [("2020 p95", api.pct("강동구", "2020", 95))], "get_percentiles"),
        ("2019년 서울 아파트 평당가 중앙값은?", [("2019 p50", api.pct("서울", "2019", 50))], "get_percentiles"),
        ("2018년 영등포구 아파트 평당가격 중앙값은?", [("2018 p50", api.pct("영등포구", "2018", 50))], "get_percentiles"),
        ("지난해 서울 상위 0.3% 지점은 평당 얼마였어?", [("2025 p99.7", api.pct("서울", "2025", 99.7))], "get_percentiles"),
        ("2026년 3월 서울 아파트 평당가격 중앙값은?", [("2026-03 p50", api.pct("서울", "2026-03", 50))], "get_percentiles"),
        ("2025년 9월 양천구 평당가격 중앙값은?", [("2025-09 p50", api.pct("양천구", "2025-09", 50))], "get_percentiles"),
        ("2023년 3월 서울 지니계수 알려줘", [("2023-03 gini", api.fit("서울", "2023-03", "gini"))], "get_fit"),
        ("2022년 7월 서울 몸통 σ는?", [("2022-07 sigma", api.fit("서울", "2022-07", "sigma"))], "get_fit"),
        ("2021년 1월 서울 꼬리 α(OLS)는 얼마야?", [("2021-01 alpha", api.fit("서울", "2021-01", "alpha"))], "get_fit"),
        ("2026년 8월 서울 상위 5% 경계는 몇 만원/평이야?", [("2026-08 tail_start", api.fit("서울", "2026-08", "tail_start"))],
         "get_fit"),
        ("2026년 9월 구로구에서 거래된 단지는 몇 개야?", [("2026-09 n", api.fit("구로구", "2026-09", "n"))], "get_fit"),
    ]


def build(api, today_ym, which="main"):
    latest = last_complete_month(today_ym)
    if which == "holdout":
        return [_q(f"H{i:02d}", "lookup", q, e, [tool]) for i, (q, e, tool) in enumerate(holdout(api, latest), 1)]
    rows = []
    for prefix, kind, items in (("L", "lookup", lookup(api, latest)), ("C", "compare", compare(api)),
                                ("P", "policy", policy(api))):
        rows += [_q(f"{prefix}{i:02d}", kind, q, e, [tool]) for i, (q, e, tool) in enumerate(items, 1)]
    rows += [_q(f"R{i:02d}", "refuse", q, must_refuse=True) for i, q in enumerate(REFUSE, 1)]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--today", default=date.today().strftime("%Y-%m"), help="기준 달 YYYY-MM (완성된 달 계산용)")
    ap.add_argument("--set", default="main", choices=["main", "holdout"],
                    help="main: 50문항 / holdout: 단순 조회 확인용 새 15문항 (questions_holdout.jsonl)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    a.out = a.out or str(HERE / ("questions.jsonl" if a.set == "main" else "questions_holdout.jsonl"))
    rows = build(Api(a.api), a.today, which=a.set)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts = {k: sum(r["type"] == k for r in rows) for k in ("lookup", "compare", "policy", "refuse")}
    print(f"{len(rows)}문항 {counts} → {a.out}")


if __name__ == "__main__":
    main()
