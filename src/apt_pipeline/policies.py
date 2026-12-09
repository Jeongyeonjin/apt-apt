"""정책 목록과 정책 전후 비교 창.

※ 시행일은 2026-12-09 정부·서울시 발표와 당시 보도로 확인했다 (각 대책 위 주석).
   토허제 대상은 실제로는 동 안의 일부 구역(예: 압구정 아파트지구)이지만 법정동 단위로 근사한다.
   법정동 이름은 실거래가 API의 umdNm 표기(예: '성수동1가')와 정확히 같아야 대상으로 잡힌다.

- 대상(targets): () = 서울 전역. 원소는 구 코드('11680') 또는 (구 코드, 법정동) 튜플
- 창: 정책 시행 월은 전후가 섞이므로 제외. 이전 = 시행 월 직전 n개월, 이후 = 시행 월 다음 n개월
"""
from dataclasses import dataclass

import pandas as pd

from .jobs import month_add


@dataclass(frozen=True)
class Policy:
    id: str
    name: str
    date: str          # 'YYYY-MM-DD'
    kind: str          # '대출' | '토허제'
    targets: tuple = ()

    @property
    def ym(self):
        return self.date[:7]


POLICIES = [
    # 12·16 대책: 투기·투기과열지구 시가 15억 초과 아파트 구입용 주담대 금지, 12-17 시행
    # https://www.korea.kr/briefing/policyBriefingView.do?newsId=156366684
    Policy("loan_2019_12", "12·16 대책 (15억 초과 주담대 금지)", "2019-12-17", "대출"),
    # 6·17 관리방안의 잠실·삼성·청담·대치 토지거래허가구역, 06-23 발효
    # https://www.korea.kr/news/policyNewsView.do?newsId=148873757
    Policy("lhz_2020_06", "토허제 잠실·삼성·청담·대치", "2020-06-23", "토허제",
           (("11710", "잠실동"), ("11680", "삼성동"), ("11680", "청담동"), ("11680", "대치동"))),
    # 서울시 압구정·여의도·목동·성수 토지거래허가구역, 04-27 발효
    # https://news.seoul.go.kr/citybuild/archives/512421
    Policy("lhz_2021_04", "토허제 압구정·여의도·목동·성수", "2021-04-27", "토허제",
           (("11680", "압구정동"), ("11560", "여의도동"), ("11470", "목동"), ("11470", "신정동"),
            ("11200", "성수동1가"), ("11200", "성수동2가"))),
    # 서울시 강남·서초·송파·용산 아파트 토지거래허가구역 확대, 03-24 시행
    # https://www.seoul.go.kr/news/news_report.do?nttNo=443217
    Policy("lhz_2025_03", "토허제 강남·서초·송파·용산 전체", "2025-03-24", "토허제",
           ("11680", "11650", "11710", "11170")),
    # 6·27 가계부채 관리 강화 방안: 수도권·규제지역 주택구입 주담대 6억 한도, 06-28 시행 (금융위원회)
    # https://www.fsc.go.kr/edu/news/84845
    Policy("loan_2025_06", "6·27 대책 (주담대 6억 한도)", "2025-06-28", "대출"),
    # 10·15 주택시장 안정화 대책: 15억 초과 4억·25억 초과 2억 한도, LTV 40%, 10-16 시행
    # https://www.newsis.com/view/NISX20251015_0003363029
    Policy("loan_2025_10", "10·15 대책 (고가주택 대출 축소)", "2025-10-16", "대출"),
    # 같은 대책의 서울 전역 토지거래허가구역, 10-20 발효
    # https://www.newsis.com/view/NISX20251015_0003363957
    Policy("lhz_2025_10", "토허제 서울 전역", "2025-10-20", "토허제"),
]


def month_range(start, end):
    """'YYYY-MM' start~end (양끝 포함)."""
    out, m = [], start
    while m <= end:
        out.append(m)
        m = month_add(m, 1)
    return out


def windows(p, n):
    """(이전 n개월, 이후 n개월). 시행 월은 양쪽 모두에서 제외."""
    return (month_range(month_add(p.ym, -n), month_add(p.ym, -1)),
            month_range(month_add(p.ym, 1), month_add(p.ym, n)))


def effective_windows(p, n, available, balance=False):
    """windows()를 데이터가 있는 달(available)로 거른 (이전, 이후). 가운데 빠진 달도 뺀다.

    balance=True면 짧은 쪽 길이에 맞춰 긴 쪽을 시행 월에 가까운 달만 남긴다
    (창 길이가 다르면 단지 수·σ·지니가 정책과 무관하게 달라지므로).
    """
    have = set(available)
    before, after = windows(p, n)
    wb, wa = [m for m in before if m in have], [m for m in after if m in have]
    if balance:
        k = min(len(wb), len(wa))
        wb, wa = (wb[len(wb) - k:] if k else []), wa[:k]
    return wb, wa


def complete_months(available, current_ym):
    """진행 중인 달(current_ym 이후)은 거래가 다 들어오지 않았으므로 뺀다."""
    return [m for m in available if m < current_ym]


def by_month(lo, hi):
    """lo~hi 사이 정책을 시행 월별로 묶음 (같은 달 정책은 세로선 하나로 그리기 위해)."""
    out = {}
    for q in POLICIES:
        if lo <= q.ym <= hi:
            out.setdefault(q.ym, []).append(q)
    return out


def overlapping(p, n):
    """p의 전후 창 범위(시행 월 포함) 안에 시행되는 다른 정책."""
    lo, hi = month_add(p.ym, -n), month_add(p.ym, n)
    return [q for q in POLICIES if q.id != p.id and lo <= q.ym <= hi]


def in_target(df, p):
    """df(sgg_cd, umd_nm 열)의 각 행이 정책 대상 지역인지."""
    if not p.targets:
        return pd.Series(True, index=df.index)
    gu = {t for t in p.targets if isinstance(t, str)}
    dong = {tuple(t) for t in p.targets if not isinstance(t, str)}
    keys = list(zip(df["sgg_cd"].astype(str), df["umd_nm"]))
    return pd.Series([s in gu or (s, u) in dong for s, u in keys], index=df.index)


def unmatched_targets(df, p):
    """df(sgg_cd, umd_nm)에서 단지가 하나도 안 잡히는 대상 (법정동 표기 오류 확인용)."""
    gus = set(df["sgg_cd"].astype(str))
    pairs = set(zip(df["sgg_cd"].astype(str), df["umd_nm"]))
    return [t for t in p.targets if (t not in gus if isinstance(t, str) else tuple(t) not in pairs)]
