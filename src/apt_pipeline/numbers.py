"""답 문장에서 '값'으로 읽는 숫자를 꺼내는 규칙 (설계 문서 5-4).

'질문하기' 평가 채점(analysis/llm_eval/grade.py)과 대시보드 비서의 숫자 가드(dashboard/assistant.py)가
같은 규칙을 쓴다. 연도·월·날짜·백분위 지정값·창 길이(개월)·순위·대책 이름(12·16)·'N개 구'·'근거:' 뒤는 세지 않고,
억·만 단위는 만원으로 읽는다.
"""
import re

# 세지 않는 숫자 (순서대로 지운다)
EXCLUDE = [
    r"(?m)근거\s*[:：].*$",                                       # '근거:'부터 줄 끝까지 (도구 조건에 연도 등이 들어감, 같은 줄이어도)
    r"\d{4}-\d{1,2}(?:-\d{1,2})?",                               # 날짜·연월
    r"(?<![\d.,])(?:19|20)\d{2}\.\d{1,2}(?![\d.])",                 # 2024.10 같은 점 연월 (콤마 없는 1900~2099.x 값도 빠지는 건 감수)
    r"(?<!\d)(?:19|20)\d{2}(?=\s*[~–-]\s*(?:19|20)\d{2})",       # 2011~2026년의 앞 연도
    r"\d{4}\s*년(?:도)?",                                         # 연도
    r"\d{1,2}\s*[~–-]\s*\d{1,2}\s*월",                            # 1~10월
    r"\d{1,2}\s*월",                                              # 월
    r"\d\s*분기",
    r"\d+\s*개월",                                                # 창 길이
    r"\d+\s*번째", r"\d+\s*번(?=\W|$)",
    r"\d+\s*위(?=\W|$|[이의를은로입])",                           # 순위
    r"(?:상위|하위)\s*\d+(?:\.\d+)?\s*%",                          # 상위 5%, 상위 0.3%
    r"\d+(?:\.\d+)?\s*(?:백분위|분위)",
    r"(?i)(?<![a-z])p\s*\d+(?:\.\d+)?",                            # p50, p99.7
    r"\d{1,2}\s*[·.ㆍ]\s*\d{1,2}(?=\s*(?:대책|규제|부동산|가계|주택))",   # 12·16 대책
    r"\d+\s*개\s*(?:자치)?구",                                     # 25개 구
]
EXCLUDE = [re.compile(p) for p in EXCLUDE]
TOKEN = re.compile(
    r"(?P<eok>(?P<a>\d+(?:\.\d+)?)\s*억(?:\s*(?P<b>\d{1,3}(?:,\d{3})+|\d+)\s*만)?)"
    r"|(?P<man>(?P<c>\d+)\s*만\s*(?P<d>\d{1,3}(?:,\d{3})+|\d{1,4})(?=\s*만))"    # 1만 3,168만원 = 13,168만원
    r"|(?P<num>[-+−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)")


def decimals(s):
    return len(s.split(".")[1]) if "." in s else 0


def parse(text):
    """답 → [(값, 표시 자릿수 반올림 허용치)]. 억원은 만원으로 바꾼다."""
    for p in EXCLUDE:
        text = p.sub(" ", text)
    out = []
    for m in TOKEN.finditer(text):
        if m.group("eok"):
            a, b = m.group("a"), m.group("b")
            if b:
                out.append((float(a) * 10000 + float(b.replace(",", "")), 0.5))
            else:
                out.append((float(a) * 10000, 0.5 * 10 ** -decimals(a) * 10000))
        elif m.group("man"):
            out.append((float(m.group("c")) * 10000 + float(m.group("d").replace(",", "")), 0.5))
        else:
            s = m.group("num").replace(",", "").replace("−", "-")
            out.append((float(s), 0.5 * 10 ** -decimals(s)))
    return out


def extract_numbers(text):
    """답에서 값으로 읽는 숫자만 (연도·월·백분위 지정값 등은 뺌)."""
    return [x for x, _ in parse(text)]
