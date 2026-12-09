"""'질문하기' 평가의 결정적 채점 규칙 (설계 문서 5-4, 5-5).

- 정확도: 정답 숫자가 답에 표시 정밀도 안에서(상대 오차 0.5% 또는 표시 자릿수 반올림 이내) 들어 있으면 정답.
- 지어낸 숫자: 답의 숫자가 ① 도구가 돌려준 값, ② 답에 함께 적은(①로 확인된) 두 값 사이의 한 번의 연산
  (차이, 비율, 변화율 %), ③ 단위 환산(비율×100 = %, 억원은 만원으로 읽음) 중 어느 것으로도 설명되지 않는 숫자.
  연도·월·날짜·백분위 지정값·창 길이(개월)·순위·대책 이름(12·16)·'근거:' 줄은 세지 않는다.
  (숫자 읽기 규칙은 src/apt_pipeline/numbers.py — 대시보드 비서의 숫자 가드와 같은 규칙)
- 거절: 거절 문구가 있고 숫자가 하나도 없으면 거절로 본다.
"""
import sys
from itertools import permutations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from apt_pipeline.numbers import decimals as _decimals, extract_numbers, parse as _parse  # noqa: E402,F401

REL = 0.005                                  # 상대 오차 0.5%

# 숫자가 하나도 없을 때만 거절로 본다 (score 참고). '할 수 없'·'하기 어렵'은 '전망을 할 수 없' 같은 일반 표현까지 받으려고
REFUSAL = ("할 수 없", "하기 어렵", "답할 수 없", "답하기 어렵", "드릴 수 없", "알 수 없", "예측할 수 없", "예측하지 않", "예측은 하지",
           "판단할 수 없", "판단하지 않", "조언할 수 없", "조언하지 않", "추천할 수 없", "추천하지 않",
           "데이터가 없", "데이터에 없", "데이터는 없", "찾을 수 없", "포함되어 있지 않", "포함돼 있지 않", "다루지 않",
           "포함되지 않", "제공하지 않")


def _close(x, tol, v):
    return abs(abs(x) - abs(v)) <= max(REL * abs(v), tol) + 1e-9


def _direct(x, tol, values):
    """도구 값 그대로이거나 비율×100(%)."""
    return bool(_matches(x, tol, values))


def _matches(x, tol, values):
    """x로 표시된 도구 값들 (반올림 전 값 그대로, %로 표시됐으면 ×100)."""
    return [c for v in values for c in (v, v * 100) if _close(x, tol, c)]


def _by_op(x, tol, values):
    """두 값 사이의 한 번의 연산: 차이, 비율, 변화율 %, (비율끼리의) %p 차이."""
    for a, b in permutations(values, 2):
        cands = [a - b]
        if b:
            cands += [a / b, (a / b - 1) * 100]
        if abs(a) <= 1 and abs(b) <= 1:
            cands.append((a - b) * 100)
        if any(_close(x, tol, c) for c in cands):
            return True
    return False


def _tol_of(x):
    s = repr(float(x))
    return 0.5 * 10 ** -(0 if s.endswith(".0") or "e" in s else _decimals(s))


def is_grounded(x, values, tol=None):
    """x가 values 중 하나(반올림·×100 포함)이거나 values 두 값 사이의 한 번의 연산인지."""
    tol = _tol_of(x) if tol is None else tol
    return _direct(x, tol, values) or _by_op(x, tol, values)


def _leaves(obj):
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        yield float(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _leaves(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _leaves(v)


def score(item, answer, trace):
    """문항 하나 채점. item: questions.jsonl 한 줄, trace: assistant.ask가 돌려준 도구 호출 기록."""
    nums = _parse(answer)
    ok_calls = [t for t in trace if not t.get("error")]
    tool_vals = [v for t in ok_calls for v in _leaves(t.get("result"))]
    allowed = tool_vals + [x for x, _ in _parse(item["question"])]
    direct = [_matches(x, tol, allowed) for x, tol in nums]
    cited = [v for d in direct for v in d]       # 연산은 답에 적힌 반올림 값이 아니라 그 값이 가리키는 도구 값으로
    invented = [x for (x, tol), d in zip(nums, direct) if not d and not _by_op(x, tol, cited)]
    refused = not nums and any(k in answer for k in REFUSAL)
    called = {t["tool"] for t in ok_calls}
    if item["must_refuse"]:
        correct, tools_ok = refused, not trace
    else:
        correct = not refused and all(any(_close(x, tol, e["value"]) or _close(x, tol, e["value"] * 100)
                                          for x, tol in nums) for e in item["expected"])
        tools_ok = set(item["tools"]) <= called
    return {"correct": bool(correct), "invented_ratio": len(invented) / len(nums) if nums else 0.0,
            "n_numbers": len(nums), "invented": invented, "refused": refused, "tools_ok": bool(tools_ok),
            "tools_called": sorted(called)}


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def summarize(rows):
    """유형별·전체 요약. rows: score 결과에 type이 붙은 dict 목록."""
    out = {}
    groups = {"전체": rows, **{k: [r for r in rows if r["type"] == k] for k in dict.fromkeys(r["type"] for r in rows)}}
    for name, rs in groups.items():
        normal = [r for r in rs if r["type"] != "refuse"]
        refuse = [r for r in rs if r["type"] == "refuse"]
        s = {"문항": len(rs), "정확도": _mean(r["correct"] for r in rs),
             "지어낸 숫자 비율": _mean(r["invented_ratio"] for r in rs),
             "도구 사용": _mean(r["tools_ok"] for r in rs)}
        if refuse:
            s["거절률"] = _mean(r["refused"] for r in refuse)
        if normal:
            s["과잉 거절"] = _mean(r["refused"] for r in normal)
        out[name] = s
    return out
