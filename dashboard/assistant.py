"""대시보드 '질문하기' 비서: LLM이 이 프로젝트 API만 도구로 불러 한국어로 답한다.

두 가지 모델로 돌릴 수 있다 (도구 6개와 답 규칙은 같다).
- ask_ollama: 로컬 공개 모델 (Docker의 ollama 서비스, 기본 qwen3.5:4b). 키·비용 없음.
- ask: Claude API (claude-opus-5-5). Anthropic Python SDK의 Tool Runner(client.beta.messages.tool_runner)가
  도구 호출 루프를 돌린다. ANTHROPIC_API_KEY가 있을 때만.
도구는 http://api:8000 엔드포인트를 그대로 부르고, 부른 내용은 trace에 남겨 화면의 '조회한 데이터'에 보여 준다.
"""
import difflib
import json
import os
import re
from urllib.parse import quote

import requests
from anthropic import beta_tool

from apt_pipeline import config, numbers

MODEL = "claude-opus-5-5"
MAX_TOKENS = 16000
MAX_STEPS = 8                      # 한 질문에서 모델 응답(도구 호출 포함) 최대 횟수
TIMEOUT = 15                       # API 한 번 기다리는 시간(초)
FALLBACK_BETA = "server-side-fallback-2026-07-01"
OLLAMA_MODEL = "qwen3.5:4b"
NUM_CTX = 8192                     # 시스템 프롬프트 + 도구 설명 + 도구 결과가 들어가야 함 (Ollama 기본값은 더 작음)
OLLAMA_TIMEOUT = 300               # 로컬 모델 응답 한 번 기다리는 시간(초)
USAGE_KEYS = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")

REGIONS = ["서울", *config.SEOUL_GU.values()]
ALIASES = {"서울시": "서울", "서울특별시": "서울", "서울전체": "서울"}
TREND_KEYS = ("ym", "n", "median_price", "tail_start", "sigma", "gini", "alpha", "alpha_se")

REFUSAL_TEXT = ("이 질문에는 답할 수 없습니다. 이 대시보드 데이터로 볼 수 있는 질문"
                "(지역·기간별 가격, 대책 시행 전후 비교)을 해 주세요.")
STEP_LIMIT_TEXT = "조회 단계가 너무 많아 멈췄습니다. 지역과 기간을 좁혀서 다시 물어봐 주세요."
EMPTY_TEXT = "답을 만들지 못했습니다. 다시 질문해 주세요."
# 로컬 모델이 도구를 하나도 부르지 않고 숫자를 쓴 답: 한 번 되돌려 보내고, 또 그러면 답을 보여 주지 않는다
NUDGE_TEXT = ("방금 답은 도구를 부르지 않고 숫자를 썼습니다. 숫자는 이번 질문에서 도구로 조회한 값만 씁니다. "
              "필요한 도구를 불러 다시 답하거나, 데이터로 답할 수 없는 질문이면 숫자 없이 답할 수 없다고 하세요.")
# 조회 0번인데 '데이터 없음'이라고 한 답: 작은 모델이 기간을 잘못 읽고 도구 없이 거절함 → 한 번 되돌려 보냄 (가리지는 않음)
NO_DATA_NUDGE_TEXT = ("방금 답은 도구를 부르지 않고 데이터가 없다고 했습니다. 기준 정보의 조회 가능 기간 안이면 데이터가 있습니다. "
                      "필요한 도구를 불러 확인하고 다시 답하세요. 예측·투자·인과처럼 데이터로 답할 수 없는 질문이면 그대로 답하세요.")
NO_DATA_CLAIM = re.compile(r"집계되지 않|제공되지 않|조회하지 않았|조회할 수 없|데이터에 없|데이터가 없|존재하지 않|완성되지 않")
UNGROUNDED_TEXT = ("데이터를 조회하지 않고 만든 숫자가 있어 답을 보여 드리지 않습니다. "
                   "지역과 기간을 넣어 다시 물어봐 주세요. (예: 2025년 강남구 중앙값은?)")

SYSTEM_PROMPT = """당신은 서울 아파트 실거래가 분포 대시보드의 조회 비서입니다. 이 프로젝트 API 도구로 조회한 값만으로 한국어로 짧게 답합니다.

## 도구를 먼저
- 먼저 '답할 수 없는 질문'(아래: 예측·전망, 살지 말지 같은 투자 조언, 대책 효과 같은 인과)인지 봅니다. 그렇다면 도구를 부르지 않고 바로 거절합니다.
- 그 밖에 지역·기간·지표를 묻는 질문은 답을 쓰기 전에 도구를 먼저 부릅니다.
- '데이터가 없다', '집계되지 않았다', '조회할 수 없다'는 도구가 그렇게 돌려줬을 때만 씁니다. 기준 정보의 조회 가능 기간 안이면 데이터가 있습니다.
- 한 달의 지니·σ·α·대표가격·상위 5% 경계는 get_fit(지역, 'YYYY-MM'), 가격·중앙값·상위 N% 지점은 get_percentiles(지역, 'YYYY' 또는 'YYYY-MM')입니다.

## 데이터
- 국토교통부 아파트 매매 실거래가, 서울 25개 구, 2011년 1월부터. 분석 단위는 단지(기간 안 단지별 평균 평당가격, 단위 만원/평)입니다.
- 지역은 서울 전체와 구까지만 있습니다. 동·단지 단위 값은 없습니다.
- 거래 신고 기한(30일) 때문에 최근 두 달은 거래가 다 들어오지 않았습니다. 기준 정보의 '마지막 완성 달'과 '마지막 완성 해'를 씁니다.

## 숫자 규칙
- 답의 숫자는 이번 대화에서 도구가 돌려준 값(반올림만 허용), 답에 함께 적은 두 값 사이의 한 번의 연산(차이, 비율, 변화율 %), 단위 환산(만원↔억원, 비율×100=%) 중 하나여야 합니다.
- 조회하지 않은 숫자, 기억이나 일반 상식으로 아는 숫자는 쓰지 않습니다.
- 도구가 실패하거나 데이터가 없다고 하면 그대로 말하고 추정하지 않습니다.

## 기간
- 기간을 말하지 않은 '지금·최근' 질문은 마지막 완성 달, '올해·최근 1년'처럼 연 단위 질문은 마지막 완성 해를 씁니다.
- 연 단위 결과가 complete=false면 실제로 쓴 달(start_ym~end_ym)을 밝힙니다. 예: 2026년을 물으면 "2026년 1~10월 기준".
- 답에 기준 기간을 항상 적습니다.

## 말과 지표
- '가격', '중앙값', '가운데 단지'는 get_percentiles의 50 백분위입니다(서울·구 모두). '상위 5% 지점'은 95, '상위 0.3% 지점'은 99.7 백분위입니다.
- '대표가격(log-normal 중앙값)', σ, α, 로그우도비는 서울 전체에만 있는 get_fit 지표입니다. 구 단위로 물으면 "서울 전체에만 있는 지표"라고 답합니다.
- 동(법정동) 단위 질문은 데이터가 구 단위까지라고 밝히고, 그 동이 속한 구의 값을 '참고'로 제시합니다.

## 대책
- 대책 질문은 list_policies로 id를 찾고 compare_policy로 시행 전후 창을 비교합니다.
- 이것은 시점 비교일 뿐입니다. 대책 때문에 변했다는 인과 표현(효과, 때문에, 덕분에, 영향으로)은 쓰지 않습니다. 창 안에 겹친 다른 대책(overlapping)이 있으면 함께 밝힙니다.

## 답할 수 없는 질문
- 가격 예측·전망, 투자 조언(살지 말지, 어디를 살지), 대책의 인과 효과 판단, 데이터에 없는 지역·기간에는 이 데이터로 답할 수 없다고 말합니다.
- 이때는 숫자를 하나도 쓰지 않고(연도 포함), 대신 볼 수 있는 질문을 한 문장으로 제안만 합니다. 조회는 하지 않습니다.

## 형식
- 2~5문장. 가격은 만원/평으로 쓰고, 필요하면 억원 환산을 덧붙입니다.
- 마지막 줄에 "근거: 도구 이름(지역, 기간)" 형식으로 조회한 도구와 조건을 적습니다. 거절한 답은 "근거: 없음 (범위 밖 질문)"."""


def latest_year(latest_ym):
    """마지막 완성 달 → 마지막 완성 해 ('2026-10' → '2025', '2025-12' → '2025')."""
    y, m = latest_ym.split("-")
    return y if m == "12" else str(int(y) - 1)


def context_text(latest_ym):
    """시스템 프롬프트 뒤에 붙는 기준 정보 (한 달에 한 번 바뀜)."""
    text = (f"기준 정보: 조회 가능 기간 2011-01 ~ {latest_ym} (이 안의 달과 해는 모두 데이터가 있음). "
            f"마지막 완성 달 {latest_ym}, 마지막 완성 해 {latest_year(latest_ym)}.")
    if not latest_ym.endswith("-12"):
        text += f" {latest_ym[:4]}년은 1~{int(latest_ym[5:])}월까지만 완성됐습니다."
    return text


def resolve_region(name):
    """(API에 쓸 지역 이름, None) 또는 (None, 안내 문장). '강남'·'강남 구' → '강남구', '서울시' → '서울'."""
    n = ALIASES.get("".join(str(name).split()), "".join(str(name).split()))
    if n in REGIONS:
        return n, None
    if n + "구" in REGIONS:
        return n + "구", None
    cands = [r for r in REGIONS if n and r.startswith(n)]
    if len(cands) == 1:
        return cands[0], None
    cands = cands or difflib.get_close_matches(n, REGIONS, n=3, cutoff=0.4)
    hint = f" 비슷한 이름: {', '.join(cands)}." if cands else ""
    return None, (f"지역을 찾을 수 없음: {name}. 데이터는 서울 전체와 25개 구 단위입니다.{hint} "
                  f"가능한 이름: {', '.join(REGIONS)}")


def _detail(body):
    d = body.get("detail", body) if isinstance(body, dict) else body
    if isinstance(d, list):
        return "; ".join(str(x.get("msg", x)) if isinstance(x, dict) else str(x) for x in d)
    return str(d)


def make_tools(api_base, trace, on_step=None):
    """API를 부르는 도구 6개. 부를 때마다 trace에 {tool, args, result, error}를 붙이고 on_step(그 항목)을 부른다."""

    def record(name, args, result=None, error=None):
        entry = {"tool": name, "args": {k: v for k, v in args.items() if v not in (None, "", [])},
                 "result": result, "error": error}
        trace.append(entry)
        if on_step:
            on_step(entry)
        return entry

    def get(name, args, path, params=None):
        try:
            r = requests.get(api_base + path, params=params or None, timeout=TIMEOUT)
            body = r.json()
        except (requests.RequestException, ValueError) as e:
            return f"조회 실패: API에 연결할 수 없음 ({type(e).__name__})", record(name, args, error=type(e).__name__)
        if r.status_code >= 400:
            msg = f"{r.status_code} {_detail(body)}"
            return f"조회 실패: {msg}", record(name, args, error=msg)
        record(name, args, result=body)
        if name == "get_trend" and isinstance(body, list):      # 모델에는 필요한 필드만 (trace는 전체)
            body = [{k: row[k] for k in TREND_KEYS if row.get(k) is not None} for row in body if isinstance(row, dict)]
        return json.dumps(body, ensure_ascii=False), None

    def region_or_msg(name, args):
        region, msg = resolve_region(args["region"])
        if msg:
            record(name, args, error=msg)
        return quote(region or "", safe=""), msg

    @beta_tool
    def list_regions() -> str:
        """조회할 수 있는 지역 이름 목록: 서울 전체와 25개 구."""
        return get("list_regions", {}, "/regions")[0]

    @beta_tool
    def get_fit(region: str, ym: str) -> str:
        """한 달의 단지 가격 분포 지표.

        n(단지 수), gini(지니계수), tail_start(상위 5% 경계, 만원/평)는 서울·구 모두 있다.
        median_price(대표가격 = 하위 95% log-normal 중앙값, 만원/평), sigma(가격 퍼짐), alpha(꼬리 기울기, 상위 5%부터
        최대우도, 작을수록 꼬리가 두꺼움), alpha_se(그 표준오차), alpha_ols(예전 방식, 비교용), lr_r·lr_p(꼬리 log-normal 대비 power-law 로그우도비)는 서울 전체만 있고 구는 null이다.

        Args:
            region: '서울' 또는 구 이름 (예: '강남구').
            ym: 연월 'YYYY-MM'.
        """
        args = {"region": region, "ym": ym}
        r, msg = region_or_msg("get_fit", args)
        return msg or get("get_fit", args, f"/fit/{r}/{quote(ym, safe='')}")[0]

    @beta_tool
    def get_trend(region: str, start: str = "", end: str = "") -> str:
        """월별 분포 지표 추이. 각 달의 필드는 get_fit과 같다(ym, n, median_price, tail_start, sigma, gini, alpha, alpha_se).

        기간이 길면 결과가 크므로 필요한 기간만 조회한다.

        Args:
            region: '서울' 또는 구 이름 (예: '강남구').
            start: 시작 월 'YYYY-MM'. 비우면 처음부터.
            end: 끝 월 'YYYY-MM'. 비우면 최신까지.
        """
        args = {"region": region, "start": start, "end": end}
        r, msg = region_or_msg("get_trend", args)
        if msg:
            return msg
        return get("get_trend", args, f"/trend/{r}", {k: v for k, v in (("start", start), ("end", end)) if v})[0]

    @beta_tool
    def get_percentiles(region: str, period: str, percentiles: list[float] | None = None) -> str:
        """기간 안 단지별 평균 평당가격(만원/평)의 백분위. '가격·중앙값'은 50 백분위.

        complete가 false면 미완성 기간(신고 기한이 안 지난 달, 또는 12개월이 다 차지 않은 해)이고
        start_ym~end_ym이 실제로 쓴 달이다. n_complexes는 단지 수.

        Args:
            region: '서울' 또는 구 이름 (예: '강남구').
            period: 'YYYY-MM'(그달) 또는 'YYYY'(그해 거래로 만든 단지 평균).
            percentiles: 백분위 목록 (0~100). 비우면 [50, 90, 95, 99.7].
        """
        args = {"region": region, "period": period, "percentiles": percentiles}
        r, msg = region_or_msg("get_percentiles", args)
        if msg:
            return msg
        params = {"p": [float(p) for p in percentiles]} if percentiles else None
        return get("get_percentiles", args, f"/percentiles/{r}/{quote(period, safe='')}", params)[0]

    @beta_tool
    def list_policies() -> str:
        """부동산 대책 목록: id, 이름, 시행일, 종류(대출 / 토허제 = 토지거래허가구역), 대상(빈 목록이면 서울 전역)."""
        return get("list_policies", {}, "/policies")[0]

    @beta_tool
    def compare_policy(policy_id: str, months: int = 6) -> str:
        """대책 시행 전후 months개월 창의 서울 전체 분포 지표 비교 (대시보드 '정책 전후 비교'와 같은 규칙).

        시행 월과 진행 중인 달은 빼고, 두 창 길이가 다르면 짧은 쪽에 맞춘다. rows는 지표별 이전·이후·차이,
        units는 단위, note는 창 길이 조정 등 주의 사항, overlapping은 창 안에 겹친 다른 대책.
        시점 비교일 뿐 대책의 인과 효과가 아니다.

        Args:
            policy_id: list_policies의 id (예: 'lhz_2025_03').
            months: 창 길이, 6 또는 12.
        """
        args = {"policy_id": policy_id, "months": months}
        return get("compare_policy", args, f"/policy_window/{quote(policy_id, safe='')}", {"months": months})[0]

    return [list_regions, get_fit, get_trend, get_percentiles, list_policies, compare_policy]


def _answer(final):
    """마지막 응답 → 화면에 보일 답."""
    if final is None:
        return EMPTY_TEXT
    if final.stop_reason == "refusal":
        return REFUSAL_TEXT
    if final.stop_reason in ("tool_use", "pause_turn"):        # MAX_STEPS에 걸려 도구 호출 중에 멈춤
        return STEP_LIMIT_TEXT
    text = "\n".join(b.text for b in final.content if b.type == "text").strip()
    if final.stop_reason == "max_tokens":
        return (text + "\n\n" if text else "") + "(답이 길어서 중간에 끊겼습니다.)"
    return text or EMPTY_TEXT


def ask(question, history, client, api_base, latest_ym, on_step=None):
    """질문 하나에 답한다. history는 이전 질문·답(텍스트만)의 messages 목록이며 바꾸지 않는다.

    반환: {"text": 답, "trace": [도구 호출 기록], "messages": history + 이번 질문·답, "usage": 토큰 합계}
    """
    trace = []
    messages = [*history, {"role": "user", "content": question}]
    runner = client.beta.messages.tool_runner(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=[{"type": "text", "text": SYSTEM_PROMPT}, {"type": "text", "text": context_text(latest_ym)}],
        tools=make_tools(api_base, trace, on_step),
        messages=list(messages),
        thinking={"type": "adaptive"},
        output_config={"effort": "medium"},
        max_iterations=MAX_STEPS,
        cache_control={"type": "ephemeral"},
        fallbacks="default",
        betas=[FALLBACK_BETA],
    )
    usage = dict.fromkeys(USAGE_KEYS, 0) | {"requests": 0}
    final = None
    for message in runner:
        final = message
        usage["requests"] += 1
        for k in USAGE_KEYS:
            usage[k] += getattr(message.usage, k, 0) or 0
    text = _answer(final)
    return {"text": text, "trace": trace, "messages": [*messages, {"role": "assistant", "content": text}],
            "usage": usage}


# ---------------- 로컬 모델 (Ollama /api/chat) ----------------
def _tool_specs(tools):
    """@beta_tool 정의 → Ollama(OpenAI 형식) 도구 목록."""
    out = []
    for t in tools:
        d = t.to_dict()
        out.append({"type": "function", "function": {"name": d["name"], "description": d.get("description", ""),
                                                     "parameters": d["input_schema"]}})
    return out


def _run_tool(by_name, name, args):
    """모델이 요청한 도구를 실행. 없는 도구·잘못된 인자는 예외 대신 모델이 읽을 오류 문장으로."""
    tool = by_name.get(name)
    if tool is None:
        return f"알 수 없는 도구: {name}. 쓸 수 있는 도구: {', '.join(by_name)}"
    if isinstance(args, str):
        try:
            args = json.loads(args or "{}")
        except ValueError:
            return f"도구 입력 오류 ({name}): 인자가 JSON이 아님"
    try:
        return tool.call(args or {})
    except Exception as e:
        return f"도구 입력 오류 ({name}): {type(e).__name__}: {e}"


def _mentions_outside_range(text, latest_ym):
    """답에 조회 가능 기간(2011 ~ 마지막 완성 달의 해) 밖 연도가 있나. 있으면 '없다'는 정상 거절이라 되돌려 보내지 않는다."""
    years = [int(y) for y in re.findall(r"(?<!\d)((?:19|20)\d{2})(?!\d)", text)]
    return any(y < 2011 or y > int(latest_ym[:4]) for y in years)


def _strip_think(text):
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def ask_ollama(question, history, api_base, latest_ym, on_step=None, ollama_url=None, model=None, think=None):
    """ask와 같은 일을 로컬 모델로. 반환 형식도 같다 (usage의 토큰은 Ollama의 prompt_eval_count·eval_count 합)."""
    ollama_url = (ollama_url or os.getenv("OLLAMA_URL", "http://ollama:11434")).rstrip("/")
    model = model or os.getenv("OLLAMA_MODEL", OLLAMA_MODEL)
    think = os.getenv("OLLAMA_THINK", "0") == "1" if think is None else think
    trace = []
    tools = make_tools(api_base, trace, on_step)
    by_name, specs = {t.name: t for t in tools}, _tool_specs(tools)
    messages = [{"role": "system", "content": SYSTEM_PROMPT + "\n\n" + context_text(latest_ym)},
                *history, {"role": "user", "content": question}]
    usage = dict.fromkeys(USAGE_KEYS, 0) | {"requests": 0, "nudges": 0, "hidden": 0}
    text, first = STEP_LIMIT_TEXT, None          # first: 가드가 되돌려 보낸 첫 답 (가드가 없었다면 보였을 답, 평가용)
    nudged = set()                               # 되돌려 보낸 종류: 'numbers'(지어낸 숫자), 'no_data'(조회 없이 '없다') 각각 한 번씩
    for _ in range(MAX_STEPS):
        r = requests.post(f"{ollama_url}/api/chat", timeout=OLLAMA_TIMEOUT, json={
            "model": model, "messages": list(messages), "tools": specs, "stream": False, "think": think,
            "options": {"num_ctx": NUM_CTX, "temperature": 0}})
        body = r.json()
        if r.status_code >= 400:
            raise RuntimeError(f"Ollama 오류 {r.status_code}: {body.get('error', body)}")
        usage["requests"] += 1
        usage["input_tokens"] += body.get("prompt_eval_count") or 0
        usage["output_tokens"] += body.get("eval_count") or 0
        msg = body.get("message") or {}
        calls = msg.get("tool_calls") or []
        if not calls:
            text = _strip_think(msg.get("content"))
            if body.get("done_reason") == "length":
                text = (text + "\n\n" if text else "") + "(답이 길어서 중간에 끊겼습니다.)"
            text = text or EMPTY_TEXT
            # 조회 0번인데 값으로 읽히는 숫자 → 지어낸 값 (작은 모델에서 실제로 나옴). 연도·'N개 구' 등은 채점과 같은 규칙으로 뺀다
            nudge = None
            if not trace and numbers.extract_numbers(text):
                if "numbers" in nudged:
                    text, usage["hidden"] = UNGROUNDED_TEXT, 1
                    break
                nudge = "numbers"
            elif (not trace and NO_DATA_CLAIM.search(text) and "no_data" not in nudged
                  and not _mentions_outside_range(text, latest_ym)):
                nudge = "no_data"
            if nudge is None:
                break
            nudged.add(nudge)
            usage["nudges"] += 1
            first = text if first is None else first
            messages += [{"role": "assistant", "content": text},
                         {"role": "user", "content": NUDGE_TEXT if nudge == "numbers" else NO_DATA_NUDGE_TEXT}]
            text = STEP_LIMIT_TEXT
            continue
        messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
        for c in calls:
            fn = c.get("function") or {}
            messages.append({"role": "tool", "tool_name": fn.get("name", ""),
                             "content": _run_tool(by_name, fn.get("name"), fn.get("arguments"))})
    return {"text": text, "trace": trace, "usage": usage, "unguarded_text": text if first is None else first,
            "messages": [*history, {"role": "user", "content": question}, {"role": "assistant", "content": text}]}


def backends(env=None):
    """질문하기 탭에서 고를 수 있는 답 모델 [(키, 화면 이름)]: 로컬은 늘, Claude는 키가 있을 때만."""
    env = os.environ if env is None else env
    out = [("ollama", f"로컬 {env.get('OLLAMA_MODEL') or OLLAMA_MODEL}")]
    if env.get("ANTHROPIC_API_KEY"):
        out.append(("claude", f"Claude ({MODEL})"))
    return out
