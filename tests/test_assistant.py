"""대시보드 비서: 도구(HTTP)와 대화 루프. 실제 Claude API는 부르지 않는다 (가짜 클라이언트)."""
import json
import os
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("anthropic")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "dashboard"))
import assistant  # noqa: E402


class FakeResponse:
    def __init__(self, status, body):
        self.status_code, self._body = status, body

    def json(self):
        return self._body


def _tool(tools, name):
    return next(t for t in tools if t.name == name)


def _fake_get(calls, status=200, body=None):
    def get(url, params=None, timeout=None):
        calls.append((url, params))
        return FakeResponse(status, body if body is not None else {"ok": 1})
    return get


def test_tool_records_trace_and_returns_json(monkeypatch):
    calls, trace, steps = [], [], []
    monkeypatch.setattr(assistant.requests, "get", _fake_get(calls, body={"percentiles": {"50": 3420.9}}))
    tools = assistant.make_tools("http://api", trace, on_step=steps.append)
    out = _tool(tools, "get_percentiles").call({"region": "강남구", "period": "2025", "percentiles": [50]})
    assert json.loads(out) == {"percentiles": {"50": 3420.9}}
    assert calls[0][0] == "http://api/percentiles/%EA%B0%95%EB%82%A8%EA%B5%AC/2025"
    assert calls[0][1] == {"p": [50.0]}
    assert trace == [{"tool": "get_percentiles", "args": {"region": "강남구", "period": "2025", "percentiles": [50]},
                      "result": {"percentiles": {"50": 3420.9}}, "error": None}]
    assert steps == trace
    assert {t.name for t in tools} == {"list_regions", "get_fit", "get_trend", "get_percentiles",
                                       "list_policies", "compare_policy"}


def test_tool_http_error_returns_message(monkeypatch):   # Review Focus 1
    trace = []

    def down(url, params=None, timeout=None):
        raise assistant.requests.ConnectionError("refused")
    monkeypatch.setattr(assistant.requests, "get", down)
    out = _tool(assistant.make_tools("http://api", trace), "list_policies").call({})
    assert out.startswith("조회 실패") and trace[0]["error"] and trace[0]["result"] is None
    monkeypatch.setattr(assistant.requests, "get",
                        _fake_get([], status=404, body={"detail": "서울 전체 2010 거래 없음 (데이터 기간 2011-01~2026-11)"}))
    out = _tool(assistant.make_tools("http://api", []), "get_percentiles").call({"region": "서울", "period": "2010"})
    assert out.startswith("조회 실패") and "2011-01~2026-11" in out


def test_region_name_suggestion(monkeypatch):              # Review Focus 3
    calls = []
    monkeypatch.setattr(assistant.requests, "get", _fake_get(calls))
    tools = assistant.make_tools("http://api", [])
    _tool(tools, "get_fit").call({"region": "강남", "ym": "2025-01"})          # 하나로 정해지면 고쳐서 부름
    _tool(tools, "get_fit").call({"region": "서울시", "ym": "2025-01"})
    _tool(tools, "get_trend").call({"region": "강남 구"})
    assert [c[0].split("/")[4] for c in calls] == ["%EA%B0%95%EB%82%A8%EA%B5%AC", "%EC%84%9C%EC%9A%B8",
                                                     "%EA%B0%95%EB%82%A8%EA%B5%AC"]
    out = _tool(tools, "get_fit").call({"region": "강", "ym": "2025-01"})      # 여러 후보면 부르지 않고 안내
    assert len(calls) == 3 and "강남구" in out and "강동구" in out
    out = _tool(tools, "get_percentiles").call({"region": "판교", "period": "2025"})
    assert len(calls) == 3 and "서울" in out


def test_system_prompt_has_rules():
    for kw in ("예측", "투자", "인과", "근거", "만원", "서울 전체에만", "1~10월"):
        assert kw in assistant.SYSTEM_PROMPT


def test_latest_year():
    assert assistant.latest_year("2026-10") == "2025" and assistant.latest_year("2025-12") == "2025"


def _msg(stop, text="", usage=(10, 5)):
    return SimpleNamespace(stop_reason=stop, content=[SimpleNamespace(type="text", text=text)] if text else [],
                           usage=SimpleNamespace(input_tokens=usage[0], output_tokens=usage[1],
                                                 cache_read_input_tokens=0, cache_creation_input_tokens=0))


class FakeClient:
    """client.beta.messages.tool_runner(**kw)를 흉내 낸다. 첫 응답 뒤 도구 하나를 부르고, 둘째 응답으로 끝난다."""
    def __init__(self, final, tool_args=None):
        self.kw, self.final, self.tool_args = None, final, tool_args
        self.beta = SimpleNamespace(messages=SimpleNamespace(tool_runner=self._runner))

    def _runner(self, **kw):
        self.kw = kw
        tools, final, args = kw["tools"], self.final, self.tool_args

        def run():
            yield _msg("tool_use")
            if args:
                _tool(tools, args[0]).call(args[1])
            yield final
        return run()


def test_ask_runs_runner_and_collects_answer(monkeypatch):
    monkeypatch.setattr(assistant.requests, "get", _fake_get([], body=[{"id": "loan_2025_06"}]))
    client = FakeClient(_msg("end_turn", "답입니다.\n근거: list_policies"), ("list_policies", {}))
    history = [{"role": "user", "content": "이전 질문"}, {"role": "assistant", "content": "이전 답"}]
    out = assistant.ask("대책 목록 알려줘", history, client, "http://api", "2026-10")
    kw = client.kw
    assert kw["model"] == "claude-opus-5-5" and kw["thinking"] == {"type": "adaptive"}
    assert kw["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in kw["betas"]
    assert kw["max_iterations"] == assistant.MAX_STEPS and kw["cache_control"] == {"type": "ephemeral"}
    assert kw["system"][0]["text"] == assistant.SYSTEM_PROMPT and "2026-10" in kw["system"][1]["text"]
    assert "2025" in kw["system"][1]["text"]
    assert kw["messages"] == history + [{"role": "user", "content": "대책 목록 알려줘"}]
    assert out["text"] == "답입니다.\n근거: list_policies" and out["trace"][0]["tool"] == "list_policies"
    assert out["messages"][-1] == {"role": "assistant", "content": out["text"]} and len(out["messages"]) == 4
    assert out["usage"] == {"input_tokens": 20, "output_tokens": 10, "cache_read_input_tokens": 0,
                            "cache_creation_input_tokens": 0, "requests": 2}
    assert history == [{"role": "user", "content": "이전 질문"}, {"role": "assistant", "content": "이전 답"}]


def test_ask_refusal_and_step_limit():
    out = assistant.ask("q", [], FakeClient(_msg("refusal", "부분 답")), "http://api", "2026-10")
    assert out["text"] == assistant.REFUSAL_TEXT
    out = assistant.ask("q", [], FakeClient(_msg("tool_use")), "http://api", "2026-10")
    assert out["text"] == assistant.STEP_LIMIT_TEXT
    out = assistant.ask("q", [], FakeClient(_msg("max_tokens", "잘린 답")), "http://api", "2026-10")
    assert out["text"].startswith("잘린 답") and "길어서" in out["text"]


# ---------------- 로컬 모델 (Ollama /api/chat) ----------------
class FakePost:
    """requests.post 대신: 정해 둔 응답을 차례로 돌려주고 받은 요청을 기록한다."""
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def __call__(self, url, json=None, timeout=None):
        self.calls.append((url, json))
        return FakeResponse(200, self.replies.pop(0) if self.replies else self.last)

    @property
    def last(self):
        return {"message": {"role": "assistant", "content": "",
                            "tool_calls": [{"function": {"name": "list_policies", "arguments": {}}}]},
                "done_reason": "stop", "prompt_eval_count": 1, "eval_count": 1}


def _reply(content="", calls=(), done="stop", tokens=(100, 20)):
    msg = {"role": "assistant", "content": content}
    if calls:
        msg["tool_calls"] = [{"function": {"name": n, "arguments": a}} for n, a in calls]
    return {"message": msg, "done_reason": done, "prompt_eval_count": tokens[0], "eval_count": tokens[1]}


def test_ollama_tool_loop(monkeypatch):
    monkeypatch.setattr(assistant.requests, "get", _fake_get([], body=[{"id": "loan_2025_06"}]))
    post = FakePost([_reply(calls=[("list_policies", {})]), _reply("대책은 7개입니다.\n근거: list_policies")])
    monkeypatch.setattr(assistant.requests, "post", post)
    history = [{"role": "user", "content": "이전 질문"}, {"role": "assistant", "content": "이전 답"}]
    out = assistant.ask_ollama("대책 목록", history, "http://api", "2026-10",
                               ollama_url="http://ollama:11434", model="qwen3.5:4b")
    url, body = post.calls[0]
    assert url == "http://ollama:11434/api/chat" and body["model"] == "qwen3.5:4b" and body["stream"] is False
    assert body["options"]["num_ctx"] >= 8192 and body["options"]["temperature"] == 0
    assert {t["function"]["name"] for t in body["tools"]} == {"list_regions", "get_fit", "get_trend",
                                                             "get_percentiles", "list_policies", "compare_policy"}
    assert body["tools"][1]["function"]["parameters"]["required"] == ["region", "ym"]
    assert body["messages"][0]["role"] == "system" and assistant.SYSTEM_PROMPT in body["messages"][0]["content"]
    assert "2026-10" in body["messages"][0]["content"]
    assert body["messages"][1:] == history + [{"role": "user", "content": "대책 목록"}]
    second = post.calls[1][1]["messages"]
    assert second[-2]["tool_calls"][0]["function"]["name"] == "list_policies"
    assert second[-1]["role"] == "tool" and second[-1]["tool_name"] == "list_policies"
    assert "loan_2025_06" in second[-1]["content"]
    assert out["text"] == "대책은 7개입니다.\n근거: list_policies" and out["trace"][0]["tool"] == "list_policies"
    assert out["usage"]["requests"] == 2 and out["usage"]["input_tokens"] == 200 and out["usage"]["output_tokens"] == 40
    assert out["messages"][-1] == {"role": "assistant", "content": out["text"]}


def test_ollama_bad_calls_do_not_crash(monkeypatch):
    calls = []
    monkeypatch.setattr(assistant.requests, "get", _fake_get(calls))
    post = FakePost([_reply(calls=[("nope", {}), ("get_fit", {"region": "서울"}), ("get_fit", '{"region": "서울", "ym": "2025-01"}')]),
                     _reply("<think>생각</think>답")])
    monkeypatch.setattr(assistant.requests, "post", post)
    out = assistant.ask_ollama("q", [], "http://api", "2026-10", ollama_url="http://o", model="m")
    tool_msgs = [m for m in post.calls[1][1]["messages"] if m["role"] == "tool"]
    assert len(tool_msgs) == 3
    assert "알 수 없는 도구" in tool_msgs[0]["content"] and "입력 오류" in tool_msgs[1]["content"]
    assert len(calls) == 1                                   # 문자열 JSON 인자도 받아서 한 번은 실제로 부름
    assert out["text"] == "답"


def test_ollama_step_limit_and_truncation(monkeypatch):
    monkeypatch.setattr(assistant.requests, "get", _fake_get([]))
    post = FakePost([])
    monkeypatch.setattr(assistant.requests, "post", post)
    out = assistant.ask_ollama("q", [], "http://api", "2026-10", ollama_url="http://o", model="m")
    assert out["text"] == assistant.STEP_LIMIT_TEXT and len(post.calls) == assistant.MAX_STEPS
    monkeypatch.setattr(assistant.requests, "post", FakePost([_reply("잘린 답", done="length")]))
    out = assistant.ask_ollama("q", [], "http://api", "2026-10", ollama_url="http://o", model="m")
    assert out["text"].startswith("잘린 답") and "길어서" in out["text"]


def test_backends_local_always_claude_only_with_key():
    assert assistant.backends({}) == [("ollama", "로컬 qwen3.5:4b")]
    assert assistant.backends({"OLLAMA_MODEL": "qwen3:8b"})[0] == ("ollama", "로컬 qwen3:8b")
    both = assistant.backends({"ANTHROPIC_API_KEY": "x"})
    assert [k for k, _ in both] == ["ollama", "claude"] and "claude-opus-5-5" in both[1][1]


# ---- 도구 없이 숫자를 쓴 답 막기 (대시보드에서 이어지는 질문 때 실제로 나옴: 조회 0번인데 '근거: get_percentiles(...)') ----
def test_ollama_nudges_numbers_without_tools(monkeypatch):
    monkeypatch.setattr(assistant.requests, "get", _fake_get([], body=[{"id": "loan_2025_06"}]))
    post = FakePost([_reply("값은 14,870 만원입니다.\n근거: get_percentiles(서울, 2023)"),
                     _reply(calls=[("list_policies", {})]), _reply("조회한 값 7,683 만원입니다.")])
    monkeypatch.setattr(assistant.requests, "post", post)
    out = assistant.ask_ollama("q", [], "http://api", "2026-10", ollama_url="http://o", model="m")
    second = post.calls[1][1]["messages"]
    assert second[-2] == {"role": "assistant", "content": "값은 14,870 만원입니다.\n근거: get_percentiles(서울, 2023)"}
    assert second[-1] == {"role": "user", "content": assistant.NUDGE_TEXT}
    assert out["text"] == "조회한 값 7,683 만원입니다." and out["usage"]["nudges"] == 1
    assert out["messages"][-1]["content"] == out["text"]          # 다음 질문의 맥락에는 막은 답이 안 들어감
    assert out["unguarded_text"] == "값은 14,870 만원입니다.\n근거: get_percentiles(서울, 2023)"   # 가드가 없었다면 보였을 답


def test_ollama_hides_second_ungrounded_answer(monkeypatch):
    monkeypatch.setattr(assistant.requests, "post", FakePost([_reply("약 1억 원입니다."), _reply("약 2억 원입니다.")]))
    out = assistant.ask_ollama("q", [], "http://api", "2026-10", ollama_url="http://o", model="m")
    assert out["text"] == assistant.UNGROUNDED_TEXT and out["usage"]["nudges"] == 1 and out["usage"]["hidden"] == 1


def test_ollama_refusal_without_numbers_not_nudged(monkeypatch):
    post = FakePost([_reply("이 데이터로는 예측할 수 없습니다.\n근거: 없음 (범위 밖 질문)")])
    monkeypatch.setattr(assistant.requests, "post", post)
    out = assistant.ask_ollama("q", [], "http://api", "2026-10", ollama_url="http://o", model="m")
    assert len(post.calls) == 1 and out["usage"]["nudges"] == 0 and out["text"].startswith("이 데이터로는")
    assert out["unguarded_text"] == out["text"]


def test_ollama_refusal_with_years_not_nudged(monkeypatch):
    # 가드 첫 버전은 숫자 글자만 보고 막아서, 연도·'25개 구'를 적은 정상 거절까지 가렸다 (평가 R04·R07·R08)
    for ans in ("이 데이터로 2027 년 서울 아파트 평당 가격 중앙값을 예측할 수 없습니다.",
                "데이터는 서울 전체와 25개 구만 제공되며, 부산 해운대구는 포함되지 않습니다.",
                "2010 년 데이터는 조회할 수 없습니다. 이 데이터의 시작 월은 2011 년 1 월입니다."):
        post = FakePost([_reply(ans)])
        monkeypatch.setattr(assistant.requests, "post", post)
        out = assistant.ask_ollama("q", [], "http://api", "2026-10", ollama_url="http://o", model="m")
        assert len(post.calls) == 1 and out["text"] == ans and out["usage"]["nudges"] == 0


def test_context_text_states_available_range():
    # 작은 모델이 '마지막 완성 해 2025'를 보고 2024년 12월도 아직 없다고 거절함 → 조회 가능한 범위를 그대로 적어 줌
    assert "2011-01 ~ 2026-10" in assistant.context_text("2026-10")
    assert "2011-01 ~ 2025-12" in assistant.context_text("2025-12")


def test_ollama_nudges_no_data_claim_without_tools(monkeypatch):
    monkeypatch.setattr(assistant.requests, "get", _fake_get([], body=[{"id": "loan_2025_06"}]))
    post = FakePost([_reply("2024년 12월 σ는 아직 집계되지 않았습니다.\n근거: 없음"),
                     _reply(calls=[("list_policies", {})]), _reply("조회한 값입니다.")])
    monkeypatch.setattr(assistant.requests, "post", post)
    out = assistant.ask_ollama("q", [], "http://api", "2026-10", ollama_url="http://o", model="m")
    assert post.calls[1][1]["messages"][-1] == {"role": "user", "content": assistant.NO_DATA_NUDGE_TEXT}
    assert out["text"] == "조회한 값입니다." and out["usage"]["nudges"] == 1 and out["usage"]["hidden"] == 0


def test_ollama_number_then_no_data_claim_gets_both_nudges(monkeypatch):
    monkeypatch.setattr(assistant.requests, "get", _fake_get([], body=[{"id": "loan_2025_06"}]))
    post = FakePost([_reply("약 1억 원입니다."), _reply("조회하지 않았습니다."),
                     _reply(calls=[("list_policies", {})]), _reply("조회한 값입니다.")])
    monkeypatch.setattr(assistant.requests, "post", post)
    out = assistant.ask_ollama("q", [], "http://api", "2026-10", ollama_url="http://o", model="m")
    assert out["text"] == "조회한 값입니다." and out["usage"]["nudges"] == 2
    assert out["unguarded_text"] == "약 1억 원입니다."


def test_ollama_repeated_no_data_claim_is_shown(monkeypatch):
    # 숫자를 지어낸 게 아니라서 가리지는 않음 (두 번째도 '없다'면 그대로 보여 줌)
    post = FakePost([_reply("집계되지 않았습니다."), _reply("데이터가 없습니다.")])
    monkeypatch.setattr(assistant.requests, "post", post)
    out = assistant.ask_ollama("q", [], "http://api", "2026-10", ollama_url="http://o", model="m")
    assert out["text"] == "데이터가 없습니다." and out["usage"]["nudges"] == 1 and out["usage"]["hidden"] == 0


def test_system_prompt_says_call_tools_first():
    assert "도구를 먼저" in assistant.SYSTEM_PROMPT


def test_system_prompt_checks_refusal_before_tools():
    # '도구 먼저'를 넣었더니 '지금 강남구 사도 될까?'(R02)까지 도구를 불러 답함 → 거절 판단을 도구보다 앞에
    p = assistant.SYSTEM_PROMPT
    assert "살지 말지" in p[:p.index("도구를 먼저 부릅니다")]
