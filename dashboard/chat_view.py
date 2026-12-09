"""대시보드 '질문하기' 탭: 채팅 화면만 그리고, 답은 assistant(로컬 모델 또는 Claude)가 만든다."""
import json
import os
import time

import streamlit as st

import assistant
from apt_pipeline import service

API_BASE = os.getenv("APT_API_BASE", "http://api:8000")
HISTORY_TURNS = 6                  # 이어지는 질문에 넘기는 이전 질문·답 수 (입력 길이 상한)
# 단순 조회 · 비교 · 대책 시점 · 범위 밖 각 하나
EXAMPLES = [
    "2025년 강남구 아파트 평당가격 중앙값은?",
    "서울 상위 0.3% 지점은 2023년보다 2025년에 몇 % 올랐어?",
    "2025년 3월 토허제 확대 전후로 서울 가격 분포는 어떻게 달라졌어?",
    "내년에 서울 집값 오를까?",
]


def _md(text):
    """Streamlit 마크다운에서 '~'는 취소선, '$'는 수식이 되므로 글자 그대로 보이게."""
    return text.replace("~", r"\~").replace("$", r"\$")


def _args(args):
    return ", ".join(f"{k}={v}" for k, v in args.items()) or "-"


def _show_trace(trace):
    with st.expander(f"조회한 데이터 ({len(trace)}번)"):
        if not trace:
            st.caption("조회하지 않고 답했습니다.")
        for t in trace:
            st.markdown(_md(f"**{t['tool']}** ({_args(t['args'])})"))
            if t["error"]:
                st.warning(_md(f"실패: {t['error']}"))
            else:
                st.json(t["result"], expanded=False)


def _client():
    import anthropic
    return anthropic.Anthropic()          # ANTHROPIC_API_KEY 환경변수를 읽는다


def _ask(backend, q, history, on_step):
    latest = service.last_complete_month()
    if backend == "claude":
        return assistant.ask(q, history, _client(), API_BASE, latest, on_step=on_step)
    return assistant.ask_ollama(q, history, API_BASE, latest, on_step=on_step)


def _fail_hint(backend):
    if backend == "claude":
        return "Claude API 호출 실패. .env의 ANTHROPIC_API_KEY를 확인하세요."
    return ("로컬 모델 호출 실패. `docker compose --profile llm up -d`로 ollama가 떠 있는지, "
            f"`docker compose exec ollama ollama pull {assistant.OLLAMA_MODEL}`로 모델을 받았는지 확인하세요.")


def render():
    options = dict(assistant.backends())
    backend = next(iter(options))
    if len(options) > 1:
        backend = st.radio("답을 만들 모델", list(options), format_func=options.get, horizontal=True)
    st.caption("이 대시보드의 데이터(서울 아파트 단지별 평당가격, 2011년부터)만 조회해서 답합니다. "
               f"예측·투자 조언·대책의 인과 판단은 하지 않습니다. 답은 {options[backend]} 모델이 만들고, "
               "쓴 값은 답 아래 '조회한 데이터'에서 확인할 수 있습니다.")

    chat = st.session_state.setdefault("chat", [])
    box = st.container()                     # 대화 영역: 새 질문·답도 여기(예시 버튼·입력창 위)에 붙인다
    with box:
        for turn in chat:
            with st.chat_message("user"):
                st.markdown(_md(turn["q"]))
            with st.chat_message("assistant"):
                st.markdown(_md(turn["text"]))
                _show_trace(turn["trace"])

    cols = st.columns(len(EXAMPLES))
    clicked = None
    for i, (col, q) in enumerate(zip(cols, EXAMPLES)):
        if col.button(q, key=f"example_{i}", width="stretch"):
            clicked = q
    q = st.chat_input("질문을 입력하세요 (예: 2025년 강남구 중앙값은?)") or clicked
    if not q:
        return

    with box:
        with st.chat_message("user"):
            st.markdown(_md(q))
        with st.chat_message("assistant"):
            status = st.status("조회하는 중...", expanded=True)

            def on_step(t):
                status.write(_md(f"{t['tool']} ({_args(t['args'])}) → {'실패' if t['error'] else '완료'}"))

            history = []
            for turn in chat[-HISTORY_TURNS:]:
                history += [{"role": "user", "content": turn["q"]}, {"role": "assistant", "content": turn["text"]}]
            t0 = time.time()
            try:
                out = _ask(backend, q, history, on_step)
            except Exception as e:                       # 키 오류·모델 서버 꺼짐 등: 화면에 이유만 보여 준다
                status.update(label="답을 만들지 못했습니다", state="error")
                st.error(f"{_fail_hint(backend)} ({type(e).__name__})")
                return
            secs = time.time() - t0
            status.update(label=f"조회 {len(out['trace'])}번 · {secs:.0f}초", state="complete", expanded=False)
            st.markdown(_md(out["text"]))
            _show_trace(out["trace"])
            u = out["usage"]
            cache = f" (캐시 읽기 {u['cache_read_input_tokens']:,})" if backend == "claude" else ""
            st.caption(f"{options[backend]} · 토큰: 입력 {u['input_tokens']:,}{cache} · "
                       f"출력 {u['output_tokens']:,} · 요청 {u['requests']}번 · {secs:.0f}초")
    chat.append({"q": q, "text": out["text"], "trace": out["trace"]})
    print(json.dumps({"event": "chat", "backend": backend, "seconds": round(secs, 1), "usage": out["usage"],
                      "tools": [t["tool"] for t in out["trace"]]}),
          flush=True)                         # 컨테이너 로그로 사용량 확인용 (질문·답 내용은 남기지 않음)
