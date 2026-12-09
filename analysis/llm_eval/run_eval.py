"""'질문하기' 평가 실행: 질문마다 비서(dashboard/assistant)를 돌리고 grade.py로 채점한다.

기본은 로컬 모델(Docker의 ollama 서비스, qwen3.5:4b)이라 비용이 없다. Docker의 api·ollama 컨테이너가 떠 있어야 한다.
--backend claude는 실제 Claude API(claude-opus-5-5)를 부르므로 비용이 든다. 먼저 몇 문항으로 질문당 비용을 재고 돌린다.
Claude 자격 증명: ANTHROPIC_API_KEY 환경변수 → 없으면 프로젝트 .env → 없으면 `ant auth login`.

    python analysis/llm_eval/run_eval.py --only L01,C01,P01,R01 --out analysis/llm_eval/results/probe
    python analysis/llm_eval/run_eval.py --runs 3              # 50문항 전체를 로컬로 3번 → results/qwen3.5-4b/run1~3, summary.md
    python analysis/llm_eval/run_eval.py --backend claude      # 같은 50문항을 Claude로 → results/claude

이미 답한 문항(answers.jsonl에 있는 id)은 건너뛰므로 중간에 멈춰도 이어서 돌릴 수 있다.
"""
import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "src"), str(ROOT / "dashboard")]
from grade import score, summarize  # noqa: E402

# claude-opus-5-5 가격 ($ / 100만 토큰). 캐시 읽기 = 입력의 0.1배, 캐시 쓰기(5분) = 1.25배
PRICE = {"input_tokens": 4.0, "output_tokens": 20.0, "cache_read_input_tokens": 0.4,
         "cache_creation_input_tokens": 5.0}
FIELDS = ["id", "type", "correct", "invented_ratio", "n_numbers", "invented", "refused", "tools_ok",
          "tools_called", "nudges", "hidden", "cost_usd", "input_tokens", "output_tokens", "seconds", "error"]


def order_for_run(items, k):
    """k번째 실행의 문항 순서. 1번째는 원래 순서, 그다음은 k를 씨앗으로 섞는다 (재현 가능).

    순서가 답에 영향을 주는지까지 보려고 섞는다. qwen3.5:4b로는 섞어도 답이 글자까지 같았다 (2026-12-10).
    """
    items = list(items)
    if k > 1:
        random.Random(k).shuffle(items)
    return items


def load_env_key(path=ROOT / ".env"):
    """ANTHROPIC_API_KEY가 환경에 없으면 프로젝트 .env(대시보드 컨테이너와 같은 파일)에서 읽는다. 값은 출력하지 않는다."""
    if os.getenv("ANTHROPIC_API_KEY") or not Path(path).exists():
        return
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        k, _, v = line.partition("=")
        if k.strip() == "ANTHROPIC_API_KEY" and v.strip():
            os.environ["ANTHROPIC_API_KEY"] = v.strip()


def cost(usage, price=PRICE):
    return sum(usage.get(k, 0) * p for k, p in price.items()) / 1e6


def _load(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run(items, ask_fn, out_dir, price=PRICE, label="claude-opus-5-5"):
    """items마다 ask_fn(질문) → {"text","trace","usage"}를 answers.jsonl에 쌓고, 전체를 채점해 scores.csv·summary.md를 쓴다.

    price: $/100만 토큰 표 (로컬 모델이면 None → 비용 0). label: 요약에 적을 모델 이름.
    """
    price_of = (lambda u: cost(u, price)) if price else (lambda u: 0.0)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    answers_path = out_dir / "answers.jsonl"
    done = {a["id"] for a in _load(answers_path)}
    for it in items:
        if it["id"] in done:
            continue
        t0, error = time.time(), None
        try:
            out = ask_fn(it["question"])
        except Exception as e:                       # 한 문항 실패는 기록하고 다음으로 (인증 오류는 main에서 멈춤)
            if type(e).__name__ in ("AuthenticationError", "PermissionDeniedError"):
                raise
            out, error = {"text": "", "trace": [], "usage": {}}, f"{type(e).__name__}: {e}"
        rec = {"id": it["id"], "question": it["question"], "answer": out["text"], "trace": out["trace"],
               "usage": out["usage"], "unguarded": out.get("unguarded_text"),
               "seconds": round(time.time() - t0, 1), "error": error}
        with open(answers_path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"{it['id']} {rec['seconds']}s ${price_of(rec['usage']):.4f} {'오류 ' + error if error else ''}", flush=True)

    by_id = {it["id"]: it for it in items}
    rows = []
    for a in _load(answers_path):
        it = by_id.get(a["id"])
        if it is None:
            continue
        s = score(it, a["answer"], a["trace"])
        # 가드가 되돌려 보낸 문항은 그 첫 답(그때까지 도구 0번)도 채점 → 같은 실행 안에서 가드 있음/없음 비교
        u = score(it, a["unguarded"], []) if a.get("unguarded") is not None and a["usage"].get("nudges") else s
        rows.append({"id": a["id"], "type": it["type"], **s, **{f"u_{k}": v for k, v in u.items()}, "cost_usd": round(price_of(a["usage"]), 5),
                     "input_tokens": a["usage"].get("input_tokens", 0),
                     "output_tokens": a["usage"].get("output_tokens", 0),
                     "nudges": a["usage"].get("nudges", 0), "hidden": a["usage"].get("hidden", 0),
                     "seconds": a["seconds"], "error": a["error"], "question": it["question"],
                     "answer": a["answer"], "expected": it["expected"]})
    with open(out_dir / "scores.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(out_dir / "summary.md", "w", encoding="utf-8", newline="\n") as f:
        f.write(_summary_md(rows, price, label))
    return rows


def _pct(v):
    return "-" if v is None else f"{v:.0%}"


def _summary_md(rows, price=PRICE, label="claude-opus-5-5"):
    s = summarize(rows)
    cols = ["문항", "정확도", "지어낸 숫자 비율", "거절률", "과잉 거절", "도구 사용"]
    lines = [f"# 질문하기 평가 결과 — {label}", "",
             "| 유형 | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for name, v in s.items():
        lines.append(f"| {name} | " + " | ".join(str(v[c]) if c == "문항" else _pct(v.get(c)) for c in cols) + " |")
    n = max(len(rows), 1)
    total = sum(r["cost_usd"] for r in rows)
    secs = [r["seconds"] for r in rows]
    tok_in = sum(r.get("input_tokens", 0) for r in rows) / n
    tok_out = sum(r.get("output_tokens", 0) for r in rows) / n
    lines.append("")
    if price:
        lines.append(f"- 비용: 합계 ${total:.3f}, 문항당 평균 ${total / n:.4f} ({label} 가격으로 계산한 추정치)")
    else:
        lines.append("- 비용: 로컬 모델이라 API 비용 없음 (전기료 제외)")
    lines += [f"- 토큰: 문항당 평균 입력 {tok_in:,.0f} · 출력 {tok_out:,.0f}",
              f"- 시간: 문항당 평균 {sum(secs) / n:.1f}초"]
    nudged = sum(1 for r in rows if r.get("nudges"))
    if nudged:
        hidden = sum(1 for r in rows if r.get("hidden"))
        lines.append(f"- 숫자 가드: 도구 없이 숫자를 써서 한 번 되돌려 보낸 문항 {nudged}개, "
                     f"그래도 숫자를 써서 답을 가린 문항 {hidden}개")
    lines.append("")
    wrong = [r for r in rows if not r["correct"] or r["invented"] or not r["tools_ok"] or r["error"]]
    if wrong:
        lines += ["## 틀렸거나 지어낸 숫자가 있는 문항", ""]
        for r in wrong:
            exp = ", ".join(f"{e['label']} {e['value']}" for e in r["expected"]) or "거절해야 함"
            first = r["answer"].strip().splitlines()[0] if r["answer"].strip() else "(답 없음)"
            lines.append(f"- **{r['id']}** {r['question']} — 정답: {exp} / 답 첫 줄: {first}"
                         + (f" / 지어낸 숫자: {r['invented']}" if r["invented"] else "")
                         + ("" if r["tools_ok"] else f" / 부른 도구: {r['tools_called']}")
                         + (f" / 오류: {r['error']}" if r["error"] else ""))
    return "\n".join(lines) + "\n"


def _unguarded(rows):
    return [{**r, **{k: r[f"u_{k}"] for k in ("correct", "invented_ratio", "refused", "tools_ok")}} for r in rows]


def multi_run_md(runs, label):
    """같은 설정으로 여러 번 돌린 결과: 전체 지표의 평균 (최소~최대), 가드 없음(첫 답) | 가드 있음(최종 답)."""
    cols = ["정확도", "지어낸 숫자 비율", "거절률", "과잉 거절", "도구 사용"]
    by = {"u": [summarize(_unguarded(rs))["전체"] for rs in runs], "g": [summarize(rs)["전체"] for rs in runs]}

    def cell(ss, c):
        v = [s[c] for s in ss if s.get(c) is not None]
        if not v:
            return "-"
        return f"{sum(v) / len(v):.0%} ({min(v) * 100:.0f}~{max(v):.0%})"

    n = len(runs[0]) if runs else 0
    lines = [f"# 질문하기 평가 — {label}, 실행 {len(runs)}번 (문항 {n}개)", "",
             "1번째는 원래 순서, 2번째부터는 문항 순서를 섞어 돌린 평균과 (최소~최대).",
             "'가드 없음'은 같은 실행에서 숫자 가드가 되돌려 보내기 전 첫 답, '가드 있음'은 사용자에게 보인 최종 답.", "",
             "| 지표 | 가드 없음 | 가드 있음 |", "|---|---|---|"]
    lines += [f"| {c} | {cell(by['u'], c)} | {cell(by['g'], c)} |" for c in cols]
    nudged = [sum(1 for r in rs if r.get("nudges")) for rs in runs]
    hidden = [sum(1 for r in rs if r.get("hidden")) for rs in runs]
    secs = [sum(r["seconds"] for r in rs) / max(len(rs), 1) for rs in runs]
    lines += ["", f"- 숫자 가드가 되돌려 보낸 문항: 실행별 {nudged}개, 그중 끝내 가린 문항 {hidden}개",
              f"- 문항당 평균 시간: 실행별 {[round(x, 1) for x in secs]}초",
              "- 실행별 자세한 결과·틀린 문항: run1/, run2/ … 의 summary.md, scores.csv, answers.jsonl", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["ollama", "claude"], default="ollama")
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--ollama", default="http://localhost:11434", help="로컬 모델 서버 주소")
    ap.add_argument("--model", default=None, help="로컬 모델 이름 (기본 assistant.OLLAMA_MODEL)")
    ap.add_argument("--questions", default=str(HERE / "questions.jsonl"))
    ap.add_argument("--only", default="", help="쉼표로 구분한 문항 id만 (예: L01,C01)")
    ap.add_argument("--out", default=None, help="기본 results/<모델 이름>")
    ap.add_argument("--today", default=None, help="기준 달 YYYY-MM (questions.jsonl을 만들 때와 같게)")
    ap.add_argument("--runs", type=int, default=1, help="같은 설정으로 몇 번 돌릴지 (2 이상이면 run1/, run2/ …와 묶음 요약)")
    a = ap.parse_args()

    import assistant
    from apt_pipeline.service import last_complete_month

    items = _load(Path(a.questions))
    if a.only:
        keep = set(a.only.split(","))
        items = [it for it in items if it["id"] in keep]
    latest = last_complete_month(a.today)
    if a.backend == "claude":
        import anthropic
        load_env_key()
        client = anthropic.Anthropic()
        label, price = assistant.MODEL, PRICE
        ask_fn = lambda q: assistant.ask(q, [], client, a.api, latest)  # noqa: E731
    else:
        model = a.model or assistant.OLLAMA_MODEL
        label, price = f"{model} (로컬)", None
        ask_fn = lambda q: assistant.ask_ollama(q, [], a.api, latest, ollama_url=a.ollama, model=model)  # noqa: E731
    out = Path(a.out or HERE / "results" / label.split(" ")[0].replace(":", "-"))
    if a.runs == 1:
        print(_summary_md(run(items, ask_fn, out, price=price, label=label), price, label))
        return
    runs = [run(order_for_run(items, k), ask_fn, out / f"run{k}", price=price, label=f"{label}, 실행 {k}")
            for k in range(1, a.runs + 1)]
    md = multi_run_md(runs, label)
    with open(out / "summary.md", "w", encoding="utf-8", newline="\n") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
