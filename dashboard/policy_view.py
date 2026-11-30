"""대시보드: 정책 시점 표시와 '정책 전후 비교' 섹션.

계산은 src/apt_pipeline(policies, db.range_complexes, fitting.compare_windows)에 두고 여기서는 그리기만 한다.
"""
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from apt_pipeline import config, fitting, policies

# 정책 세로선 색: 추이 그래프의 데이터 색(파랑·주황·회색)과 겹치지 않게 보라·초록
KIND_COLOR = {"대출": "#8b3fd1", "토허제": "#1a9e5c"}
KIND_LABEL = {"대출": "대출규제", "토허제": "토지거래허가구역"}
C_MIXED = "#c0392b"                   # 같은 달에 대출규제와 토허제가 함께 시행된 달
# 꼬리 그림 색 (app.py와 같음: 점 = 파랑, 피팅선 = 빨강)
C_PL, C_FIT = "#2a78d6", "#e34948"
SCOPES = ["서울 전체", "대상 지역", "나머지"]


def add_policy_lines(fig, months):
    """months 범위 안 정책마다 시행 월에 점선 세로선. 색 설명은 그래프 왼쪽 위 범례에 한 번만."""
    months = list(months)
    if not months:
        return
    # 같은 달 정책(예: 2025-10 대출·토허제)은 선 하나로 그린다
    used = {}
    for ym, ps in policies.by_month(min(months), max(months)).items():
        kinds = list(dict.fromkeys(q.kind for q in ps))
        if len(kinds) == 1:
            c, name = KIND_COLOR[kinds[0]], KIND_LABEL[kinds[0]]
        else:
            c, name = C_MIXED, "같은 달 둘 다"
        used[name] = c
        fig.add_shape(type="line", x0=ym, x1=ym, y0=0, y1=1, yref="paper",
                      line=dict(color=c, width=1.6, dash="dot"))
    # 범례용 빈 선 (데이터 없음). 순서: 대출규제, 토지거래허가구역, 같은 달 둘 다
    order = [KIND_LABEL["대출"], KIND_LABEL["토허제"], "같은 달 둘 다"]
    for name in sorted(used, key=order.index):
        fig.add_scatter(x=[None], y=[None], mode="lines", name=name, hoverinfo="skip",
                        line=dict(color=used[name], width=1.6, dash="dot"), showlegend=True)
    if used:
        # 범례는 그래프 영역 위 왼쪽 끝 한 줄 (영역 안에 두면 데이터 점을 가림)
        fig.update_layout(showlegend=True, margin=dict(t=75), legend=dict(
            orientation="h", x=0, xanchor="left", y=1.02, yanchor="bottom", font=dict(size=11),
            bgcolor="rgba(0,0,0,0)"))


@st.cache_data(ttl=600)
def _window(_db, months):
    """months(튜플)에 든 달의 거래만으로 단지별 창 평균. 창 가운데 빠진 달은 실제로 빠진다."""
    return _db.range_complexes(months[0], months[-1], months=list(months))


def _span(months):
    # '~'는 Streamlit 마크다운에서 취소선이 되므로 쓰지 않는다
    return f"{months[0]} – {months[-1]}" if months else "-"


def _tail_points(x):
    """(점·선 데이터 또는 None, 그리지 못한 이유). 점·선은 기존 꼬리 그림과 같은 방식."""
    if len(x) < config.MIN_SAMPLE:
        return None, f"단지가 {len(x)}곳이라 피팅하지 않았습니다 (최소 {config.MIN_SAMPLE}곳)."
    tail = x[x >= fitting.tail_threshold(x)]
    if len(tail) < config.MIN_TAIL:
        return None, f"꼬리 단지가 {len(tail)}개라 α를 계산하지 않았습니다 (최소 {config.MIN_TAIL}개)."
    ols = fitting.ols_powerlaw(tail, xmax=fitting.tail_upper(x))
    if not ols:
        return None, f"꼬리 단지 {len(tail)}개로 히스토그램 최소제곱(OLS) 피팅이 수렴하지 않았습니다. 표의 MLE α를 보세요."
    a, c, mids, dens, used = ols
    keep = (dens > 0) & used
    return (a, c, mids[keep], dens[keep], len(tail)), None


def render(db, available, style_loglog):
    """available: fit_params에 서울 전체 행이 있는 월 목록. 진행 중인 이번 달은 여기서 뺀다."""
    st.header("정책 전후 비교")
    c1, c2, c3 = st.columns([4, 1, 2])
    p = c1.selectbox("정책", policies.POLICIES, index=len(policies.POLICIES) - 1,
                     format_func=lambda q: f"{q.name} ({q.date})")
    n = c2.radio("창 길이 (개월)", [12, 6], horizontal=True)
    scope = c3.radio("범위", SCOPES if p.targets else SCOPES[:1], horizontal=True)

    available = policies.complete_months(available, date.today().strftime("%Y-%m"))
    rb, ra = policies.effective_windows(p, n, available)               # 데이터 있는 달
    wb, wa = policies.effective_windows(p, n, available, balance=True)  # 실제 비교에 쓰는 달 (길이 맞춤)
    st.caption(f"이전 창 {_span(wb)} ({len(wb)}개월) · 이후 창 {_span(wa)} ({len(wa)}개월) · "
               f"시행 월 {p.ym} 제외 · 진행 중인 이번 달 제외 · 창 하나 = 기간 안 단지별 평균 평당가격")
    if (len(rb), len(ra)) != (n, n) and wb and wa:
        st.warning(f"데이터가 있는 달은 이전 {len(rb)}/{n}개월, 이후 {len(ra)}/{n}개월입니다. "
                   f"창 길이가 다르면 단지 수·σ·지니가 정책과 무관하게 달라지므로 짧은 쪽에 맞춰 각각 {len(wb)}개월만 비교합니다.")
    others = policies.overlapping(p, n)
    if others:
        st.warning("창 안에 다른 정책이 있습니다: " + ", ".join(f"{q.name} ({q.date})" for q in others))
    if not wa and (not available or policies.windows(p, n)[1][0] > max(available)):
        st.info("이후 창 데이터가 아직 없습니다 (시행 뒤 거래가 다 들어온 달이 없음).")
        return
    if not wb or not wa:
        st.info("이 기간 데이터가 없습니다.")
        return

    xs, dfs, n_target, frames = {}, {}, {}, []
    for label, w in (("이전", wb), ("이후", wa)):
        d = _window(db, tuple(w))
        frames.append(d)
        if scope != "서울 전체":
            mask = policies.in_target(d, p)
            n_target[label] = int(mask.sum())
            d = d[mask] if scope == "대상 지역" else d[~mask]
        xs[label] = d["price_per_pyeong"].to_numpy(float)
        dfs[label] = d
    if scope != "서울 전체":
        st.caption(f"대상 지역 단지 수: 이전 {n_target['이전']:,}곳 · 이후 {n_target['이후']:,}곳")
        missing = policies.unmatched_targets(pd.concat(frames), p)
        if missing:
            st.warning("두 창 모두에서 단지가 하나도 없는 대상이 있습니다. policies.py의 구 코드·법정동 표기를 확인하세요: "
                       + ", ".join(t if isinstance(t, str) else f"{t[0]} {t[1]}" for t in missing))
    if not len(xs["이전"]) or not len(xs["이후"]):
        st.info("선택한 범위에 거래된 단지가 없습니다.")
        return

    t = fitting.compare_windows(xs["이전"], xs["이후"])
    fmt = {"단지 수": "{:,.0f}", "꼬리 단지 수": "{:,.0f}", "상위 5% 경계": "{:,.0f}",
           "경계/중위가격": "{:.3f}", "상위 5% 가격 비중": "{:.1%}"}
    shown = t.apply(lambda col: [fmt.get(k, "{:.3f}").format(v) if np.isfinite(v) else "-"
                                 for k, v in col.items()])
    share = t.loc["상위 5% 가격 비중", "차이"]                          # 비중의 차이는 %p
    shown.loc["상위 5% 가격 비중", "차이"] = f"{share * 100:+.1f}%p" if np.isfinite(share) else "-"
    st.dataframe(shown, use_container_width=True)

    st.markdown("**가격 격차 분해** — 단지별 log 평당가격 분산 = 구 간 + 같은 구 안 동 간 + 같은 동 안 단지 간")
    dt = fitting.compare_decomposition(dfs["이전"], dfs["이후"])
    shares = [k for k in dt.index if k.endswith("비중")]
    dshown = dt.apply(lambda col: [("-" if not np.isfinite(v) else
                                    "{:.1%}".format(v) if k in shares else "{:.4f}".format(v))
                                   for k, v in col.items()])
    for k in shares:                                                  # 비중의 차이는 %p
        v = dt.loc[k, "차이"]
        dshown.loc[k, "차이"] = f"{v * 100:+.1f}%p" if np.isfinite(v) else "-"
    st.dataframe(dshown, use_container_width=True)
    st.caption("구 간 분산이 줄면 지역 간 격차가, 단지 간 분산이 줄면 같은 동네 안 단지 격차가 줄어든 것. "
               "대상 지역·나머지 범위에서는 그 범위 안 단지만으로 분해합니다.")

    pts = {k: _tail_points(x) for k, x in xs.items()}
    ok = [v for v, _ in pts.values() if v]
    allx = np.concatenate([v[2] for v in ok]) if ok else None
    ally = np.concatenate([v[3] for v in ok]) if ok else None
    cols = st.columns(2)
    for col, (label, (v, why)) in zip(cols, pts.items()):
        if not v:
            col.info(f"{label} 창: {why}")
            continue
        a, c, mids, dens, n_tail = v
        fig = go.Figure()
        fig.add_scatter(x=mids, y=dens, mode="markers", name="data",
                        marker=dict(symbol="circle-open", size=9, color=C_PL, line=dict(width=1.5)),
                        hovertemplate="%{x:,.0f}만원/평<br>f(P) = %{y:.2e}<extra></extra>")
        g = np.geomspace(mids.min(), mids.max(), 100)
        fig.add_scatter(x=g, y=c * g ** (-a), mode="lines", name=f"alpha = {a:.5f}",
                        line=dict(color=C_FIT, width=2.5))
        style_loglog(fig, allx, ally, title=f"{label} 창 꼬리 (상위 5%, {n_tail:,}개 단지) · power-law")
        col.plotly_chart(fig, use_container_width=True, theme="streamlit")
