"""지역 격차: 자치구 평균 평당가격이 서울 평균보다 얼마나 높은지(낮은지), 2011년 대 2025년.

입력: analysis/variance_decomposition/gu_mean_log.csv (variance_decomposition.py 결과, 연도 × 구 평균 log 평당가격)
실행: python analysis/gu_position.py [입력 csv] [출력 폴더]

서울 평균 = 그해 25개 구 평균 log 가격의 평균. 구 위치 = exp(구 평균 − 서울 평균) − 1 (%)
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from apt_pipeline.config import SEOUL_GU  # noqa: E402

KEY = {"강남구", "서초구", "용산구", "성동구", "강북구", "도봉구", "금천구", "구로구"}


def positions(gm, y0=2011, y1=2025):
    rel = gm.sub(gm.mean(axis=1), axis=0)
    r = pd.DataFrame({f"log_{y0}": rel.loc[y0], f"log_{y1}": rel.loc[y1]})
    r.index = [SEOUL_GU[c] for c in r.index]
    r[f"pct_{y0}"] = 100 * (np.exp(r[f"log_{y0}"]) - 1)
    r[f"pct_{y1}"] = 100 * (np.exp(r[f"log_{y1}"]) - 1)
    r["log_change"] = r[f"log_{y1}"] - r[f"log_{y0}"]
    return r.sort_values(f"log_{y1}")


def plot(r, out, y0=2011, y1=2025):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager, rc
    try:
        rc("font", family=font_manager.FontProperties(fname="c:/Windows/Fonts/malgun.ttf").get_name())
    except Exception:
        pass
    matplotlib.rcParams.update({"axes.unicode_minus": False, "axes.edgecolor": "#cbd5e1", "xtick.color": "#475569",
                                "ytick.color": "#334155"})
    fig, ax = plt.subplots(figsize=(6.6, 6.4))
    for i, (name, s) in enumerate(r.iterrows()):
        c = "#e34948" if s.log_change > 0 else "#2a78d6"
        k = name in KEY
        ax.plot([s[f"pct_{y0}"], s[f"pct_{y1}"]], [i, i], color=c, lw=2.4 if k else 1.2, alpha=1 if k else .5, zorder=1)
        ax.plot(s[f"pct_{y0}"], i, "o", mfc="white", mec="#94a3b8", ms=6, mew=1.4, zorder=2)
        ax.plot(s[f"pct_{y1}"], i, "o", color=c, ms=7.5 if k else 5.5, zorder=3)
    ax.axvline(0, color="#334155", lw=1)
    ax.set_yticks(range(len(r)))
    ax.set_yticklabels(r.index, fontsize=9.5)
    for lab in ax.get_yticklabels():
        if lab.get_text() in KEY:
            lab.set_fontweight("bold")
            lab.set_color("#0f172a")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.0f}%" if v else "서울 평균"))
    ax.set_xlabel("그해 서울 평균 대비 구 평균 평당가격", fontsize=10)
    ax.plot([], [], "o", mfc="white", mec="#94a3b8", label=f"{y0}년")
    ax.plot([], [], "o", color="#e34948", label=f"{y1}년 ({y0}년보다 상대적으로 비싸짐)")
    ax.plot([], [], "o", color="#2a78d6", label=f"{y1}년 ({y0}년보다 상대적으로 싸짐)")
    ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    ax.grid(axis="x", color="#f1f5f9")
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(f"{out}/gu_vs_seoul_{y0}_{y1}.png", dpi=150)
    plt.close(fig)


def main(csv="analysis/variance_decomposition/gu_mean_log.csv", out="analysis/gu_position"):
    os.makedirs(out, exist_ok=True)
    gm = pd.read_csv(csv, index_col="year", dtype={})
    gm.columns = [str(c) for c in gm.columns]
    r = positions(gm)
    r.round(4).to_csv(f"{out}/gu_position.csv")
    pd.set_option("display.width", 160)
    print(r.round(3).to_string())
    plot(r, out)


if __name__ == "__main__":
    main(*sys.argv[1:])
