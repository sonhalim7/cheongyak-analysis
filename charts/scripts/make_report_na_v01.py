import textwrap, os
import pandas as pd, numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 저장소 루트
SRC = os.path.join(_ROOT, "analysis", "stage2")
LHRAW = os.path.join(_ROOT, "collect", "extra_data", "data_2026-12-14_LH공공분양_당첨자통계.csv")
OUT = os.path.join(_ROOT, "charts")
names = {f.name for f in fm.fontManager.ttflist}
FONT = next(n for n in ["Malgun Gothic", "AppleGothic", "NanumGothic"] if n in names)
mpl.rcParams.update({"font.family": FONT, "axes.unicode_minus": False, "svg.fonttype": "path",
                     "font.size": 17, "axes.edgecolor": "#9A8790", "axes.linewidth": 1.2})
BG, TX, SUB, LINE = "#FFF8FA", "#2B1620", "#6B5560", "#E6CFD7"
W = 640.0
WR = 40  # 한글 줄바꿈 글자 수

def rd(f): return pd.read_csv(os.path.join(SRC, f), encoding="utf-8-sig")
def new_fig(h): return plt.figure(figsize=(W/72, h/72), dpi=72, facecolor=BG), h
def axpx(fig, h, l, top, w, hh): return fig.add_axes([l/W, 1-(top+hh)/h, w/W, hh/h], facecolor=BG)
def txt(fig, h, x, y, s, size=17, weight="normal", color=TX, ha="left", wrap=None):
    if wrap: s = "\n".join(textwrap.fill(p, wrap) for p in s.split("\n"))
    fig.text(x/W, 1-y/h, s, fontsize=size, fontweight=weight, color=color, ha=ha, va="top", linespacing=1.35)
def nlines(s, wrap=WR): return sum(len(textwrap.wrap(p, wrap)) or 1 for p in s.split("\n"))
def hgt(s, wrap=WR): return nlines(s, wrap) * 23 + 6
def save(fig, name):
    for ext, kw in (("svg", {}), ("png", {"dpi": 300})):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), facecolor=BG, **kw)
    plt.close(fig)
def style(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.tick_params(colors=TX, labelsize=17, length=4)
    ax.grid(axis="y", color=LINE, lw=1); ax.set_axisbelow(True)

# ---------------- 데이터(전부 CSV에서 읽음) ----------------
yrall = rd("agg_연도_쏠림지수.csv")
nat = yrall[yrall["기간"] == "전기간"].iloc[0]
yr = yrall[yrall["기간"] != "전기간"].copy(); yr["기간"] = yr["기간"].astype(int)
g = rd("agg_서울지방_지역군x기간_종합.csv")
gy = g[g["기간종류"] == "연도"].copy(); gy["기간"] = gy["기간"].astype(int)
ga = g[g["기간종류"] == "전기간"].set_index("지역군")
gu = rd("agg_서울지방_서울자치구.csv")
_rsall = rd("agg_보완_서울쏠림_무작위추출.csv")
rs = _rsall.iloc[0]
rs4 = _rsall.iloc[3]
lh = rd("agg_LH_당첨자_구성.csv"); lh = lh[lh["그룹기준"].isin(["전체", "유형"])]
raw = pd.read_csv(LHRAW, encoding="cp949")
INCCOLS = list(raw.columns[-5:])
inc_sum = raw[INCCOLS].sum(axis=1)
LH = dict(rows=len(raw), pre=int(raw["사전청약당첨자"].sum()), pre_inc=int(raw.loc[inc_sum > 0, "사전청약당첨자"].sum()), win=int(raw["당첨자수"].sum()),
          rows_inc=int((inc_sum > 0).sum()), win_inc=int(raw.loc[inc_sum > 0, "당첨자수"].sum()),
          rows_zero=int((inc_sum == 0).sum()), win_zero=int(raw.loc[inc_sum == 0, "당첨자수"].sum()),
          inc_total=int(inc_sum.sum()), med30=float(((raw["30 미만"] + raw["30대"]) / raw["당첨자수"]).median()) * 100)
assert LH["rows_inc"] == 75 and LH["win_inc"] + LH["win_zero"] == LH["win"]
YEARS = list(range(2020, 2027))
FLAG = "표본적음_지역군(단지<30)"
flag_se = dict(zip(gy[gy["지역군"] == "서울"]["기간"], gy[gy["지역군"] == "서울"][FLAG].astype(str) == "True"))
n_seoul = dict(zip(gy[gy["지역군"] == "서울"]["기간"], gy[gy["지역군"] == "서울"]["단지수_일반"]))
n_cap = gy[gy["지역군"] == "수도권(경기·인천)"]["단지수_일반"]
g3 = gu[gu["자치구"].isin(["강남구", "서초구", "송파구"])]
gn_share = g3["접수비중_서울내"].sum() * 100; gn_n = int(g3["단지수_일반"].sum())
others_ratio = ga.loc[["수도권(경기·인천)", "지방 광역시", "그 외 지방"], "접수/공급_비중비"]
def cp_upper0(n, alpha=0.05): return 1 - (alpha/2) ** (1.0/n)  # Clopper-Pearson 정확 구간, x=0

GRP3 = [("서울", "서울", "#96174C", "-", "o"),
        ("수도권(경기·인천)", "수도권(경기·인천)", "#E7648D", (0, (6, 3)), "s"),
        ("지방(비수도권)", "지방(비수도권, 광역시 포함)", "#6B5560", (0, (1.5, 2.5)), "^")]
PERIOD = "공고 2020-02-03~2026-11-27"
SRC_API = ("출처: 한국부동산원 청약홈 경쟁률 및 특별공급 신청현황 OpenAPI(공공데이터포털 15098905), "
           f"청약홈 분양정보 조회 서비스(15098547), {PERIOD}, 수집 2026-12-14")
SRC_LH = "출처: LH 공공분양주택 당첨자 정보 통계(공공데이터포털 15157048, 한국토지주택공사), 수집 2026-12-14"

def xlabels(sub):
    return [f"{y}\n~11월\n{sub[y]}" if y == 2026 else f"{y}\n\n{sub[y]}" for y in YEARS]

def fig_na():
    xs = np.arange(len(YEARS))
    note_b = (f"군 안 지수는 상위 10% 단지의 접수 비중이라 군 크기에 따라 달라진다(서울 연 {int(min(n_seoul.values()))}~{int(max(n_seoul.values()))}단지, "
              f"수도권 {int(n_cap.min())}~{int(n_cap.max())}단지). 전기간으로 보면 서울 {int(ga.loc['서울','단지수_일반'])}단지의 값({ga.loc['서울','쏠림지수_군내상위10%단지의_접수비중']*100:.1f}%)은 "
              f"지방(비수도권) 단지 {int(rs['추출수'])}개를 {int(rs['추출횟수'])}회 무작위로 뽑은 값(최소~최대 {rs['최소']*100:.1f}~{rs['최대']*100:.1f}%)보다 낮았다({int(rs['추출횟수'])}회 중 {int(rs['서울값이하_추출수'])}회가 서울 값 이하). 서울의 접수 최소에 맞춰 접수 바닥을 두고 미달 단지를 뺀 {int(rs4['풀_단지수'])}개 풀에서는 2.5~97.5% 범위가 {rs4['q2.5']*100:.1f}~{rs4['q97.5']*100:.1f}%이고 {int(rs4['추출횟수'])}회 중 {int(rs4['서울값이하_추출수'])}회가 서울 값 이하였다. "
              f"서울은 접수/공급 비중비가 {ga.loc['서울','접수/공급_비중비']:.2f}로 네 지역군 중 다른 세 군({others_ratio.min():.2f}~{others_ratio.max():.2f})보다 크고(그래프 2 (나)), "
              f"강남·서초·송파 {gn_n}단지가 서울 접수의 {gn_share:.1f}%다. "
              "연도별로는 서울 단지 수가 적어 선의 변동이 크고, 위 무작위 추출 결과는 연도별 선에 적용되지 않는다. "
              "서울의 낮은 값이 접수가 서울에 몰리지 않는다는 뜻은 아니다.")
    top = 10
    H = top + 96 + 215 + 115 + hgt(note_b) + 25
    fig, H = new_fig(H)
    handles = [Line2D([], [], color=c, ls=l, marker=m, ms=9, lw=2.6) for _, _, c, l, m in GRP3]
    fig.legend(handles, [x[1] for x in GRP3], loc="upper left", bbox_to_anchor=(90/W, 1-top/H), frameon=False, fontsize=17,
               labelcolor=TX, handlelength=3.2, labelspacing=.3, borderaxespad=0)
    txt(fig, H, 380, top, "n = 서울 단지 수", 17, color=SUB)
    ax = axpx(fig, H, 90, top+96, 520, 215); style(ax)
    xl_se = xlabels({y: f"n={int(n_seoul[y])}" + ("*" if flag_se[y] else "") for y in YEARS})
    for key, lab, col, ls, mk in GRP3:
        d = gy[gy["지역군"] == key].set_index("기간").loc[YEARS]
        ax.fill_between(xs, d["쏠림지수_95%하한"]*100, d["쏠림지수_95%상한"]*100, color=col, alpha=.06, lw=0)
        ax.plot(xs, d["쏠림지수_군내상위10%단지의_접수비중"]*100, color=col, lw=2.6, ls=ls)
        for x, v, yy in zip(xs, d["쏠림지수_군내상위10%단지의_접수비중"]*100, YEARS):
            hollow = key == "서울" and flag_se[yy]
            ax.plot(x, v, marker=mk, ms=9, mfc=BG if hollow else col, mec=col, mew=2)
    ax.set_ylim(0, 100); ax.set_xlim(-.4, 6.4); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xticks(xs); ax.set_xticklabels(xl_se, linespacing=1.45); ax.set_ylabel("%(0부터)", fontsize=17)
    txt(fig, H, 20, top+96+215+115, note_b, 17, color=TX, wrap=WR)
    save(fig, "2026-12-14_청약_보고서용_군안쏠림추이_v01")

if __name__ == "__main__":
    fig_na()
