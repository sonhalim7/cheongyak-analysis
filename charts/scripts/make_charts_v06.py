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

# ================= 그래프 1 =================
def fig1():
    n_all = int(nat["단지수"])
    note_b = (f"군 안 지수는 상위 10% 단지의 접수 비중이라 군 크기에 따라 달라진다(서울 연 {int(min(n_seoul.values()))}~{int(max(n_seoul.values()))}단지, "
              f"수도권 {int(n_cap.min())}~{int(n_cap.max())}단지). 전기간으로 보면 서울 {int(ga.loc['서울','단지수_일반'])}단지의 값({ga.loc['서울','쏠림지수_군내상위10%단지의_접수비중']*100:.1f}%)은 "
              f"지방(비수도권) 단지 {int(rs['추출수'])}개를 {int(rs['추출횟수'])}회 무작위로 뽑은 값(최소~최대 {rs['최소']*100:.1f}~{rs['최대']*100:.1f}%)보다 낮았다({int(rs['추출횟수'])}회 중 {int(rs['서울값이하_추출수'])}회가 서울 값 이하). 서울의 접수 최소에 맞춰 접수 바닥을 두고 미달 단지를 뺀 {int(rs4['풀_단지수'])}개 풀에서는 2.5~97.5% 범위가 {rs4['q2.5']*100:.1f}~{rs4['q97.5']*100:.1f}%이고 {int(rs4['추출횟수'])}회 중 {int(rs4['서울값이하_추출수'])}회가 서울 값 이하였다. "
              f"서울은 접수/공급 비중비가 {ga.loc['서울','접수/공급_비중비']:.2f}로 네 지역군 중 다른 세 군({others_ratio.min():.2f}~{others_ratio.max():.2f})보다 크고(그래프 2 (나)), "
              f"강남·서초·송파 {gn_n}단지가 서울 접수의 {gn_share:.1f}%다. "
              "연도별로는 서울 단지 수가 적어 선의 변동이 크고, 위 무작위 추출 결과는 연도별 선에 적용되지 않는다. "
              "서울의 낮은 값이 접수가 서울에 몰리지 않는다는 뜻은 아니다.")
    sm_yrs = "·".join(str(y) for y in YEARS if flag_se[y])
    near = [y for y in YEARS if not flag_se[y]]
    near_s = "·".join(str(y) for y in near)
    near_n = f"{int(min(n_seoul[y] for y in near))}~{int(max(n_seoul[y] for y in near))}"
    foot = (f"지역군: 서울 / 수도권(경기·인천) / 지방(비수도권, 부산·대구·광주·대전·울산·세종·제주 포함). 집계 단위는 단지(일반공급 경쟁률이 있는 {n_all:,}개)이고 "
            "접수는 1순위 접수 건수라 사람 수가 아닐 수 있다. 2026년은 11월까지다. 음영은 단지 재표집 95% 범위이고 "
            f"(가)의 점선은 전기간 {nat['쏠림지수_접수기준']*100:.1f}%다.\n"
            f"속이 빈 마커와 *는 연도별 군 단지가 30개 미만인 해(서울 {sm_yrs})를 표본 적음으로 표시했다. "
            f"30은 관례적 선이라 경계 근처 해({near_s}의 서울 {near_n}단지)도 안정적이라는 뜻은 아니다. "
            "군 안 쏠림 지수는 단지 10개 이상 군에서만 계산하며 이 그림의 모든 값이 해당한다.\n" + SRC_API)
    t3 = "(다) 단지 경쟁률 중앙값(1순위, 접수합/공급합)\n점선은 1배(접수=공급)"
    H = 120 + 400 + (130 + 215 + 115 + hgt(note_b) + 30) + (68 + 235 + 130 + 20) + hgt(foot) + 30
    fig, H = new_fig(H)
    txt(fig, H, W/2, 14, "연도별 접수 집중도와 지역군별 추이", 21, "bold", ha="center")
    txt(fig, H, W/2, 48, "공고 연도 2020~2026, 서울·수도권(경기·인천)·지방(비수도권)", 17, color=SUB, ha="center")
    txt(fig, H, W/2, 76, f"전국 일반공급 단지 {n_all:,}개", 17, color=SUB, ha="center")
    xs = np.arange(len(YEARS))
    top = 120
    txt(fig, H, 20, top, "(가) 전국 쏠림 지수: 접수 상위 10% 단지의 접수 비중", 17, "bold", wrap=WR)
    ax = axpx(fig, H, 90, top+68, 520, 215); style(ax)
    ax.fill_between(xs, yr["쏠림지수_95%부트스트랩하한"]*100, yr["쏠림지수_95%부트스트랩상한"]*100, color="#F4A6BD", alpha=.45, lw=0)
    ax.plot(xs, yr["쏠림지수_접수기준"]*100, color="#96174C", lw=2.6, marker="o", ms=9)
    ref = nat["쏠림지수_접수기준"]*100
    for x, v in zip(xs, yr["쏠림지수_접수기준"]*100):
        ax.annotate(f"{v:.1f}", (x, v), xytext=(0, -30 if v < ref - 1 else 12), textcoords="offset points", ha="center", fontsize=17, color=TX)
    ax.axhline(ref, color=SUB, lw=1.4, ls=(0, (2, 3)))
    ax.set_ylim(0, 100); ax.set_xlim(-.4, 6.4); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xticks(xs); ax.set_xticklabels(xlabels({y: f"n={int(n)}" for y, n in zip(yr["기간"], yr["단지수"])}), linespacing=1.45)
    ax.set_ylabel("%(0부터)", fontsize=17)
    # (나)
    top2 = top + 400
    txt(fig, H, 20, top2, "(나) 군 안 쏠림 지수: 군 안 접수 상위 10% 단지의 접수 비중", 17, "bold", wrap=WR)
    handles = [Line2D([], [], color=c, ls=l, marker=m, ms=9, lw=2.6) for _, _, c, l, m in GRP3]
    fig.legend(handles, [x[1] for x in GRP3], loc="upper left", bbox_to_anchor=(90/W, 1-(top2+34)/H), frameon=False, fontsize=17,
               labelcolor=TX, handlelength=3.2, labelspacing=.3, borderaxespad=0)
    txt(fig, H, 380, top2+34, "선 모양·마커는 (다)와 같다.\nn = 서울 단지 수", 17, color=SUB)
    ax = axpx(fig, H, 90, top2+130, 520, 215); style(ax)
    xl_se = xlabels({y: f"n={int(n_seoul[y])}" + ("*" if flag_se[y] else "") for y in YEARS})
    def lines(ax, col_mid, col_lo, col_hi, log=False):
        for key, lab, col, ls, mk in GRP3:
            d = gy[gy["지역군"] == key].set_index("기간").loc[YEARS]
            sc = 1 if log else 100
            ax.fill_between(xs, d[col_lo]*sc, d[col_hi]*sc, color=col, alpha=.06, lw=0)
            ax.plot(xs, d[col_mid]*sc, color=col, lw=2.6, ls=ls)
            for x, v, yy in zip(xs, d[col_mid]*sc, YEARS):
                hollow = key == "서울" and flag_se[yy]
                ax.plot(x, v, marker=mk, ms=9, mfc=BG if hollow else col, mec=col, mew=2)
    lines(ax, "쏠림지수_군내상위10%단지의_접수비중", "쏠림지수_95%하한", "쏠림지수_95%상한")
    ax.set_ylim(0, 100); ax.set_xlim(-.4, 6.4); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xticks(xs); ax.set_xticklabels(xl_se, linespacing=1.45); ax.set_ylabel("%(0부터)", fontsize=17)
    txt(fig, H, 20, top2+130+215+115, note_b, 17, color=TX, wrap=WR)
    # (다)
    top3 = top2 + 130 + 215 + 115 + hgt(note_b) + 30
    txt(fig, H, 20, top3, t3, 17, "bold", wrap=WR)
    ax = axpx(fig, H, 90, top3+68+23, 520, 235); style(ax); ax.set_yscale("log")
    lines(ax, "경쟁률_중앙", "경쟁률_중앙_95%하한", "경쟁률_중앙_95%상한", log=True)
    ax.axhline(1, color=SUB, lw=1.4, ls=(0, (2, 3)))
    ax.set_ylim(0.1, 1000); ax.set_xlim(-.4, 6.4)
    ax.set_yticks([.1, 1, 10, 100, 1000]); ax.set_yticklabels(["0.1", "1", "10", "100", "1,000"])
    ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_xticks(xs); ax.set_xticklabels(xl_se, linespacing=1.45); ax.set_ylabel("배(로그 축)", fontsize=17)
    txt(fig, H, 20, H - hgt(foot) - 10, foot, 17, color=SUB, wrap=WR)
    save(fig, "2026-12-14_청약_그래프1_연도별쏠림추이_v06")

# ================= 그래프 2 =================
CATS = [("서울", "서울", "#96174C", ""), ("수도권(경기·인천)", "수도권(경기·인천)", "#E7648D", "///"),
        ("지방 광역시", "지방 광역시", "#F4A6BD", "..."), ("그 외 지방", "그 외 지방", "#FBD5DF", "xxx"),
        ("지방(비수도권)", "지방(비수도권)", "#E6CFD7", "\\\\\\"), ("서울 제외 전부", "서울 제외 전부", "#E6CFD7", "|||")]
TAG = {}
def bar_kw(col, hatch):
    return dict(color=col, edgecolor="#5E0B30" if col == "#96174C" else "#9A8790", hatch=hatch, linewidth=1.4)

def fig2():
    n_all = int(nat["단지수"]); sn = int(ga.loc["서울", "단지수_일반"]); cp = cp_upper0(sn) * 100
    foot = (f"전기간 {PERIOD[3:]}, 집계 단위는 단지(일반공급 경쟁률이 있는 {n_all:,}개). 네 지역군은 서울 / 수도권(경기·인천) / "
            f"지방 광역시 / 그 외 지방이고, 아래 두 줄은 요약용이다. 지방(비수도권)은 세종·제주를 포함한 비수도권({int(ga.loc['지방(비수도권)','단지수_일반']):,}단지), "
            f"서울 제외 전부는 경기·인천을 포함한({int(ga.loc['서울 제외 전부','단지수_일반']):,}단지) 값이라 서로 같지 않다. "
            "접수는 1순위 접수 건수로 사람 수가 아닐 수 있다. 분양가·규제·입지 차이는 이 그림에 반영하지 않았다. "
            f"미달은 1·2순위 접수가 공급세대보다 적은 단지다. \n" + SRC_API)
    a_note = ("막대 = 25~75분위, 굵은 점 = 중앙값(선은 95% 범위), 세로 눈금 = 90분위. 값은 단지 단위다. 중앙값: "
              + ", ".join(f"{k.replace('(경기·인천)','')} {ga.loc[k,'경쟁률_중앙']:.2f}" for k in ["서울", "수도권(경기·인천)", "지방 광역시", "그 외 지방"]) + ".")
    b_note = f"비중비 = 접수 비중 ÷ 공급 비중. 전국 접수 {int(nat['접수합']):,}건, 공급 {int(nat['공급합']):,}세대 기준."
    c_note = f"서울 0/{sn}은 전수 확인한 값으로 미달이 한 곳도 없다는 뜻이다. 상한 약 {cp:.1f}%는 0/{sn}의 Clopper-Pearson 정확 95% 구간 상한이다."
    H = 100 + 540 + 560 + 500 + hgt(foot) + 20
    fig, H = new_fig(H)
    txt(fig, H, W/2, 14, "지역군별 경쟁률 분포·접수와 공급의 비중·미달 단지", 21, "bold", ha="center")
    txt(fig, H, W/2, 52, f"{PERIOD[3:]}, 지역군 4개와 요약 2줄", 17, color=SUB, ha="center")
    ys = np.arange(len(CATS))[::-1]
    nlab = lambda c: f"{c[1]}\n{TAG.get(c[0], '')}n={int(ga.loc[c[0], '단지수_일반']):,}"
    top = 100
    txt(fig, H, 20, top, "(가) 단지 경쟁률 분포(가로 축 로그, 1순위 접수합/공급합)", 17, "bold", wrap=WR)
    ax = axpx(fig, H, 195, top+68, 425, 300); style(ax); ax.grid(axis="y", visible=False); ax.grid(axis="x", color=LINE, lw=1)
    ax.set_xscale("log")
    for y, c in zip(ys, CATS):
        r = ga.loc[c[0]]
        ax.barh(y, r["경쟁률_q75"]-r["경쟁률_q25"], left=r["경쟁률_q25"], height=.55, **bar_kw(c[2], c[3]))
        ax.plot([r["경쟁률_중앙_95%하한"], r["경쟁률_중앙_95%상한"]], [y, y], color=TX, lw=2.4)
        ax.plot(r["경쟁률_중앙"], y, marker="o", ms=10, mfc=TX, mec=BG, mew=1.5)
        ax.plot(r["경쟁률_p90"], y, marker="|", ms=22, color=TX, mew=2.6)
    ax.set_yticks(ys); ax.set_yticklabels([nlab(c) for c in CATS])
    ax.set_xlim(0.1, 1000); ax.set_xticks([.1, 1, 10, 100, 1000]); ax.set_xticklabels(["0.1", "1", "10", "100", "1,000"])
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator()); ax.set_xlabel("배(로그 축)", fontsize=17)
    ax.axhline(1.5, color=SUB, lw=1.4, ls=(0, (4, 3))); ax.set_ylim(-.6, len(CATS)-.4)
    txt(fig, H, 20, top+450, a_note, 17, color=SUB, wrap=WR)
    top2 = top + 540
    txt(fig, H, 20, top2, "(나) 접수 비중 대비 공급 비중(네 지역군, 각각 합 100%)", 17, "bold", wrap=WR)
    ax = axpx(fig, H, 195, top2+68, 425, 280); style(ax); ax.grid(axis="y", visible=False); ax.grid(axis="x", color=LINE, lw=1)
    C4 = CATS[:4]; y4 = np.arange(4)[::-1]
    for y, c in zip(y4, C4):
        r = ga.loc[c[0]]
        ax.barh(y+.2, r["접수비중"]*100, height=.38, **bar_kw(c[2], c[3]))
        ax.barh(y-.2, r["공급비중"]*100, height=.38, color=BG, edgecolor=c[2] if c[2] != "#FBD5DF" else "#9A8790", linewidth=2.2)
        ax.text(r["접수비중"]*100+1, y+.2, f"{r['접수비중']*100:.1f}", va="center", color=TX)
        ax.text(r["공급비중"]*100+1, y-.2, f"{r['공급비중']*100:.1f}", va="center", color=TX)
        ax.text(60, y, f"비중비\n{r['접수/공급_비중비']:.2f}", va="center", ha="right", color=TX, fontweight="bold")
    ax.set_yticks(y4); ax.set_yticklabels([nlab(c) for c in C4])
    ax.set_xlim(0, 60); ax.set_xticks([0, 10, 20, 30, 40]); ax.set_xlabel("전국 대비 %(0부터)", fontsize=17)
    ax.spines["bottom"].set_bounds(0, 60)
    fig.legend([Patch(facecolor="#E7648D", edgecolor="#9A8790", hatch="///"), Patch(facecolor=BG, edgecolor="#6B5560", lw=2.2)],
               ["접수 비중(채움)", "공급 비중(빈 막대)"], loc="upper left", bbox_to_anchor=(20/W, 1-(top2+34)/H), ncol=2, frameon=False, fontsize=17, labelcolor=TX, borderaxespad=0)
    txt(fig, H, 20, top2+425, b_note, 17, color=SUB, wrap=WR)
    top3 = top2 + 500
    txt(fig, H, 20, top3, "(다) 미달 단지 비율(미달 단지 수/단지 수)", 17, "bold", wrap=WR)
    ax = axpx(fig, H, 195, top3+68, 425, 300); style(ax); ax.grid(axis="y", visible=False); ax.grid(axis="x", color=LINE, lw=1)
    for y, c in zip(ys, CATS):
        r = ga.loc[c[0]]; v = r["미달단지비율"]*100
        if v > 0: ax.barh(y, v, height=.55, **bar_kw(c[2], c[3]))
        else: ax.plot([0, 0], [y-.27, y+.27], color="#5E0B30", lw=4)
        ax.text(v+1.2, y, f"{v:.1f}%  ({int(r['미달단지수']):,}/{int(r['단지수_일반']):,})", va="center", color=TX)
    ax.set_yticks(ys); ax.set_yticklabels([c[1] + ("\n" + TAG[c[0]].strip() + " 지방" if c[0] in TAG else "") for c in CATS])
    ax.set_xlim(0, 100); ax.set_xticks([0, 20, 40, 60, 80, 100]); ax.set_xlabel("% (0부터)", fontsize=17)
    ax.axhline(1.5, color=SUB, lw=1.4, ls=(0, (4, 3))); ax.set_ylim(-.6, len(CATS)-.4)
    txt(fig, H, 20, top3+450, c_note, 17, color=SUB, wrap=WR)
    txt(fig, H, 20, H - hgt(foot) - 10, foot, 17, color=SUB, wrap=WR)
    save(fig, "2026-12-14_청약_그래프2_지역군별분포_v06")

# ================= 그래프 3 =================
AGE = ["30 미만", "30대", "40대", "50대", "60대 이상"]
INC = ["200만원 이하", "200만원 초과 400만원 이하", "400만원 초과 600만원 이하", "600만원 초과 800만원 이하", "800만원 초과"]
INCL = ["200 이하", "200~400", "400~600", "600~800", "800 초과"]
SEQ = ["#FBD5DF", "#F4A6BD", "#E7648D", "#C93069", "#5E0B30"]
HAT = ["", "...", "///", "", "xxx"]
ROWS = [("전체", "전체"), ("유형", "공공분양"), ("유형", "신혼희망타운")]
def get(kind, items, gk, g_):
    d = lh[(lh["구분"].str.startswith(kind)) & (lh["그룹"] == g_) & (lh["그룹기준"] == gk)].set_index("항목").loc[items]
    return d
def stack(ax, kind, items, rowlabs):
    for i, (gk, g_) in enumerate(ROWS):
        yb = 2 - i; d = get(kind, items, gk, g_); left = 0
        for j, it in enumerate(items):
            v = d.loc[it, "비율"]*100
            ax.barh(yb, v, left=left, height=.62, color=SEQ[j], edgecolor="#9A8790", hatch=HAT[j], linewidth=1.2)
            if v >= 9:
                ax.text(left+v/2, yb, f"{v:.1f}", ha="center", va="center", color="white" if j >= 3 else TX, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.12", fc=SEQ[j], ec="none") if HAT[j] else None)
            left += v
    ax.set_yticks([0, 1, 2]); ax.set_yticklabels(rowlabs[::-1])
    ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xlabel("% (0~100)", fontsize=17)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.tick_params(colors=TX, length=4, labelsize=17)

def table(fig, H, top, kind, items, heads, extra_head=None, extra_fn=None):
    ncol = len(items) + (1 if extra_head else 0)
    hh = 50; rh = 28
    ax = axpx(fig, H, 20, top, 600, hh + rh*3 + 4); ax.axis("off")
    ax.set_xlim(0, 600); ax.set_ylim(hh + rh*3 + 4, 0)
    x0 = 150; cw = (600 - x0) / ncol
    allh = heads + ([extra_head] if extra_head else [])
    for k, h in enumerate(allh):
        ax.text(x0 + cw*(k+.5), hh/2, h, ha="center", va="center", fontsize=17, color=TX, linespacing=1.1, fontweight="bold" if k >= len(items) else "normal")
    ax.plot([0, 600], [hh, hh], color="#9A8790", lw=1.2); ax.plot([0, 600], [hh+rh*3+2, hh+rh*3+2], color="#9A8790", lw=1.2)
    for i, (gk, g_) in enumerate(ROWS):
        d = get(kind, items, gk, g_); yc = hh + rh*(i+.5) + 2
        ax.text(0, yc, g_, ha="left", va="center", fontsize=17, color=TX)
        vals = [d.loc[it, "비율"]*100 for it in items]
        if extra_fn: vals.append(extra_fn(d))
        for k, v in enumerate(vals):
            ax.text(x0 + cw*(k+.5), yc, f"{v:.1f}", ha="center", va="center", fontsize=17, color=TX, fontweight="bold" if k >= len(items) else "normal")

def fig3():
    cnt = lambda kind, items, gk, g_: int(get(kind, items, gk, g_)["분모"].iloc[0])
    rl_a = [f"{g_}\n{cnt('연령', AGE, gk, g_):,}명\n({int(get('연령', AGE, gk, g_)['단지행수'].iloc[0])}행)" for gk, g_ in ROWS]
    rl_i = [f"{g_}\n{cnt('소득', INC, gk, g_):,}명\n({int(get('소득', INC, gk, g_)['단지행수'].iloc[0])}행)" for gk, g_ in ROWS]
    u30 = lambda d: (d.loc["30 미만", "비율"] + d.loc["30대", "비율"]) * 100
    tot30 = u30(get("연령", AGE, "전체", "전체")); pb30 = u30(get("연령", AGE, "유형", "공공분양")); nh30 = u30(get("연령", AGE, "유형", "신혼희망타운"))
    foot = ("한국토지주택공사(LH) 공공분양·신혼희망타운 한정이며 청약홈 전체 단지·민영과는 모집단이 달라 그래프 1·2와 합치거나 비교하지 않는다. "
            f"공급년도 2021~2026, 집계 단위는 단지행(사업지구+블록+유형) {LH['rows']}행, 당첨자 {LH['win']:,}명. 지역 구분은 없다(연 단위 집계). "
            f"연령 인원에는 사전청약 당첨자 {LH['pre']:,}명이 포함된다. 30대 이하 {tot30:.1f}%는 전체 당첨자 합계 기준이고 "
            f"합계 기준으로는 공공분양 {pb30:.1f}%, 신혼희망타운 {nh30:.1f}%이고, 단지행별로 구한 중앙값은 {LH['med30']:.1f}%다. "
            f"소득 인원은 소득이 기록된 {LH['rows_inc']}행만 쓰고, 소득이 0으로 기록된 {LH['rows_zero']}행(당첨자 {LH['win_zero']:,}명)은 뺐다. "
            f"소득 구간 합 {LH['inc_total']:,}명은 이 {LH['rows_inc']}행 당첨자 {LH['win_inc']:,}명(사전청약 {LH['pre_inc']:,}명 포함)의 약 {LH['inc_total']/LH['win_inc']*100:.0f}%이며, "
            "이 차이의 이유는 자료로 확인하지 못했고, 당첨자 전체를 대표한다고 보기 어렵다. 막대 안 숫자는 9% 이상 구간만이고 모든 구간의 값은 아래 표에 있다.\n" + SRC_LH)
    t_i = (f"소득은 소득이 기록된 {LH['rows_inc']}행에서 소득 구간 인원만 집계한다(사전청약 당첨자는 소득 구간에 들지 않는다). (가)는 {LH['rows']}행 전체다. 분모는 소득 구간 인원의 합이다.")
    PANEL_A = 36 + 55 + 220 + 70 + 4 + 50 + 28*3 + 40
    PANEL_I = 34 + hgt(t_i) + 55 + 220 + 70 + 4 + 50 + 28*3 + 40
    H = 120 + PANEL_A + PANEL_I + hgt(foot) + 20
    fig, H = new_fig(H)
    txt(fig, H, W/2, 14, "LH 공공분양 당첨자의 연령·소득 구성", 21, "bold", ha="center")
    txt(fig, H, W/2, 48, "공급년도 2021~2026, 공공분양·신혼희망타운 한정", 17, color=SUB, ha="center")
    txt(fig, H, W/2, 76, f"단지행 {LH['rows']}행, 당첨자 {LH['win']:,}명", 17, color=SUB, ha="center")
    def legend(items, top, nc):
        fig.legend([Patch(facecolor=SEQ[i], edgecolor="#9A8790", hatch=HAT[i]) for i in range(5)], items, loc="upper left",
                   bbox_to_anchor=(190/W, 1-top/H), ncol=nc, frameon=False, fontsize=17, labelcolor=TX, columnspacing=1.2, handlelength=1.6, borderaxespad=0)
    top = 120
    txt(fig, H, 20, top, "(가) 연령 구성(분모: 유형별 당첨자 수, 단위 %)", 17, "bold", wrap=WR)
    legend(AGE, top+36, 3)
    ax = axpx(fig, H, 190, top+100, 430, 220); stack(ax, "연령", AGE, rl_a)
    table(fig, H, top+100+220+75, "연령", AGE, ["30\n미만", "30대", "40대", "50대", "60대\n이상"], "30대\n이하", u30)
    top2 = top + PANEL_A
    txt(fig, H, 20, top2, "(나) 월 소득 구성(세전, 만원, 단위 %)", 17, "bold", wrap=WR)
    txt(fig, H, 20, top2+30, t_i, 17, color=SUB, wrap=WR)
    ty = top2 + 30 + hgt(t_i)
    legend(INCL, ty+6, 3)
    ax = axpx(fig, H, 190, ty+70, 430, 220); stack(ax, "소득", INC, rl_i)
    table(fig, H, ty+70+220+75, "소득", INC, ["200\n이하", "200\n~400", "400\n~600", "600\n~800", "800\n초과"])
    txt(fig, H, 20, H - hgt(foot) - 10, foot, 17, color=SUB, wrap=WR)
    save(fig, "2026-12-14_청약_그래프3_LH당첨자_연령소득_v06")

if __name__ == "__main__":
    fig1(); fig2(); fig3()
