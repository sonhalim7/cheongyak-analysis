import os
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Patch

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 저장소 루트
SRC = os.path.join(_ROOT, "analysis", "stage2")
OUT = os.path.join(_ROOT, "charts")
names = {f.name for f in fm.fontManager.ttflist}
FONT = next(n for n in ["Malgun Gothic", "AppleGothic", "NanumGothic"] if n in names)
mpl.rcParams.update({"font.family": FONT, "axes.unicode_minus": False, "svg.fonttype": "path"})
BG, TX, SUB = "#FFF8FA", "#2B1620", "#6B5560"
MM = 1/25.4
W, H = 60.0, 45.0           # mm, 인쇄 크기
FS = 7.0                    # pt, 이 크기에서 7pt 이상
LS = 1.18

def rd(f): return pd.read_csv(os.path.join(SRC, f), encoding="utf-8-sig")
g = rd("agg_서울지방_지역군x기간_종합.csv"); ga = g[g["기간종류"] == "전기간"].set_index("지역군")
rs = rd("agg_보완_서울쏠림_무작위추출.csv"); r0, r3 = rs.iloc[0], rs.iloc[3]
seed = rd("agg_보완_서울쏠림_시드반복.csv")
s0 = seed["지방(비수도권) 전체"]; s3 = seed["지방(비수도권) 접수 바닥 맞춤 & 비미달"]
assert s0.max() == 0 and (s0 == 0).all()
assert int(r3["서울값이하_추출수"]) in set(s3)
se, jb = ga.loc["서울"], ga.loc["지방(비수도권)"]
V = {k: (r["쏠림지수_군내상위10%단지의_접수비중"]*100, int(r["쏠림지수_상위단지수"]), int(r["단지수_일반"]), r["접수비중"]*100)
     for k, r in (("서울", se), ("지방(비수도권)", jb))}
assert abs(V["서울"][0] - 46.4) < .05 and abs(V["지방(비수도권)"][0] - 70.8) < .05      # 분석 결과 문서 값과 대조
assert V["서울"][1:3] == (18, 177) and V["지방(비수도권)"][1:3] == (145, 1448)

fig = plt.figure(figsize=(W*MM, H*MM), dpi=72, facecolor=BG)
rend = fig.canvas.get_renderer()
def y_of(mm): return 1 - mm/H
def put(x, y, s, size=FS, weight="normal", color=TX, ha="left"):
    return fig.text(x/W, y_of(y), s, fontsize=size, fontweight=weight, color=color, ha=ha, va="top", linespacing=LS)
def wrap(s, maxmm):
    out, cur = [], ""
    for ch in s:
        t = fig.text(0, 0, cur + ch, fontsize=FS); w = t.get_window_extent(rend).width / fig.dpi / MM; t.remove()
        if w > maxmm and cur: out.append(cur); cur = ch.lstrip()
        else: cur += ch
    if cur: out.append(cur)
    return out
LH = FS * 25.4/72 * LS      # 한 줄 높이(mm)

put(1.5, 0.8, "군 안 쏠림 지수, 전기간", 7.5, "bold")
put(1.5, 0.8 + LH + .3, "상위 10% 단지의 접수 비중(%), 단지 단위", FS, color=SUB)

ax_top, ax_h = 0.8 + 2*LH + 1.2, 9.0
ax = fig.add_axes([3.0/W, y_of(ax_top + ax_h), 54.0/W, ax_h/H], facecolor=BG)
rows = [("서울", "#96174C", ""), ("지방(비수도권)", "#E7648D", "////")]
for i, (k, col, ht) in enumerate(rows):
    y = 1 - i
    v, top_n, n, share = V[k]
    ax.barh(y, v, height=.34, color=col, edgecolor="#5E0B30" if ht == "" else "#6B2040", hatch=ht, linewidth=.6)
    ax.text(v + 1.5, y, f"{v:.1f}%", va="center", fontsize=FS, color=TX, fontweight="bold")
    lab = f"{k} {top_n}/{n:,}단지, 전국 접수의 {share:.1f}%" if k == "서울" else f"{k} {top_n}/{n:,}단지, 전국 접수의 {share:.1f}%"
    ax.text(0, y + .22, lab, va="bottom", fontsize=FS, color=TX)
ax.set_xlim(0, 100); ax.set_ylim(-.3, 1.65)
ax.set_xticks([0, 50, 100]); ax.set_yticks([])
ax.tick_params(axis="x", labelsize=FS, length=2, pad=1, colors=TX)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#9A8790"); ax.spines["bottom"].set_linewidth(.6)
ax.set_axisbelow(True)

y = ax_top + ax_h + LH + .9
extra = [
    f"지방(비수도권) {int(r0['풀_단지수']):,}단지에서 {int(r0['추출수'])}개씩 {int(r0['추출횟수'])}회 추출:",
    f"{r0['최소']*100:.1f}~{r0['최대']*100:.1f}%(최소~최대), 서울 값 이하 {int(r0['서울값이하_추출수'])}/{int(r0['추출횟수'])}",
    f"(시드 {len(seed)}개 모두 0회, 전기간 값이며 연도별 미적용)",
    f"접수 바닥 맞춘 {int(r3['풀_단지수'])}개 풀: {r3['q2.5']*100:.1f}~{r3['q97.5']*100:.1f}%(2.5~97.5%),",
    f"서울 값 이하 {int(r3['추출횟수'])}회 중 {int(r3['서울값이하_추출수'])}회(시드에 따라 {int(s3.min())}~{int(s3.max())}회)",
    "군 크기·미달 유무에 따라 값이 달라질 수 있다.",
]
for s in extra:
    for ln in wrap(s, 57):
        put(1.5, y, ln, color=TX); y += LH
y += .3
for ln in ["출처: 청약홈 API(수집 2026-12-14)", "공고 2020-02~2026-11"]:
    put(1.5, y, ln, color=SUB); y += LH
print("본문 끝 mm:", round(y, 1), "/", H)
assert y <= H - .5, "넘침"
for ext, kw in (("svg", {}), ("png", {"dpi": 600})):
    fig.savefig(os.path.join(OUT, f"2026-12-14_청약_제안서용_군내쏠림막대_v02.{ext}"), facecolor=BG, **kw)
