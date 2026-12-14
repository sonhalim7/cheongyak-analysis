# 검수 지적 보완 분석. 실행: python -I analysis_보완.py  (약 30초, 시드 20261214)
# 입력: data_2026-12-14_단지_종합사본.csv(읽기만), 이전본_보완전\(열 이름 변경의 원본)
# 출력: agg_보완_*.csv, analysis_보완_log.txt, 이름이 바뀐 agg_점수필터_지역x점수.csv / agg_점수구간별_비율구간지역.csv
import math
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
PREV = OUT / "이전본_보완전"
SEED = 20261214
rng = np.random.default_rng(SEED)
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.append(s)


def save(df, name):
    df.to_csv(OUT / name, index=False, encoding="utf-8-sig"); log(f"[저장] {name}: {len(df):,}행 x {df.shape[1]}열")


def top_share(sel, req, frac=0.10):
    k = max(1, math.ceil(frac * len(sel)))
    idx = np.argsort(-np.asarray(sel, float), kind="stable")[:k]
    return req[idx].sum() / req.sum(), k


def gini(x):
    x = np.sort(np.asarray(x, float)); n = len(x)
    return (2 * np.sum(np.arange(1, n + 1) * x) / (n * x.sum())) - (n + 1) / n


def qs(x):
    x = pd.Series(x).dropna()
    return f"{x.median():.2f} (q25 {x.quantile(.25):.2f}~q75 {x.quantile(.75):.2f}, n={len(x)})"


u = pd.read_csv(OUT / "data_2026-12-14_단지_종합사본.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
for c in ["has_일반", "has_가점", "가점유효_01", "미달_최종"]:
    assert set(u[c]) <= {"True", "False", ""}, c
    u[c] = u[c] == "True"
for c in ["sup", "req1", "rate1", "가점01_최저", "연도"]:
    u[c] = pd.to_numeric(u[c], errors="coerce")
assert u.HOUSE_MANAGE_NO.is_unique and u.has_일반.sum() == 2531 and u.가점유효_01.sum() == 1600
assert u.loc[u.가점유효_01, "가점01_최저"].notna().all() and u.loc[~u.가점유효_01, "가점01_최저"].isna().all()
log(f"=== 0. 로드: {u.shape[0]:,}행 x {u.shape[1]}열, 일반 2,531, 가점 유효 1,600, 키 중복 0, 가점 유효 <-> 최저가점 값 유무 일치")
METRO5 = ["부산", "대구", "광주", "대전", "울산"]
u["군"] = np.select([u.SIDO == "서울", u.SIDO.isin(["경기", "인천"]), u.SIDO.isin(METRO5)], ["서울", "수도권(경기·인천)", "지방 광역시"], "그 외 지방")
u["서울"] = u.SIDO == "서울"
u["지방"] = ~u.SIDO.isin(["서울", "경기", "인천"])  # 비수도권(3분의 지방)
G = u[u.has_일반].copy()


def sets(df):
    return {"서울": df.SIDO == "서울", "수도권(경기·인천)": df.군 == "수도권(경기·인천)", "지방 광역시": df.군 == "지방 광역시",
            "그 외 지방": df.군 == "그 외 지방", "지방(비수도권)": df.지방, "서울 제외 전부": ~df.서울}


# ------------------------------------------------------------ 1. 가점 유효 x 미달
log("\n=== 1. 가점 유효 여부와 미달의 엮임 [일반 단지 2,531]")
rows = []
for name, m in {"전국": G.SIDO.notna(), **sets(G)}.items():
    s = G[m]
    for lab, mm in [("전체", s.SIDO.notna()), ("미달", s.미달_최종), ("비미달", ~s.미달_최종)]:
        t = s[mm]
        rows.append([name, lab, len(t), int(t.가점유효_01.sum()), t.가점유효_01.mean() if len(t) else np.nan,
                     t.loc[t.가점유효_01, "가점01_최저"].median() if t.가점유효_01.any() else np.nan,
                     t.loc[t.가점유효_01, "가점01_최저"].quantile(.25) if t.가점유효_01.any() else np.nan,
                     t.loc[t.가점유효_01, "가점01_최저"].quantile(.75) if t.가점유효_01.any() else np.nan])
A = pd.DataFrame(rows, columns=["지역군", "구분", "일반단지수", "가점유효단지수", "가점유효율", "최저가점_중앙", "최저가점_q25", "최저가점_q75"])
save(A, "agg_보완_가점유효x미달.csv")
print(A.round(3).to_string())
nat = A[A.지역군 == "전국"].set_index("구분")
assert nat.loc["미달", "일반단지수"] == 771 and nat.loc["미달", "가점유효단지수"] == 93
Gv = G[G.가점유효_01]
log(f"  일반 단지 중 가점 유효 {len(Gv):,}(= {len(Gv)}/2,531 {len(Gv)/2531:.1%}); 미달 {nat.loc['미달','가점유효단지수']}/771 = {nat.loc['미달','가점유효율']:.1%}, 비미달 {nat.loc['비미달','가점유효단지수']}/{nat.loc['비미달','일반단지수']} = {nat.loc['비미달','가점유효율']:.1%}")
log(f"  가점 유효 일반 단지 안의 미달 비중: {Gv.미달_최종.mean():.1%} ({int(Gv.미달_최종.sum())}/{len(Gv)}) 대 일반 전체 {G.미달_최종.mean():.1%}")
nov = u[u.has_가점 & ~u.가점유효_01]
log(f"  가점 API에는 있으나 유효 아님(= 가점 없음) {len(nov)}단지 = 일반 {int(nov.has_일반.sum())} + 일반 아님 {int((~nov.has_일반).sum())}; 일반이면서 가점 API에 없는 단지 {int((u.has_일반 & ~u.has_가점).sum())}")
nv_g = G[~G.가점유효_01]
log(f"  가점 유효가 아닌 일반 단지 {len(nv_g)}개 중 미달 {int(nv_g.미달_최종.sum())}({nv_g.미달_최종.mean():.1%}); 가점 유효 일반 단지 {len(Gv)}개 중 미달 {int(Gv.미달_최종.sum())}({Gv.미달_최종.mean():.1%})")

# 점수 필터(전국) 분모의 의미 변화
S = [30, 40, 50, 60, 70]
allv = u[u.가점유효_01]
sens = []
for s_ in S:
    r_all = (allv.가점01_최저 <= s_).mean()
    r_gen = (Gv.가점01_최저 <= s_).mean()
    r_nm = (Gv[~Gv.미달_최종].가점01_최저 <= s_).mean()
    r_m = (Gv[Gv.미달_최종].가점01_최저 <= s_).mean()
    n_ok = (Gv.가점01_최저 <= s_).sum()
    r_assume = (n_ok + int((~G.가점유효_01 & G.미달_최종).sum())) / (len(Gv) + int((~G.가점유효_01 & G.미달_최종).sum()))
    sens.append([s_, len(allv), r_all, len(Gv), r_gen, len(Gv) - int(Gv.미달_최종.sum()), r_nm, int(Gv.미달_최종.sum()), r_m, r_assume])
SENS = pd.DataFrame(sens, columns=["내점수", "가점유효_전체_n", "비율_가점유효전체", "가점유효_일반_n", "비율_가점유효_일반", "비미달_n", "비율_비미달만", "미달_n", "비율_미달만", "비율_가정(가점없는 미달단지를 어떤 점수로도 붙는 것으로 계산)"])
save(SENS, "agg_보완_점수필터_분모민감도.csv")
print(SENS.round(3).to_string())

log("\n  [1-b] 33개: 가점 유효인데 일반 경쟁률 단지에 없음")
x33 = u[u.가점유효_01 & ~u.has_일반]
log(f"  {len(x33)}단지; 분양구분 {x33.HOUSE_DTL_SECD_NM.value_counts().to_dict()}; 군 {x33.군.value_counts().to_dict()}")
rows = []
for name, m in sets(u).items():
    sub = u[m]
    a = sub[sub.가점유효_01]; b = a[a.has_일반]
    rows.append([name, len(a), len(b), len(a) - len(b), a.가점01_최저.median(), a.가점01_최저.quantile(.25), a.가점01_최저.quantile(.75),
                 b.가점01_최저.median(), b.가점01_최저.quantile(.25), b.가점01_최저.quantile(.75)])
GS = pd.DataFrame(rows, columns=["지역군", "가점집합_n", "일반겹침_n", "일반에_없는_n", "가점집합_중앙", "가점집합_q25", "가점집합_q75", "일반겹침_중앙", "일반겹침_q25", "일반겹침_q75"])
save(GS, "agg_보완_군별_가점집합vs일반.csv")
print(GS.round(2).to_string())

log("\n  [1-c] 서울 대 지방 가점 중앙, 선택 집합별(방향 확인)")
chk = []
for lab, mk in [("가점 유효 전부(기존)", lambda d: d.가점유효_01), ("일반 겹침만", lambda d: d.가점유효_01 & d.has_일반),
                ("일반 겹침 & 비미달만", lambda d: d.가점유효_01 & d.has_일반 & ~d.미달_최종)]:
    se = u[mk(u) & u.서울].가점01_최저; ji = u[mk(u) & u.지방].가점01_최저
    chk.append([lab, len(se), se.median(), len(ji), ji.median(), se.median() - ji.median()])
    log(f"  {lab}: 서울 {se.median():.1f}(n={len(se)}) 대 지방(비수도권) {ji.median():.1f}(n={len(ji)}), 차 {se.median()-ji.median():.1f}")
save(pd.DataFrame(chk, columns=["선택집합", "서울_n", "서울_가점중앙", "지방_n", "지방_가점중앙", "차(점)"]), "agg_보완_서울지방_가점_선택집합별.csv")
ji_m = Gv[Gv.지방 & Gv.미달_최종].가점01_최저; ji_n = Gv[Gv.지방 & ~Gv.미달_최종].가점01_최저
log(f"  지방(비수도권) 가점 유효 일반 단지 안: 미달 {qs(ji_m)} 대 비미달 {qs(ji_n)}")
log(f"  지방(비수도권) 일반 1,448 중 가점 유효 {int(G[G.지방].가점유효_01.sum())}({G[G.지방].가점유효_01.mean():.1%}), 서울 {int(G[G.서울].가점유효_01.sum())}/{int(G.서울.sum())}({G[G.서울].가점유효_01.mean():.1%})")

# ------------------------------------------------------------ 2. 점수 필터 구성 효과
log("\n=== 2. 점수 필터 '최근 하락'의 지역 구성 효과 [가점 유효 단지 1,600]")
allv = allv.copy()
allv["최근"] = allv.연도 >= 2024
assert allv.최근.sum() == 458
rows = []
def rate(d, s_): return (d.가점01_최저 <= s_).mean() if len(d) else np.nan
periods = {"전기간": allv, "2020~2023": allv[~allv.최근], "2024~2026(최근)": allv[allv.최근]}
for pn, d in periods.items():
    for rn, dd in [("전체", d), ("서울", d[d.서울]), ("비서울", d[~d.서울])]:
        rows.append([pn, rn, len(dd), len(dd) / len(d)] + [rate(dd, s_) for s_ in S])
CE = pd.DataFrame(rows, columns=["기간", "지역", "가점유효단지수", "기간내_비중"] + [f"비율_{s_}점" for s_ in S])
save(CE, "agg_보완_점수필터_구성효과.csv")
print(CE.round(3).to_string())
# 표준화: 최근 비율을 다른 기간의 서울 비중으로 맞춤
std_rows = []
for s_ in S:
    r = {}
    for base, bd in [("전기간 구성", periods["전기간"]), ("2020~2023 구성", periods["2020~2023"])]:
        w = bd.서울.mean()
        rec = periods["2024~2026(최근)"]
        r[base] = w * rate(rec[rec.서울], s_) + (1 - w) * rate(rec[~rec.서울], s_)
    std_rows.append([s_, rate(periods["전기간"], s_), rate(periods["2020~2023"], s_), rate(periods["2024~2026(최근)"], s_), r["전기간 구성"], r["2020~2023 구성"]])
STD = pd.DataFrame(std_rows, columns=["내점수", "전기간", "2020~2023", "최근(관측)", "최근을_전기간_서울비중으로_맞춤", "최근을_2020~2023_서울비중으로_맞춤"])
save(STD, "agg_보완_점수필터_표준화.csv")
print(STD.round(4).to_string())
r50 = STD[STD.내점수 == 50].iloc[0]
log(f"  50점: 전기간 {r50['전기간']:.1%}, 2020~2023 {r50['2020~2023']:.1%}, 최근 {r50['최근(관측)']:.1%}; 최근을 전기간 서울 비중({periods['전기간'].서울.mean():.1%})으로 맞추면 {r50['최근을_전기간_서울비중으로_맞춤']:.1%}, 2020~2023 비중({periods['2020~2023'].서울.mean():.1%})으로 맞추면 {r50['최근을_2020~2023_서울비중으로_맞춤']:.1%}")
log(f"  서울 가점 유효 단지: 전기간 {int(periods['전기간'].서울.sum())}/{len(periods['전기간'])}, 2020~2023 {int(periods['2020~2023'].서울.sum())}/{len(periods['2020~2023'])}, 최근 {int(periods['2024~2026(최근)'].서울.sum())}/{len(periods['2024~2026(최근)'])}")

# ------------------------------------------------------------ 3. 서울 쏠림 견고성
log("\n=== 3. 서울의 군내 쏠림 견고성 [서울 일반 177단지]")
se = G[G.서울]; ji = G[G.지방]
ts, k = top_share(se.req1.values, se.req1.values)
log(f"  서울 접수 상위 10%: {k}단지 = 서울 접수의 {ts:.1%}; 지니 {gini(se.req1.values):.3f}; 접수 최소 {se.req1.min():.0f}, 중앙 {se.req1.median():.0f}; 지방(비수도권) 접수 최소 {ji.req1.min():.0f}, 접수 0건 {int((ji.req1==0).sum())}단지, 지방 접수 65 이상 {int((ji.req1>=65).sum())}/{len(ji)}")
top = se.sort_values("req1", ascending=False).head(k)
log(f"  상위 {k}단지 자치구: {top.SIGUNGU_CITY.value_counts().to_dict()}")
g3 = se[se.SIGUNGU_CITY.isin(["강남구", "서초구", "송파구"])]
log(f"  강남3구 {len(g3)}단지({len(g3)/len(se):.1%}) = 서울 접수의 {g3.req1.sum()/se.req1.sum():.1%}, 공급의 {g3.sup.sum()/se.sup.sum():.1%}; 서초구 {int((se.SIGUNGU_CITY=='서초구').sum())}단지, 서초구 접수 비중 {se[se.SIGUNGU_CITY=='서초구'].req1.sum()/se.req1.sum():.1%}")
g3x = se[~se.SIGUNGU_CITY.isin(["강남구", "서초구", "송파구"])]
log(f"  강남3구 제외 서울 {len(g3x)}단지: 군내 쏠림 지수 {top_share(g3x.req1.values, g3x.req1.values)[0]:.1%}, 지니 {gini(g3x.req1.values):.3f}")


def draws(pool, n, nd=500, label=""):
    v = pool.req1.values; res = np.empty(nd)
    for i in range(nd):
        idx = rng.choice(len(v), size=n, replace=False)
        res[i] = top_share(v[idx], v[idx])[0]
    log(f"  {label}: {len(pool)}단지에서 {n}개 무작위 {nd}회 -> 상위 10% 접수 비중 최소~최대 {res.min():.1%}~{res.max():.1%}, 2.5~97.5% {np.quantile(res,.025):.1%}~{np.quantile(res,.975):.1%}, 중앙 {np.median(res):.1%}; 서울 {ts:.1%}보다 낮은 추출 {int((res<=ts).sum())}/{nd}")
    return [label, len(pool), n, nd, res.min(), np.quantile(res, .025), np.median(res), np.quantile(res, .975), res.max(), int((res <= ts).sum())]


dr = [draws(ji, 177, 500, "지방(비수도권) 전체"),
      draws(ji[~ji.미달_최종], 177, 500, "지방(비수도권) 비미달만"),
      draws(ji[ji.req1 >= se.req1.min()], 177, 500, f"지방(비수도권) 접수 {se.req1.min():.0f}건 이상만(서울 접수 최소와 바닥 맞춤)"),
      draws(ji[ji.req1 >= se.req1.min()][~ji[ji.req1 >= se.req1.min()].미달_최종], 177, 500, "지방(비수도권) 접수 바닥 맞춤 & 비미달")]
DR = pd.DataFrame(dr, columns=["풀", "풀_단지수", "추출수", "추출횟수", "최소", "q2.5", "중앙", "q97.5", "최대", "서울값이하_추출수"])
DR["서울_상위10%접수비중"] = ts
save(DR, "agg_보완_서울쏠림_무작위추출.csv")
rows = []
for sd, d in G.groupby("SIDO"):
    t, kk = top_share(d.req1.values, d.req1.values)
    rows.append([sd, len(d), kk, t, d.req1.min(), gini(d.req1.values), "30 미만" if len(d) < 30 else ""])
SD = pd.DataFrame(rows, columns=["시도", "일반단지수", "상위10%단지수", "군내쏠림지수", "접수_최소", "접수_지니", "표본"]).sort_values("군내쏠림지수")
save(SD, "agg_보완_시도별_군내쏠림.csv")
print(SD.round(3).to_string())
log(f"  시도별 17곳 중 서울 {SD.군내쏠림지수.iloc[0]:.1%}가 최저인가: {SD.시도.iloc[0]}; 다음 {SD.시도.iloc[1]} {SD.군내쏠림지수.iloc[1]:.1%}, {SD.시도.iloc[2]} {SD.군내쏠림지수.iloc[2]:.1%}")

# ------------------------------------------------------------ 4. 이상치 3건 제외
log("\n=== 4. 이상치 확인 후보 3건 제외 [일반 2,531 -> 2,528]")
lr = np.log10(G.rate1 + 0.1); q1, q3 = lr.quantile(.25), lr.quantile(.75); fence = q3 + 1.5 * (q3 - q1)
out3 = G[lr > fence]
log(f"  경계 경쟁률 {10**fence-0.1:.0f}, 후보 {len(out3)}개: " + "; ".join(f"{r.HOUSE_NM}({r.SIDO} {r.공고일}, 공급 {r.sup:.0f}, 접수 {r.req1:.0f})" for r in out3.itertuples()))
assert len(out3) == 3
rows = []
for tag, d in [("포함(기존)", G), ("3건 제외", G.drop(out3.index))]:
    R, S_ = d.req1.sum(), d.sup.sum()
    for name, m in sets(d).items():
        s = d[m]
        sh = s.req1.sum() / R; sp = s.sup.sum() / S_
        rows.append([tag, name, len(s), sh, sp, sh / sp, s.rate1.median(), top_share(s.req1.values, s.req1.values)[0]])
OD = pd.DataFrame(rows, columns=["구분", "지역군", "일반단지수", "접수비중", "공급비중", "비중비", "경쟁률_중앙", "군내쏠림지수"])
save(OD, "agg_보완_이상치3건제외.csv")
print(OD.round(3).to_string())
a = OD[OD.구분 == "포함(기존)"].set_index("지역군"); b = OD[OD.구분 == "3건 제외"].set_index("지역군")
log(f"  서울 비중비 {a.loc['서울','비중비']:.2f} -> {b.loc['서울','비중비']:.2f}; 그 외 지방 {a.loc['그 외 지방','비중비']:.2f} -> {b.loc['그 외 지방','비중비']:.2f}; 서울/그 외 지방 비 {a.loc['서울','비중비']/a.loc['그 외 지방','비중비']:.2f} -> {b.loc['서울','비중비']/b.loc['그 외 지방','비중비']:.2f}; 서울/지방(비수도권) 비 {a.loc['서울','비중비']/a.loc['지방(비수도권)','비중비']:.2f} -> {b.loc['서울','비중비']/b.loc['지방(비수도권)','비중비']:.2f}")
log(f"  군내 쏠림 지수 서울 {a.loc['서울','군내쏠림지수']:.1%} -> {b.loc['서울','군내쏠림지수']:.1%}; 그 외 지방 {a.loc['그 외 지방','군내쏠림지수']:.1%} -> {b.loc['그 외 지방','군내쏠림지수']:.1%}; 지방(비수도권) {a.loc['지방(비수도권)','군내쏠림지수']:.1%} -> {b.loc['지방(비수도권)','군내쏠림지수']:.1%}")
log(f"  경쟁률 중앙 비 서울/지방(비수도권) {a.loc['서울','경쟁률_중앙']/a.loc['지방(비수도권)','경쟁률_중앙']:.1f} -> {b.loc['서울','경쟁률_중앙']/b.loc['지방(비수도권)','경쟁률_중앙']:.1f}; 서울/서울 제외 전부 {a.loc['서울','경쟁률_중앙']/a.loc['서울 제외 전부','경쟁률_중앙']:.1f} -> {b.loc['서울','경쟁률_중앙']/b.loc['서울 제외 전부','경쟁률_중앙']:.1f}")

# ------------------------------------------------------------ 5. 인천
log("\n=== 5. 인천 SIGUNGU_CITY 원문 보존 확인")
ic = u[u.SIDO == "인천"]
log(f"  SIDO=인천 단지 {len(ic)}(일반 {int(ic.has_일반.sum())}); SIGUNGU_CITY 값 종류 {ic.SIGUNGU_CITY.nunique()}(빈칸 {int((ic.SIGUNGU_CITY=='').sum())}); 지역시 값 {ic.지역시.unique().tolist()}")
nonic = u[u.SIDO != "인천"]
log(f"  인천 외 지역시 == SIDO+' '+SIGUNGU_CITY 불일치(지역 확인 안 됨 제외): {int(((nonic.지역시 != nonic.SIDO + ' ' + nonic.SIGUNGU_CITY) & (nonic.지역시 != '지역 확인 안 됨')).sum())}")

# ------------------------------------------------------------ 6. 이름 변경(점수 필터·구간 파일)
log("\n=== 6. 열 이름·파일 이름 변경 (원본은 이전본_보완전에 보존)")
COLMAP = {"과거단지_내점수이상_비율": "과거단지중_최저당첨가점이_내점수이하인_비율",
          "내점수이상이었던_단지수": "최저당첨가점이_내점수이하인_단지수",
          "과거주택형_내점수이상_비율": "과거주택형중_최저당첨가점이_내점수이하인_비율",
          "내점수이상이었던_주택형수": "최저당첨가점이_내점수이하인_주택형수",
          "유효단지수": "가점유효_과거단지수", "유효주택형수": "가점유효_과거주택형수"}
f0 = pd.read_csv(PREV / "agg_점수필터_지역x점수.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
assert all(c in f0.columns for c in COLMAP)
f1 = f0.rename(columns=COLMAP)
save(f1, "agg_점수필터_지역x점수.csv")
assert f1.shape == f0.shape and (f1.values == f0.values).all()
LABMAP = {"높음": "하한점수에서_절반이상", "중간": "상한점수에서_절반이상", "낮음": "상한점수에서도_절반미만", "해당 없음(표본 적음)": "해당 없음(표본 적음)"}
b0 = pd.read_csv(PREV / "agg_점수구간별_가능지역.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
assert set(b0.구분) <= set(LABMAP), set(b0.구분)
b1 = b0.rename(columns={"구분": "비율구간", "유효단지수": "가점유효_과거단지수", "하한점수_비율": "하한점수에서_과거단지_비율", "상한점수_비율": "상한점수에서_과거단지_비율"})
b1["비율구간"] = b1["비율구간"].map(LABMAP)
save(b1, "agg_점수구간별_비율구간지역.csv")
(OUT / "agg_점수구간별_가능지역.csv").unlink(missing_ok=True)
cm = [["agg_점수필터_지역x점수.csv", "열", k, v] for k, v in COLMAP.items()]
cm += [["agg_점수구간별_가능지역.csv -> agg_점수구간별_비율구간지역.csv", "열", "구분", "비율구간"],
       ["agg_점수구간별_가능지역.csv -> agg_점수구간별_비율구간지역.csv", "열", "유효단지수", "가점유효_과거단지수"],
       ["agg_점수구간별_가능지역.csv -> agg_점수구간별_비율구간지역.csv", "열", "하한점수_비율", "하한점수에서_과거단지_비율"],
       ["agg_점수구간별_가능지역.csv -> agg_점수구간별_비율구간지역.csv", "열", "상한점수_비율", "상한점수에서_과거단지_비율"]]
cm += [["agg_점수구간별_가능지역.csv -> agg_점수구간별_비율구간지역.csv", "값(구분 -> 비율구간)", k, v] for k, v in LABMAP.items() if k != "해당 없음(표본 적음)"]
cm += [["agg_점수구간별_가능지역.csv -> agg_점수구간별_비율구간지역.csv", "파일 이름", "agg_점수구간별_가능지역.csv", "agg_점수구간별_비율구간지역.csv"]]
save(pd.DataFrame(cm, columns=["파일", "종류", "이전", "이후"]), "agg_보완_이름대응표.csv")
log("  점수 필터 값(행·열 수·모든 칸 값)은 그대로, 이름만 변경(assert 통과)")

# ------------------------------------------------------------ 6-b. 재검수 보완: 가점 유효율의 기간 변화, 시드 반복
log("\n=== 6-b. 가점 유효율의 기간 변화 [일반 단지]")
G["최근"] = G.연도 >= 2024
rows = []
for pn, d in [("2020~2023", G[~G.최근]), ("2024~2026", G[G.최근])]:
    v = d[d.가점유효_01]
    rows.append([pn, len(d), len(v), len(v) / len(d), d.미달_최종.mean(), v.미달_최종.mean(), len(v[v.미달_최종]),
                 (v[v.미달_최종].가점01_최저 <= 50).mean() if v.미달_최종.any() else np.nan, (v[~v.미달_최종].가점01_최저 <= 50).mean()])
VR = pd.DataFrame(rows, columns=["기간", "일반단지수", "가점유효_일반", "가점유효율", "미달단지비율(일반 전체)", "가점유효단지_안_미달비중", "가점유효_미달단지수", "50점비율_미달만", "50점비율_비미달만"])
save(VR, "agg_보완_가점유효율_기간별.csv"); print(VR.round(3).to_string())
for _, r in VR.iterrows(): log(f"  {r['기간']}: 일반 {int(r['일반단지수'])}, 가점 유효 {int(r['가점유효_일반'])}({r['가점유효율']:.1%}), 미달 비율 {r['미달단지비율(일반 전체)']:.1%}, 가점 유효 안 미달 비중 {r['가점유효단지_안_미달비중']:.1%}")
Gv2 = G[G.가점유효_01].copy(); Gv2["셀"] = np.where(Gv2.서울, "서울", np.where(Gv2.미달_최종, "비서울 미달", "비서울 비미달"))
Gv2["셀1"] = np.where(Gv2.미달_최종, "미달", "비미달")
st_rows = []
for s_ in [30, 40, 50, 60, 70]:
    pri, rec = Gv2[~Gv2.최근], Gv2[Gv2.최근]
    obs_p, obs_r = (pri.가점01_최저 <= s_).mean(), (rec.가점01_최저 <= s_).mean()
    out = [s_, obs_p, obs_r]
    for col in ["셀1", "셀"]:
        w = pri[col].value_counts(normalize=True); rr = rec.groupby(col).가점01_최저.apply(lambda x: (x <= s_).mean())
        out.append(sum(w[c] * rr[c] for c in w.index if c in rr.index) / sum(w[c] for c in w.index if c in rr.index))
    # 비서울만(30점 하락 확인): 미달 비중 맞춤
    pn_, rn_ = pri[~pri.서울], rec[~rec.서울]
    w = pn_["셀1"].value_counts(normalize=True); rr = rn_.groupby("셀1").가점01_최저.apply(lambda x: (x <= s_).mean())
    out += [(pn_.가점01_최저 <= s_).mean(), (rn_.가점01_최저 <= s_).mean(), sum(w[c] * rr[c] for c in w.index)]
    st_rows.append(out)
SV = pd.DataFrame(st_rows, columns=["내점수", "2020~23_관측(일반 겹침)", "최근_관측(일반 겹침)", "최근을_2020~23_미달비중으로_맞춤", "최근을_2020~23_서울·미달 구성으로_맞춤", "비서울_2020~23", "비서울_최근", "비서울_최근을_2020~23_미달비중으로_맞춤"])
save(SV, "agg_보완_점수필터_가점유효율표준화.csv"); print(SV.round(4).to_string())
log("  가점 유효 일반 단지 기준, 2020~23 구성(미달 비중, 서울 여부)으로 맞춘 최근 비율: " + "; ".join(f"{int(r.iloc[0])}점 관측 {r.iloc[1]:.1%} -> {r.iloc[2]:.1%}, 미달 비중 맞춤 {r.iloc[3]:.1%}, 서울·미달 맞춤 {r.iloc[4]:.1%}" for _, r in SV.iterrows()))

log("\n  [6-b2] 무작위 추출 시드 반복 (서울 46.4% 이하인 추출 수 / 500)")
pools = [("지방(비수도권) 전체", ji), ("지방(비수도권) 비미달만", ji[~ji.미달_최종]), (f"지방(비수도권) 접수 {se.req1.min():.0f}건 이상만", ji[ji.req1 >= se.req1.min()]),
         ("지방(비수도권) 접수 바닥 맞춤 & 비미달", ji[(ji.req1 >= se.req1.min()) & ~ji.미달_최종])]
sr = []
for sd_seed in [20261214, 20261215, 20261216, 20261217, 20261218, 20261219]:
    g_ = np.random.default_rng(sd_seed)
    row = [sd_seed]
    for nm_, pool in pools:
        v = pool.req1.values; cnt = 0; lo = 1.0
        for _ in range(500):
            idx = g_.choice(len(v), size=177, replace=False); t_ = top_share(v[idx], v[idx])[0]; cnt += t_ <= ts; lo = min(lo, t_)
        row += [cnt]
    sr.append(row)
SR = pd.DataFrame(sr, columns=["시드"] + [n for n, _ in pools]); save(SR, "agg_보완_서울쏠림_시드반복.csv"); print(SR.to_string())
for c in SR.columns[1:]: log(f"  {c}: 서울 이하 추출 수(시드 6개) {SR[c].tolist()}")

# ------------------------------------------------------------ 7. 핵심수치표.csv (이전본 + 수정 4행 + 추가 7행)
log("\n=== 7. 핵심수치표.csv 갱신 (이전본 42행 -> 50행)")
K0 = pd.read_csv(PREV / "핵심수치표.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
K = K0.copy(); COLS = list(K.columns)
pc = lambda x, d=1: f"{x*100:.{d}f}%"
A_ = A.set_index(["지역군", "구분"])
ji_all = G[G.지방]; ji_no = ji_all[~ji_all.가점유효_01]


def setrow(prefix, **kv):
    m = K[COLS[0]].str.startswith(prefix); assert m.sum() == 1, prefix
    for k, v in kv.items(): K.loc[m, k] = v


r50 = SENS[SENS.내점수 == 50].iloc[0]
setrow("전국 단지 최저 당첨가점(해당지역, 가점제) 중앙", **{COLS[2]: "1600단지(일반 단지와 겹치는 1,567)",
       COLS[3]: f"q25 27.0, q75 48.0, p10 20.0, p90 57.0; 가점 유효율 미달 단지 {pc(A_.loc[('전국','미달'),'가점유효율'])} 대 비미달 {pc(A_.loc[('전국','비미달'),'가점유효율'])}"})
setrow("서울/지방(비수도권), 서울/서울 제외 전부", **{COLS[1]: "34.6배(지방 비수도권 대비) / 21.1배(서울 제외 전부 대비), 범위 21.1~34.6배"})
setrow("단지 최저 당첨가점 중앙 서울 / 지방(비수도권) / 수도권", **{COLS[2]: f"171 / 811 / 618단지(일반 겹침 171 / 805 / 591; 가점 유효율 서울 {pc(A_.loc[('서울','전체'),'가점유효율'])}, 지방(비수도권) {pc(A_.loc[('지방(비수도권)','전체'),'가점유효율'])})",
       COLS[3]: K.loc[K[COLS[0]].str.startswith("단지 최저 당첨가점 중앙 서울"), COLS[3]].iloc[0] + f"; 서로 다른 선택 집합(지방 가점 있는 미달 {int(A_.loc[('지방(비수도권)','미달'),'가점유효단지수'])}개 중앙 {A_.loc[('지방(비수도권)','미달'),'최저가점_중앙']:.1f}(IQR {A_.loc[('지방(비수도권)','미달'),'최저가점_q25']:.1f}~{A_.loc[('지방(비수도권)','미달'),'최저가점_q75']:.1f}) 대 비미달 {int(A_.loc[('지방(비수도권)','비미달'),'가점유효단지수'])}개 {A_.loc[('지방(비수도권)','비미달'),'최저가점_중앙']:.1f}({A_.loc[('지방(비수도권)','비미달'),'최저가점_q25']:.1f}~{A_.loc[('지방(비수도권)','비미달'),'최저가점_q75']:.1f})로 구간이 많이 겹치고 수도권은 미달·비미달 모두 {A_.loc[('수도권(경기·인천)','미달'),'최저가점_중앙']:.1f}; 격차 과소 여부는 근거가 약한 가설), 일반 겹침·비미달만 서울 54.0 대 지방 {chk[2][4]:.1f}"})
sd_ = SD.set_index("시도"); d0, d3 = DR.iloc[0], DR.iloc[3]
setrow("군내 쏠림 지수(군 안 접수 상위 10% 단지의 접수 비중)", **{COLS[3]: K.loc[K[COLS[0]].str.startswith("군내 쏠림 지수"), COLS[3]].iloc[0]
       + f"; 서울은 군 안에서 지방보다 덜 치우친 쪽(지방 {int(d0.풀_단지수):,}단지에서 {int(d0.추출수)}개 {int(d0.추출횟수)}회 무작위 추출 시 {pc(d0['q2.5'])}~{pc(d0['q97.5'])}, 서울 이하 {int(d0.서울값이하_추출수)}/{int(d0.추출횟수)}, 시드 6개 {SR.iloc[:,1].min()}~{SR.iloc[:,1].max()}/500), 서울 안 강남3구 25단지가 서울 접수의 39.2%"})
new_rows = []
def addrow(*v): new_rows.append(dict(zip(COLS, v)))
cs, ce = CE.set_index(["기간", "지역"]), STD.set_index("내점수")
addrow("전국 50점에서 최저 당첨가점이 내 점수 이하인 과거 단지의 비율", f"{pc(r50['비율_가점유효전체'])}(2020~23 {pc(cs.loc[('2020~2023','전체'),'비율_50점'])} -> 최근 {pc(cs.loc[('2024~2026(최근)','전체'),'비율_50점'])})", "1,600단지(2020~23 1,142, 최근 458)",
       f"가점 유효 단지 중 서울 비중 {pc(cs.loc[('2020~2023','서울'),'기간내_비중'])}(2020~23) -> {pc(cs.loc[('2024~2026(최근)','서울'),'기간내_비중'])}(최근); 비서울 {pc(cs.loc[('2020~2023','비서울'),'비율_50점'])} -> {pc(cs.loc[('2024~2026(최근)','비서울'),'비율_50점'])}, 서울 {pc(cs.loc[('2020~2023','서울'),'비율_50점'])} -> {pc(cs.loc[('2024~2026(최근)','서울'),'비율_50점'])}; 최근을 2020~23 서울 비중으로 맞추면 {pc(ce.loc[50,'최근을_2020~2023_서울비중으로_맞춤'])}; 일반 단지 가점 유효율 {pc(VR.가점유효율.iloc[0])} -> {pc(VR.가점유효율.iloc[1])}(분모 선택 변화 가능성은 미검증)",
       "전기간·2020~23·2024~26", "단지(최저 당첨가점 <= 내 점수인 과거 단지의 비율, 당첨 확률 아님)", "agg_보완_점수필터_구성효과.csv, agg_보완_점수필터_표준화.csv, agg_점수필터_지역x점수.csv")
addrow("전국 50점 비율의 분모별 값(가점 유효 전체 / 일반 겹침 / 비미달만 / 미달만 / 가점 없는 미달 단지를 모두 붙는 것으로 가정)", " / ".join(pc(r50[c]) for c in ["비율_가점유효전체", "비율_가점유효_일반", "비율_비미달만", "비율_미달만"]) + f" / {pc(r50.iloc[9])}(가정 계산)",
       f"{int(r50.가점유효_전체_n):,} / {int(r50.가점유효_일반_n):,} / {int(r50.비미달_n):,} / {int(r50.미달_n)}단지", "미달 단지 대부분이 분모에서 빠져 있어 '전체 단지 중 50점으로 붙은 비율'이 아님", "전기간", "단지", "agg_보완_점수필터_분모민감도.csv")
addrow("가점 유효율: 일반 단지 중 미달 / 비미달", f"{pc(A_.loc[('전국','미달'),'가점유효율'])} / {pc(A_.loc[('전국','비미달'),'가점유효율'])}", "93/771 / 1,474/1,760단지",
       f"가점 유효 일반 단지 1,567 중 미달 비중 {pc(Gv.미달_최종.mean())}(일반 전체 {pc(G.미달_최종.mean())}); 가점 없는 일반 단지 964 중 미달 678({pc(678/964)})", "전기간", "단지", "agg_보완_가점유효x미달.csv")
addrow("가점 유효율 서울 / 지방(비수도권)", f"{pc(A_.loc[('서울','전체'),'가점유효율'])} / {pc(A_.loc[('지방(비수도권)','전체'),'가점유효율'])}", "171/177 / 805/1,448단지(일반 단지 기준)",
       f"지방 가점 없는 {len(ji_no)}단지 중 미달 {int(ji_no.미달_최종.sum())}({pc(ji_no.미달_최종.mean())}); 비미달 안에서는 서울 {pc(A_.loc[('서울','비미달'),'가점유효율'])} 대 지방 {pc(A_.loc[('지방(비수도권)','비미달'),'가점유효율'])}", "전기간", "단지", "agg_보완_가점유효x미달.csv")
addrow("가점 유효 단지 중 일반 경쟁률 단지에 없는 단지", f"{len(x33)}개(전부 민간사전청약)", "가점 유효 1,600단지",
       "수도권(경기·인천) 27, 지방 광역시 4, 그 외 지방 2; 군별 가점 집합 대 일반 겹침: 수도권 618 대 591(중앙 35.0 대 34.0), 지방(비수도권) 811 대 805(32.0 대 32.0), 서울 171 대 171", "전기간", "단지", "agg_보완_군별_가점집합vs일반.csv")
addrow("서울 접수 상위 10% 단지 / 강남3구의 서울 접수 비중, 서울 군내 쏠림 지수 견고성", f"{pc(ts)}(상위 {k}단지) / {pc(g3.req1.sum()/se.req1.sum())}(25단지, 서울 단지의 {pc(len(g3)/len(se))})", "서울 177단지",
       f"서초구 5단지가 상위 {k}에 포함, 지니 {gini(se.req1.values):.2f}; 지방(비수도권) 무작위 177개 500회 {pc(d0['q2.5'])}~{pc(d0['q97.5'])}(최소~최대 {pc(d0['최소'])}~{pc(d0['최대'])}), 서울 이하 {int(d0.서울값이하_추출수)}/500(시드 6개 {SR.iloc[:,1].min()}~{SR.iloc[:,1].max()}); 시도 17곳 중 서울 최저(대전 {pc(sd_.loc['대전','군내쏠림지수'])}, 세종 {pc(sd_.loc['세종','군내쏠림지수'])}(20단지), 경남 {pc(sd_.loc['경남','군내쏠림지수'])}, 인천 {pc(sd_.loc['인천','군내쏠림지수'])}); 접수 {se.req1.min():.0f}건 이상·비미달만으로 맞춘 지방 추출은 {pc(d3['q2.5'])}~{pc(d3['q97.5'])}(서울 이하 {int(d3.서울값이하_추출수)}/500, 시드 6개 {SR.iloc[:,4].min()}~{SR.iloc[:,4].max()}/500)",
       "전기간", "단지(1순위 접수)", "agg_보완_서울쏠림_무작위추출.csv, agg_보완_시도별_군내쏠림.csv")
oa, ob = OD[OD.구분 == "포함(기존)"].set_index("지역군"), OD[OD.구분 == "3건 제외"].set_index("지역군")
addrow("일반 단지 가점 유효율의 기간 변화(2020~23 -> 2024~26)", f"{pc(VR.가점유효율.iloc[0])} -> {pc(VR.가점유효율.iloc[1])}", f"{VR.가점유효_일반.iloc[0]:,}/{VR.일반단지수.iloc[0]:,} -> {VR.가점유효_일반.iloc[1]}/{VR.일반단지수.iloc[1]}단지",
       f"일반 단지 미달 비율 {pc(VR.iloc[0,4])} -> {pc(VR.iloc[1,4])}, 가점 유효 단지 안 미달 비중 {pc(VR.iloc[0,5])} -> {pc(VR.iloc[1,5])}; 2020~23 미달 비중으로 맞춘 최근 50점 비율 {pc(SV.iloc[2,3])}(관측 {pc(SV.iloc[2,2])}), 서울·미달 구성으로 맞추면 {pc(SV.iloc[2,4])}; 비서울 30점 하락의 분모 선택 변화 가능성은 미검증", "2020~23 / 2024~26", "단지", "agg_보완_가점유효율_기간별.csv, agg_보완_점수필터_가점유효율표준화.csv")
addrow("이상치 확인 후보 3건(서초 2024-05, 세종 2건) 제외 시 변화", f"서울 비중비 {oa.loc['서울','비중비']:.2f} -> {ob.loc['서울','비중비']:.2f}, 그 외 지방 {oa.loc['그 외 지방','비중비']:.2f} -> {ob.loc['그 외 지방','비중비']:.2f}(서울/그 외 지방 비 {oa.loc['서울','비중비']/oa.loc['그 외 지방','비중비']:.2f} -> {ob.loc['서울','비중비']/ob.loc['그 외 지방','비중비']:.2f})", "일반 2,531 -> 2,528단지(서울 177 -> 176, 그 외 지방 862 -> 860)",
       f"군내 쏠림 지수 서울 {pc(oa.loc['서울','군내쏠림지수'])} -> {pc(ob.loc['서울','군내쏠림지수'])}, 그 외 지방 {pc(oa.loc['그 외 지방','군내쏠림지수'])} -> {pc(ob.loc['그 외 지방','군내쏠림지수'])}, 지방(비수도권) {pc(oa.loc['지방(비수도권)','군내쏠림지수'])} -> {pc(ob.loc['지방(비수도권)','군내쏠림지수'])}; 경쟁률 중앙 비 서울/지방(비수도권) {oa.loc['서울','경쟁률_중앙']/oa.loc['지방(비수도권)','경쟁률_중앙']:.1f} -> {ob.loc['서울','경쟁률_중앙']/ob.loc['지방(비수도권)','경쟁률_중앙']:.1f}", "전기간", "단지", "agg_보완_이상치3건제외.csv")
setrow("제주 제주시 경쟁률 중앙 / 최저가점 중앙", **{COLS[1]: "0.40 / 41.0"})
K = pd.concat([K, pd.DataFrame(new_rows)], ignore_index=True)
assert K.shape == (50, 7) and len(K0) == 42
save(K, "핵심수치표.csv")
log("  수정 4행(최저가점 중앙, 경쟁률 비, 서울/지방 가점, 군내 쏠림) + 추가 8행, 제주시 자릿수 정정")

(OUT / "analysis_보완_log.txt").write_text("\n".join(LOG), encoding="utf-8")
