"""청약 분석 2번(쏠림/미달)·4번(연령) 1차. 원본 CSV는 읽기만 하고 수정하지 않는다.
실행: python -I analysis_1차.py  -> 같은 폴더에 사본/집계 CSV와 analysis_log.txt 생성
"""
import re, sys, io
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

SRC = Path(__file__).resolve().parents[2] / "collect" / "applyhome_api"
OUT = Path(__file__).resolve().parent
P = "data_2026-12-14_"
LOG = io.StringIO()
def say(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.write(s + "\n")
def rd(n): return pd.read_csv(SRC / f"{P}getAPT{n}.csv", dtype=str, encoding="utf-8-sig")
pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 300)

# ---------- 1. 로드 + 뼈대 ----------
cmp_, aps, req, prz = rd("CmpetrtAreaStat"), rd("ApsPrzwnerStat"), rd("ReqstAreaStat"), rd("PrzwnerAreaStat")
reqA, przA = rd("ReqstAgeStat"), rd("PrzwnerAgeStat")
for n, d in [("경쟁률", cmp_), ("가점", aps), ("신청지역", req), ("당첨지역", prz), ("신청연령", reqA), ("당첨연령", przA)]:
    say(f"[로드] {n}: shape={d.shape}, 결측={int(d.isna().sum().sum())}, 월 {d.STAT_DE.min()}~{d.STAT_DE.max()} ({d.STAT_DE.nunique()}개월)")
months = pd.period_range("2020-02", "2026-10", freq="M").strftime("%Y%m")
for n, d in [("경쟁률", cmp_), ("가점", aps), ("신청연령", reqA)]:
    say(f"[월 누락] {n}: {sorted(set(months) - set(d.STAT_DE))}")

# ---------- 2. 경쟁률 파싱 ----------
def parse_rate(s):
    """(숫자, 괄호△여부, △값). '(△1,524)' -> (nan, True, 1524), '1,362.13' -> 1362.13"""
    t = s.strip()
    m = re.fullmatch(r"\((?:△)\s*([\d,\.]+)\)", t)
    if m: return np.nan, True, float(m.group(1).replace(",", ""))
    return float(t.replace(",", "")), False, np.nan

c = cmp_.copy()
for k in ["SPSPLY_HSHLDCO", "SPSPLY_REQ_CNT", "SUPLY_HSHLDCO", "SUPLY_REQ_CNT"]:
    c[k] = pd.to_numeric(c[k].str.replace(",", ""), errors="raise")
n_paren = n_comma = 0
for t, p in [("SPSPLY", "sp"), ("SUPLY", "gn")]:
    raw = c[f"{t}_CMPET_RATE"]
    n_paren += raw.str.contains("△").sum(); n_comma += raw.str.contains(",").sum()
    r = raw.map(parse_rate)
    c[f"{p}_api"] = r.map(lambda x: x[0]); c[f"{p}_tri"] = r.map(lambda x: x[1]); c[f"{p}_triN"] = r.map(lambda x: x[2])
    c[f"{p}_hh"], c[f"{p}_req"] = c[f"{t}_HSHLDCO"], c[f"{t}_REQ_CNT"]
    c[f"{p}_rate"] = np.where(c[f"{p}_hh"] > 0, c[f"{p}_req"] / c[f"{p}_hh"].replace(0, np.nan), np.nan)
    c[f"{p}_short"] = np.where(c[f"{p}_hh"] > 0, (c[f"{p}_hh"] - c[f"{p}_req"]).clip(lower=0), np.nan)
    c[f"{p}_under"] = np.where(c[f"{p}_hh"] > 0, c[f"{p}_req"] < c[f"{p}_hh"], np.nan)
say(f"[파싱] 경쟁률 열 '△' 괄호 {n_paren}칸(특별 {c.sp_tri.sum()}, 일반 {c.gn_tri.sum()}), 쉼표 포함 {n_comma}칸 -> 전부 숫자/플래그로 변환, NaN 잔여(비△) = "
    f"{int(c.loc[~c.sp_tri,'sp_api'].isna().sum() + c.loc[~c.gn_tri,'gn_api'].isna().sum())}")
for p, nm in [("sp", "특별"), ("gn", "일반")]:
    z = (c[f"{p}_hh"] == 0).sum()
    say(f"[공급 0] {nm}공급 공급세대 0 행 {z}개(경쟁률 재계산 불가 -> 분석 제외, 접수건수 합계에는 포함 여부 별도). 같은 행 접수건수>0: {((c[f'{p}_hh']==0)&(c[f'{p}_req']>0)).sum()}")
    ok = c[f"{p}_hh"] > 0
    # △N 이 공급-접수(미달세대)인지 검증
    t = ok & c[f"{p}_tri"]
    say(f"[△ 의미 검증] {nm}: △행 {t.sum()}개 중 △N == 공급세대-접수건수 인 행 {(c.loc[t,f'{p}_triN']==c.loc[t,f'{p}_hh']-c.loc[t,f'{p}_req']).sum()}개, "
        f"△행 중 접수<공급 {(c.loc[t,f'{p}_req']<c.loc[t,f'{p}_hh']).sum()}개, 비△행 중 접수<공급(△ 없이 1 미만) {((ok&~c[f'{p}_tri'])&(c[f'{p}_req']<c[f'{p}_hh'])).sum()}개")
    v = ok & ~c[f"{p}_tri"]
    diff = (c.loc[v, f"{p}_api"] - c.loc[v, f"{p}_rate"]).abs()
    say(f"[재계산 대조] {nm}: 비△ 유효 {v.sum()}행, |API-재계산| 중앙 {diff.median():.4f}, 최대 {diff.max():.4f}, >0.01 인 행 {(diff>0.01).sum()}개, >0.05 {(diff>0.05).sum()}개")
    if (diff > 0.01).any():
        say(c.loc[diff[diff > 0.01].index, ["STAT_DE", "SUBSCRPT_AREA_CODE_NM", f"{p}_hh", f"{p}_req", f"{p}_api", f"{p}_rate"]].to_string())
    z0 = c[(c[f"{p}_hh"] > 0) & (c[f"{p}_api"] == 0)]
    say(f"[0.00 경쟁률 & 공급>0] {nm}: {len(z0)}행")
c["year"] = c.STAT_DE.str[:4].astype(int)
c["AREA"] = c.SUBSCRPT_AREA_CODE_NM
c.drop(columns=["SPSPLY_CMPET_RATE", "SUPLY_CMPET_RATE"]).to_csv(OUT / "data_2026-12-14_경쟁률_파싱사본.csv", index=False, encoding="utf-8-sig")
say(f"[사본] data_2026-12-14_경쟁률_파싱사본.csv {len(c)}행 x {c.shape[1]-2}열 (원본 897행 x 9열; 행 삭제 0, 열 추가: 재계산경쟁률/△플래그/미달세대 등)")

# ---------- 3. 분석 2 ----------
def qs(s): return pd.Series({"n": s.count(), "median": s.median(), "q25": s.quantile(.25), "q75": s.quantile(.75), "min": s.min(), "max": s.max()})
def gini(x):
    x = np.sort(np.asarray(x, float)); n = len(x)
    return (2 * np.arange(1, n + 1) @ x) / (n * x.sum()) - (n + 1) / n if x.sum() > 0 else np.nan

say("\n=== 분석2-A 연도 x 공급유형 (지역-월 행 단위, 재계산 경쟁률) ===")
rows = []
for p, nm in [("sp", "특별"), ("gn", "일반")]:
    for y, g in c[c[f"{p}_hh"] > 0].groupby("year"):
        q = qs(g[f"{p}_rate"]); pooled = g[f"{p}_req"].sum() / g[f"{p}_hh"].sum()
        rows.append(dict(유형=nm, 연도=y, 행수=int(q.n), 경쟁률_중앙=q["median"], q25=q.q25, q75=q.q75, 최대=q["max"], 합산경쟁률=pooled,
                         미달행비율=g[f"{p}_under"].mean(), 미달세대수합=g[f"{p}_short"].sum(), 공급세대합=g[f"{p}_hh"].sum(), 접수합=g[f"{p}_req"].sum()))
yt = pd.DataFrame(rows); say(yt.round(3).to_string(index=False))
yt.round(4).to_csv(OUT / "agg_연도x유형_경쟁률.csv", index=False, encoding="utf-8-sig")

say("\n=== 분석2-B 지역 x 공급유형 (전기간) ===")
rows = []
for p, nm in [("sp", "특별"), ("gn", "일반")]:
    for a, g in c[c[f"{p}_hh"] > 0].groupby("AREA"):
        q = qs(g[f"{p}_rate"])
        rows.append(dict(유형=nm, 지역=a, 월수=int(q.n), 경쟁률_중앙=q["median"], q25=q.q25, q75=q.q75, 합산경쟁률=g[f"{p}_req"].sum() / g[f"{p}_hh"].sum(),
                         미달행비율=g[f"{p}_under"].mean(), 미달세대수합=g[f"{p}_short"].sum(), 공급세대합=g[f"{p}_hh"].sum(), 중앙공급세대=g[f"{p}_hh"].median()))
rt = pd.DataFrame(rows).sort_values(["유형", "경쟁률_중앙"], ascending=[True, False]); say(rt.round(3).to_string(index=False))
rt.round(4).to_csv(OUT / "agg_지역x유형_경쟁률_전기간.csv", index=False, encoding="utf-8-sig")

say("\n=== 분석2-C 쏠림 지표 ===")
# (1) 연도별 지역 접수건수 집중도 (지역 단위 합산). 월 격자가 불완전해 '관측된 행' 기준임.
rows = []
for p, nm in [("sp", "특별"), ("gn", "일반")]:
    for y, g in c.groupby("year"):
        s = g.groupby("AREA")[f"{p}_req"].sum().sort_values(ascending=False); h = g.groupby("AREA")[f"{p}_hh"].sum()
        # (2) 행 단위: 상위 10% 지역-월 행의 접수 비중
        r = g[f"{p}_req"].sort_values(ascending=False); k = max(1, int(np.ceil(len(r) * .1)))
        rows.append(dict(유형=nm, 연도=y, 지역수=len(s), 행수=len(g), 접수합=int(s.sum()), 상위3지역=",".join(s.index[:3]), 상위3지역접수비중=s.iloc[:3].sum() / s.sum(),
                         상위3지역공급비중=h.loc[s.index[:3]].sum() / h.sum(), 지역지니_접수=gini(s.values), HHI_접수=((s / s.sum()) ** 2).sum(),
                         상위10pct행수=k, 상위10pct행_접수비중=r.iloc[:k].sum() / r.sum(), 행단위지니_접수=gini(r.values)))
ct = pd.DataFrame(rows); say(ct.round(3).to_string(index=False))
ct.round(4).to_csv(OUT / "agg_연도x유형_쏠림지표.csv", index=False, encoding="utf-8-sig")
g = c[c.gn_hh > 0]
say(f"[전기간 일반공급] 행 {len(g)}, 상위10% 행({int(np.ceil(len(g)*.1))}개)이 접수 {g.gn_req.sort_values(ascending=False).iloc[:int(np.ceil(len(g)*.1))].sum()/g.gn_req.sum():.3f}, 같은 행들의 공급세대 비중 "
    f"{g.loc[g.gn_req.sort_values(ascending=False).index[:int(np.ceil(len(g)*.1))], 'gn_hh'].sum()/g.gn_hh.sum():.3f}; 행 단위 지니(접수) {gini(g.gn_req):.3f}, 지니(공급세대) {gini(g.gn_hh):.3f}")

say("\n=== 분석2-D 쏠림-미달 공존 ===")
g = c[c.gn_hh > 0].copy()
co = g.groupby("year").apply(lambda d: pd.Series({"행수": len(d), "일반 경쟁률>=100 행": int((d.gn_rate >= 100).sum()), "일반 미달 행": int(d.gn_under.sum()),
                                                  "둘 다 있는 해": bool((d.gn_rate >= 100).any() and d.gn_under.any()), "경쟁률>=100 행 접수비중": d.loc[d.gn_rate >= 100, "gn_req"].sum() / d.gn_req.sum(),
                                                  "미달 행 공급세대 비중": d.loc[d.gn_under == 1, "gn_hh"].sum() / d.gn_hh.sum()}), include_groups=False)
say(co.round(3).to_string())
# 지역x연도: 경쟁률 중앙 vs 미달 행비율
ry = []
for (a, y), d in g.groupby(["AREA", "year"]):
    ry.append(dict(AREA=a, year=y, n=len(d), med=d.gn_rate.median(), under=d.gn_under.mean(), hh=d.gn_hh.sum(),
                   mix=bool((d.gn_rate >= 10).any() and d.gn_under.any())))
ry = pd.DataFrame(ry); big = ry[ry.n >= 3]
rho = spearmanr(big.med, big.under)
say(f"[지역x연도, 월수>=3, N={len(big)}] 일반 경쟁률 중앙값 vs 미달 행비율 Spearman rho={rho.statistic:.3f}, p={rho.pvalue:.3g}")
say(f"[동일 지역-연도 안에 경쟁률>=10 월과 미달 월이 함께 있는 지역x연도] {int(ry.mix.sum())}/{len(ry)} (월수>=3만: {int(big.mix.sum())}/{len(big)})")
# 같은 월 안에서 지역 간 공존
mm = g.groupby("STAT_DE").apply(lambda d: bool((d.gn_rate >= 10).any() and d.gn_under.any()), include_groups=False)
say(f"[같은 월 안 지역 간 공존: 경쟁률>=10 지역과 미달 지역 동시] {int(mm.sum())}/{len(mm)}개월")
# 미달 행과 비미달 행의 특성
say("[일반공급 미달 행 vs 비미달 행: 공급세대 중앙/IQR, 지역 구성]")
for u, d in g.groupby("gn_under"):
    say(f"  미달={bool(u)} 행 {len(d)}: 공급세대 중앙 {d.gn_hh.median():.0f} (q25 {d.gn_hh.quantile(.25):.0f}, q75 {d.gn_hh.quantile(.75):.0f})")
say("  미달 행 많은 지역(상위):", g.groupby("AREA").gn_under.agg(["sum", "count"]).assign(rate=lambda x: x["sum"] / x["count"]).sort_values("rate", ascending=False).head(6).round(3).to_dict("index"))

say("\n=== 분석2-E 이상치 확인 후보(일반공급 log10 경쟁률 IQR 1.5배, 연도 구분 없이) ===")
lr = np.log10(g.gn_rate.where(g.gn_rate > 0)); q1, q3 = lr.quantile([.25, .75]); lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
cand = g[(lr < lo) | (lr > hi)]
say(f"경계 {10**lo:.2f} ~ {10**hi:.2f}, 후보 {len(cand)}행 (고 {int((lr>hi).sum())}, 저 {int((lr<lo).sum())}); 저쪽은 접수0 포함 가능(log 불가 행 제외)")
say(cand.sort_values("gn_rate", ascending=False)[["STAT_DE", "AREA", "gn_hh", "gn_req", "gn_rate", "gn_api"]].head(12).to_string(index=False))
say("세종 202203:", c[(c.AREA == "세종") & (c.STAT_DE == "202203")][["gn_hh", "gn_req", "gn_api", "gn_rate"]].to_dict("records"))

# ---------- 4. 가점 (분석4 보조, 집계 CSV용) ----------
a = aps.copy()
for k in ["AVRG_SCORE", "LWET_SCORE", "MED_SCORE", "TOP_SCORE"]: a[k] = pd.to_numeric(a[k])
say("\n=== 가점 데이터 점검 ===")
say(f"shape {a.shape}, 점수 0 이하/센티넬: {(a[['AVRG_SCORE','LWET_SCORE','MED_SCORE','TOP_SCORE']]<=0).sum().to_dict()}, 최대 {a.TOP_SCORE.max()}, 거주구분 행수 {a.RESIDE_SECD_NM.value_counts().to_dict()}")
say(f"가점 월 누락: {sorted(set(months)-set(a.STAT_DE))} (202301 등 누락은 README 일치). 순서 위반(최저>중앙 등) 행: {int(((a.LWET_SCORE>a.MED_SCORE)|(a.MED_SCORE>a.TOP_SCORE)).sum())}")
a["year"] = a.STAT_DE.str[:4].astype(int); a["AREA"] = a.SUBSCRPT_AREA_CODE_NM
say("거주구분별 MED_SCORE 중앙/IQR:", a.groupby("RESIDE_SECD_NM").MED_SCORE.describe()[["count", "25%", "50%", "75%"]].round(1).to_dict("index"))

# ---------- 5. 분석 4 ----------
ages = ["AGE_30", "AGE_40", "AGE_50", "AGE_60"]
def num(d):
    d = d.copy()
    for k in ages: d[k] = pd.to_numeric(d[k])
    return d
req, prz, reqA, przA = map(num, (req, prz, reqA, przA))
say("\n=== 분석4-A 전국 연령별 (AgeStat, 지역 필드 없음) ===")
reqA["year"] = reqA.STAT_DE.str[:4].astype(int); przA["year"] = przA.STAT_DE.str[:4].astype(int)
say(f"AgeStat 행: 신청 {len(reqA)}, 당첨 {len(przA)}, 월 일치 {set(reqA.STAT_DE)==set(przA.STAT_DE)}; 연령 합 0 인 월: {int((reqA[ages].sum(axis=1)==0).sum())}")
say(f"  신청 총합 {reqA[ages].sum().sum():,}, 당첨 총합 {przA[ages].sum().sum():,}")
M = reqA.merge(przA, on=["STAT_DE", "year"], suffixes=("_r", "_w"), validate="1:1"); say(f"  신청x당첨 병합 {len(reqA)}+{len(przA)} -> {len(M)}행 (1:1)")
rows = []
for y, d in list(M.groupby("year")) + [("전체", M)]:
    r = {"연도": y, "월수": len(d)}
    for k in ages:
        R, W = d[k + "_r"].sum(), d[k + "_w"].sum(); r[f"{k}_신청"] = R; r[f"{k}_당첨"] = W; r[f"{k}_당첨/신청"] = W / R
    tr = sum(d[k + "_r"].sum() for k in ages); tw = sum(d[k + "_w"].sum() for k in ages)
    for k in ages: r[f"{k}_신청비중"] = d[k + "_r"].sum() / tr; r[f"{k}_당첨비중"] = d[k + "_w"].sum() / tw
    rows.append(r)
ay = pd.DataFrame(rows); say(ay.round(4).to_string(index=False))
ay.round(5).to_csv(OUT / "agg_연도x연령_신청당첨.csv", index=False, encoding="utf-8-sig")
mr = pd.DataFrame({k: M[k + "_w"] / M[k + "_r"] for k in ages}); mr = mr.replace([np.inf, -np.inf], np.nan)
say("[월별 당첨/신청 비율의 월간 산포] n=월수, 중앙/IQR/최소/최대:"); say(mr.describe().loc[["count", "25%", "50%", "75%", "min", "max"]].round(4).to_string())
rel = mr.div(mr.AGE_40, axis=0).describe().loc[["25%", "50%", "75%"]]
say("[월별 비율을 40대 비율로 나눈 상대값(40대=1)] 중앙/IQR:"); say(rel.round(3).to_string())
say(f"[30대 이하 당첨/신청 비율이 40대보다 낮은 월] {(mr.AGE_30<mr.AGE_40).sum()}/{len(mr)}")

say("\n=== 분석4-B 지역별 연령 구성 (AreaStat) ===")
A = req.merge(prz, on=["STAT_DE", "SUBSCRPT_AREA_CODE", "SUBSCRPT_AREA_CODE_NM"], how="outer", suffixes=("_r", "_w"), validate="1:1", indicator=True)
say(f"신청 {len(req)} + 당첨 {len(prz)} 병합 -> {len(A)}행, _merge: {A._merge.value_counts().to_dict()}")
A = A.drop(columns="_merge"); A["year"] = A.STAT_DE.str[:4].astype(int); A["AREA"] = A.SUBSCRPT_AREA_CODE_NM
for k in ages: A["tot_r"] = A[[x + "_r" for x in ages]].sum(axis=1); A["tot_w"] = A[[x + "_w" for x in ages]].sum(axis=1)
A["r30"] = A.AGE_30_r / A.tot_r.replace(0, np.nan); A["w30"] = A.AGE_30_w / A.tot_w.replace(0, np.nan)
A["ratio30"] = A.AGE_30_w / A.AGE_30_r.replace(0, np.nan); A["ratio40"] = A.AGE_40_w / A.AGE_40_r.replace(0, np.nan)
A["ratio_all"] = A.tot_w / A.tot_r.replace(0, np.nan)
say(f"신청 총합 0 행 {int((A.tot_r==0).sum())}, 당첨 총합 0 행 {int((A.tot_w==0).sum())}, 당첨>신청 연령칸 {sum(int((A[k+'_w']>A[k+'_r']).sum()) for k in ages)}개")
# 지역 합계가 전국 AgeStat과 맞는가
cm = A.groupby("STAT_DE")[[x + "_r" for x in ages]].sum().join(reqA.set_index("STAT_DE")[ages])
say(f"[지역합 vs 전국 AgeStat 신청 AGE_30, 월별 비 지역합/전국] 중앙 {(cm.AGE_30_r/cm.AGE_30).median():.3f}, IQR {(cm.AGE_30_r/cm.AGE_30).quantile(.25):.3f}~{(cm.AGE_30_r/cm.AGE_30).quantile(.75):.3f}, 월수 {len(cm)}")
rows = []
for a_, d in A.groupby("AREA"):
    R = d[[x + "_r" for x in ages]].sum(); W = d[[x + "_w" for x in ages]].sum()
    rows.append(dict(지역=a_, 월수=len(d), 신청합=int(R.sum()), 당첨합=int(W.sum()), 신청_30비중=R.iloc[0] / R.sum(), 신청_40비중=R.iloc[1] / R.sum(), 신청_50비중=R.iloc[2] / R.sum(), 신청_60비중=R.iloc[3] / R.sum(),
                     당첨_30비중=W.iloc[0] / W.sum(), 당첨신청_30=W.iloc[0] / R.iloc[0], 당첨신청_40=W.iloc[1] / R.iloc[1], 당첨신청_50=W.iloc[2] / R.iloc[2], 당첨신청_60=W.iloc[3] / R.iloc[3],
                     월별_30신청비중_중앙=d.r30.median(), 월별_30신청비중_IQR=d.r30.quantile(.75) - d.r30.quantile(.25)))
ra = pd.DataFrame(rows).sort_values("신청_30비중", ascending=False); say(ra.round(3).to_string(index=False))
ra.round(4).to_csv(OUT / "agg_지역x연령_전기간.csv", index=False, encoding="utf-8-sig")
say(f"[지역 간 산포] 30대 이하 신청비중 지역별: min {ra.신청_30비중.min():.3f}, 중앙 {ra.신청_30비중.median():.3f}, max {ra.신청_30비중.max():.3f}; 월수<=11 지역 {list(ra[ra.월수<=11].지역)}")

say("\n=== 분석4-C 가점 요구 수준 vs 30대 이하 비중 ===")
ap1 = a[a.RESIDE_SECD == "01"]
say(f"가점 01(해당지역) 행 {len(ap1)}, 지역-월 중복 {int(ap1.duplicated(['STAT_DE','SUBSCRPT_AREA_CODE']).sum())}")
J = A.merge(ap1[["STAT_DE", "SUBSCRPT_AREA_CODE", "MED_SCORE", "AVRG_SCORE", "LWET_SCORE", "TOP_SCORE"]], on=["STAT_DE", "SUBSCRPT_AREA_CODE"], how="inner", validate="1:1")
say(f"지역-월 단위 병합: 연령 {len(A)}행 x 가점01 {len(ap1)}행 -> inner {len(J)}행 (연령쪽 미매칭 {len(A)-len(J)}행, 가점쪽 미매칭 {len(ap1)-len(J)}행, 가점 없는 202301 포함)")
J = J[(J.tot_r > 0) & (J.tot_w > 0)]
def sp(x, y, label, d):
    d = d[[x, y]].dropna(); r = spearmanr(d[x], d[y]); say(f"  {label}: N={len(d)}, rho={r.statistic:.3f}, p={r.pvalue:.3g}")
for y_ in ["r30", "w30", "ratio30"]: sp("MED_SCORE", y_, f"[지역-월] 가점 중앙 vs {y_}", J)
# 연도 효과 제거(연도 내 순위)
Jd = J.copy()
for k in ["MED_SCORE", "r30", "w30", "ratio30"]: Jd[k] = Jd[k] - Jd.groupby("year")[k].transform("median")
say("연도 중앙값을 뺀 값:")
for y_ in ["r30", "w30", "ratio30"]: sp("MED_SCORE", y_, f"[지역-월, 연도내] 가점 중앙 vs {y_}", Jd)
# 지역 평균 수준 (지역 간)
rg = J.groupby("AREA").agg(월수=("STAT_DE", "count"), 가점중앙_중앙=("MED_SCORE", "median"), 가점중앙_q25=("MED_SCORE", lambda s: s.quantile(.25)), 가점중앙_q75=("MED_SCORE", lambda s: s.quantile(.75)),
                           신청30비중_중앙=("r30", "median"), 당첨30비중_중앙=("w30", "median"), 당첨신청30_중앙=("ratio30", "median"))
say(rg.sort_values("가점중앙_중앙", ascending=False).round(3).to_string())
sp("가점중앙_중앙", "신청30비중_중앙", "[지역 17개 단위] 가점 vs 신청30비중", rg); sp("가점중앙_중앙", "당첨30비중_중앙", "[지역 17개 단위] 가점 vs 당첨30비중", rg)
# 가점 상/하위 사분위 지역-월 비교
Jq = J.assign(grp=pd.qcut(J.MED_SCORE, 4, labels=["Q1(낮음)", "Q2", "Q3", "Q4(높음)"]))
say("가점 중앙값 사분위별(지역-월): 기준군=Q1")
say(Jq.groupby("grp", observed=True).agg(n=("MED_SCORE", "count"), 가점범위_min=("MED_SCORE", "min"), 가점범위_max=("MED_SCORE", "max"), 신청30중앙=("r30", "median"), 신청30_q25=("r30", lambda s: s.quantile(.25)),
                                         신청30_q75=("r30", lambda s: s.quantile(.75)), 당첨30중앙=("w30", "median"), 당첨신청30중앙=("ratio30", "median")).round(3).to_string())
J.to_csv(OUT / "data_2026-12-14_지역월_연령x가점01_병합사본.csv", index=False, encoding="utf-8-sig")

# ---------- 6. 지도·그래프용 지역x연도 집계 ----------
code = pd.concat([cmp_, aps, req.astype(str)])[["SUBSCRPT_AREA_CODE", "SUBSCRPT_AREA_CODE_NM"]].drop_duplicates().set_index("SUBSCRPT_AREA_CODE_NM").SUBSCRPT_AREA_CODE
rows = []
for (a_, y), d in c.groupby(["AREA", "year"]):
    r = dict(지역=a_, 지역코드=code.get(a_), 연도=y, 월수=len(d))
    for p, nm in [("gn", "일반"), ("sp", "특별")]:
        h = d[d[f"{p}_hh"] > 0]
        r.update({f"{nm}_유효월수": len(h), f"{nm}_공급세대합": h[f"{p}_hh"].sum(), f"{nm}_접수합": h[f"{p}_req"].sum(),
                  f"{nm}_경쟁률_중앙": h[f"{p}_rate"].median(), f"{nm}_경쟁률_q25": h[f"{p}_rate"].quantile(.25), f"{nm}_경쟁률_q75": h[f"{p}_rate"].quantile(.75),
                  f"{nm}_합산경쟁률": h[f"{p}_req"].sum() / h[f"{p}_hh"].sum() if len(h) else np.nan, f"{nm}_미달행비율": h[f"{p}_under"].mean(), f"{nm}_미달세대수합": h[f"{p}_short"].sum()})
    r["표본작음"] = bool(r["일반_유효월수"] < 3 or r["일반_공급세대합"] < 100)
    rows.append(r)
G = pd.DataFrame(rows)
s1 = a[a.RESIDE_SECD == "01"].groupby(["AREA", "year"]).agg(가점01_행수=("MED_SCORE", "size"), 가점01_중앙=("MED_SCORE", "median"), 가점01_평균의평균=("AVRG_SCORE", "mean"),
                                                         가점01_최저의중앙=("LWET_SCORE", "median"), 가점01_최고의중앙=("TOP_SCORE", "median")).reset_index().rename(columns={"AREA": "지역", "year": "연도"})
sa = a.groupby(["AREA", "year"]).agg(가점전체_행수=("MED_SCORE", "size"), 가점전체_중앙=("MED_SCORE", "median")).reset_index().rename(columns={"AREA": "지역", "year": "연도"})
ag = A.groupby(["AREA", "year"]).agg(연령_월수=("STAT_DE", "count"), 신청합=("tot_r", "sum"), 당첨합=("tot_w", "sum"), r30=("AGE_30_r", "sum"), w30=("AGE_30_w", "sum")).reset_index().rename(columns={"AREA": "지역", "year": "연도"})
ag["신청_30비중"] = ag.r30 / ag.신청합; ag["당첨_30비중"] = ag.w30 / ag.당첨합; ag["당첨신청_30"] = ag.w30 / ag.r30.replace(0, np.nan); ag["당첨신청_전연령"] = ag.당첨합 / ag.신청합.replace(0, np.nan)
ag = ag.drop(columns=["r30", "w30"])
n0 = len(G)
G = G.merge(s1, on=["지역", "연도"], how="left", validate="1:1").merge(sa, on=["지역", "연도"], how="left", validate="1:1").merge(ag, on=["지역", "연도"], how="left", validate="1:1")
assert len(G) == n0
# 열별 표본작음 플래그(2차 추가). 기존 '표본작음'은 일반공급 열에만 해당. 값/기존 열은 바꾸지 않고 열만 추가.
G["표본작음_일반"] = G["표본작음"]
G["표본작음_특별"] = G["특별_유효월수"] < 3
G["표본작음_가점01"] = G["가점01_행수"].fillna(0) < 3
G["표본작음_연령"] = G["연령_월수"].fillna(0) < 3
G["표본주의_일반_월수4이하"] = (G["일반_유효월수"] <= 4) & ~G["표본작음_일반"]
G.round(4).to_csv(OUT / "agg_지역x연도_종합.csv", index=False, encoding="utf-8-sig")
say(f"\n[집계] agg_지역x연도_종합.csv {G.shape} (지역x연도 {n0}행 유지; 가점01 없는 행 {int(G.가점01_중앙.isna().sum())}, 연령 없는 행 {int(G.연령_월수.isna().sum())}, 표본작음 {int(G.표본작음.sum())}행)")

# ---------- 7. 추가 점검 ----------
say("\n=== 추가 점검 ===")
odd = c[((c.gn_hh > 0) & ~c.gn_tri & (c.gn_req < c.gn_hh)) | ((c.sp_hh > 0) & ~c.sp_tri & (c.sp_req < c.sp_hh))]
say("[접수<공급인데 △ 표기 없는 행]"); say(odd[["STAT_DE", "AREA", "sp_hh", "sp_req", "SPSPLY_CMPET_RATE", "gn_hh", "gn_req", "SUPLY_CMPET_RATE"]].to_string(index=False) if False else odd[["STAT_DE", "AREA", "sp_hh", "sp_req", "sp_api", "gn_hh", "gn_req", "gn_api"]].to_string(index=False))
hi_m = mr[(mr > 0.5).any(axis=1)].join(M.STAT_DE); say("[월별 당첨/신청 0.5 초과 월]"); say(hi_m.round(3).to_string())
say("[월별 신청 총합 중앙/IQR] ", (reqA[ages].sum(axis=1)).describe()[["count", "25%", "50%", "75%", "min", "max"]].round(0).to_dict())
# 가점 교란 제거: 30대 당첨비중 - 신청비중(%p) 와 전연령 대비 상대비율
J["gap30"] = (J.w30 - J.r30) * 100
J["rel30"] = J.ratio30 / J.ratio_all
J["rel30_40"] = J.ratio30 / J.ratio40
say("[교란 제거 지표] gap30=당첨30비중-신청30비중(%p), rel30=30대 당첨/신청 비율 / 전연령 비율, rel30_40=30대 비율/40대 비율")
for y_ in ["gap30", "rel30", "rel30_40", "ratio_all"]:
    sp("MED_SCORE", y_, f"[지역-월] 가점 중앙 vs {y_}", J)
say("  gap30 분포(지역-월, N=%d): 중앙 %.2f, q25 %.2f, q75 %.2f, 음수 비율 %.3f" % (len(J), J.gap30.median(), J.gap30.quantile(.25), J.gap30.quantile(.75), (J.gap30 < 0).mean()))
Jq = J.assign(grp=pd.qcut(J.MED_SCORE, 4, labels=["Q1(낮음)", "Q2", "Q3", "Q4(높음)"]))
t = Jq.groupby("grp", observed=True).agg(n=("MED_SCORE", "count"), 가점min=("MED_SCORE", "min"), 가점max=("MED_SCORE", "max"), gap30_중앙=("gap30", "median"), gap30_q25=("gap30", lambda s: s.quantile(.25)),
    gap30_q75=("gap30", lambda s: s.quantile(.75)), rel30_중앙=("rel30", "median"), rel30_q25=("rel30", lambda s: s.quantile(.25)), rel30_q75=("rel30", lambda s: s.quantile(.75)),
    전연령당첨신청_중앙=("ratio_all", "median"), 서울비중=("AREA", lambda s: (s == "서울").mean()))
say(t.round(3).to_string()); t.round(4).to_csv(OUT / "agg_가점사분위x30대격차.csv", encoding="utf-8-sig")
say("서울 제외 재계산:"); Jn = J[J.AREA != "서울"]
for y_ in ["gap30", "rel30"]: sp("MED_SCORE", y_, f"[서울 제외 지역-월] 가점 중앙 vs {y_}", Jn)
ya = J.groupby("year").agg(n=("gap30", "size"), gap30_중앙=("gap30", "median"), rel30_중앙=("rel30", "median")); say("연도별 gap30/rel30:"); say(ya.round(3).to_string())
J.to_csv(OUT / "data_2026-12-14_지역월_연령x가점01_병합사본.csv", index=False, encoding="utf-8-sig")

# ---------- 8. 2차 보완(검수 지적) ----------
say("\n=== 보완1: 가점 vs gap30, 지역 내/지역 간/서울 제외 ===")
rr = []
for a_, d in J.groupby("AREA"):
    if len(d) >= 10:
        r = spearmanr(d.MED_SCORE, d.gap30); rr.append((a_, len(d), r.statistic))
rr = pd.DataFrame(rr, columns=["지역", "n", "rho"]); say(f"[지역 내 rho, 지역 행수>=10: {len(rr)}개 지역] 최소 {rr.rho.min():.2f}, 최대 {rr.rho.max():.2f}, 중앙 {rr.rho.median():.2f}, 음수 {int((rr.rho<0).sum())}개/양수 {int((rr.rho>0).sum())}개"); say(rr.round(2).to_string(index=False))
Jc = J.copy()
for k in ["MED_SCORE", "gap30"]: Jc[k + "_dm"] = Jc[k] - Jc.groupby("AREA")[k].transform("mean")
r = spearmanr(Jc.MED_SCORE_dm, Jc.gap30_dm); say(f"[지역 평균 제거 후 풀링, N={len(Jc)}] rho={r.statistic:.3f} (지역 내 변동만)")
rg2 = J.groupby("AREA").agg(n=("gap30", "size"), score=("MED_SCORE", "median"), gap=("gap30", "median"))
r = spearmanr(rg2.score, rg2.gap); say(f"[지역 17개 중앙값끼리] N={len(rg2)}, rho={r.statistic:.3f}"); r = spearmanr(rg2.drop("서울").score, rg2.drop("서울").gap); say(f"[서울 제외 16개 지역 중앙값끼리] rho={r.statistic:.3f}")
say(f"[서울] 행수 {int((J.AREA=='서울').sum())}/{len(J)}, 서울 gap30 중앙 {J[J.AREA=='서울'].gap30.median():.2f}, 서울 외 중앙 {J[J.AREA!='서울'].gap30.median():.2f}; 서울 가점 중앙 {J[J.AREA=='서울'].MED_SCORE.median():.1f} vs 외 {J[J.AREA!='서울'].MED_SCORE.median():.1f}")
Jn = J[J.AREA != "서울"]; r = spearmanr(Jn.MED_SCORE, Jn.gap30); say(f"[서울 제외 지역-월] N={len(Jn)}, rho={r.statistic:.3f}")
Jn2 = Jc[Jc.AREA != "서울"]; r = spearmanr(Jn2.MED_SCORE_dm, Jn2.gap30_dm); say(f"[서울 제외 + 지역 평균 제거] N={len(Jn2)}, rho={r.statistic:.3f}")
for lab, m in [("신청합>=100(100 미만 제외)", J.tot_r >= 100), ("당첨합>=30", J.tot_w >= 30)]:
    d = J[m]; r = spearmanr(d.MED_SCORE, d.gap30); say(f"[민감도 {lab}] N={len(d)} (제외 {len(J)-len(d)}행), gap30 rho={r.statistic:.3f}")
for lab, d in [("전체", J), ("서울 제외", Jn)]:
    r = spearmanr(d.MED_SCORE, d.gap30); say(f"[행 독립성 가정 위반이므로 p값 미사용] {lab}: rho={r.statistic:.3f}")

say("\n=== 보완3: 일반공급 지역 합산 비중과 행 단위 비교 기준 ===")
g = c[c.gn_hh > 0]
ar = g.groupby("AREA").agg(월수=("STAT_DE", "count"), 접수=("gn_req", "sum"), 공급=("gn_hh", "sum")); ar["접수비중"] = ar.접수 / ar.접수.sum(); ar["공급비중"] = ar.공급 / ar.공급.sum()
say(ar.sort_values("접수비중", ascending=False).round(3).to_string()); ar.round(4).to_csv(OUT / "agg_지역_일반공급_접수공급비중.csv", encoding="utf-8-sig")
mt = g.groupby("STAT_DE").agg(tr=("gn_req", "sum"), th=("gn_hh", "sum")); sv = g[g.AREA == "서울"].set_index("STAT_DE")
sh = pd.DataFrame({"r": sv.gn_req / mt.tr.loc[sv.index], "h": sv.gn_hh / mt.th.loc[sv.index]})
say(f"[서울의 월별 비중, 서울 관측 {len(sh)}개월(월 합은 그 달 관측 지역 기준)] 접수 중앙 {sh.r.median():.3f} (q25 {sh.r.quantile(.25):.3f}, q75 {sh.r.quantile(.75):.3f}); 공급 중앙 {sh.h.median():.3f} (q25 {sh.h.quantile(.25):.3f}, q75 {sh.h.quantile(.75):.3f})")
n10 = int(np.ceil(len(g) * .1))
for lab, key in [("접수 기준", "gn_req"), ("공급 기준", "gn_hh"), ("경쟁률 기준", "gn_rate")]:
    t = g.sort_values(key, ascending=False).head(n10); say(f"[상위 10%({n10}행) {lab}] 접수 비중 {t.gn_req.sum()/g.gn_req.sum():.3f}, 공급 비중 {t.gn_hh.sum()/g.gn_hh.sum():.3f}")

say("\n=== 보완4: 같은 달 공존 기준선 ===")
say(f"[월별 지역 행(일반, 공급>0)] 평균 {g.groupby('STAT_DE').size().mean():.1f}, 미달 행 비율 {g.gn_under.mean():.3f}, 경쟁률>=10 행 비율 {(g.gn_rate>=10).mean():.3f}")
mon = g.STAT_DE.values; rate = g.gn_rate.values; yr = g.year.values
def coex(rv, thr, labs):
    df = pd.DataFrame({"m": labs, "hi": rv >= thr, "lo": rv < 1}); k = df.groupby("m").agg(hi=("hi", "any"), lo=("lo", "any")); return int((k.hi & k.lo).sum())
say("[임계값 민감도: 경쟁률>=T 지역과 미달 지역이 같은 달에 함께 있는 달 / 81] " + ", ".join(f"T={t}: {coex(rate, t, mon)}" for t in [3, 5, 10, 20, 50]))
rng = np.random.default_rng(20261214); N = 2000
for lab, grp in [("전체 섞기", None), ("연도 내 섞기", yr)]:
    out = {}
    for t in [10, 50]:
        res = []
        for _ in range(N):
            if grp is None: pr = rng.permutation(rate)
            else:
                pr = rate.copy()
                for y in np.unique(grp): ix = np.where(grp == y)[0]; pr[ix] = rng.permutation(rate[ix])
            res.append(coex(pr, t, mon))
        res = np.array(res); out[t] = f"T={t}: 섞은 값 중앙 {np.median(res):.0f}, 2.5~97.5% {np.percentile(res,2.5):.0f}~{np.percentile(res,97.5):.0f}, 관측 {coex(rate,t,mon)}, 관측 이상 비율 {(res>=coex(rate,t,mon)).mean():.3f}"
    say(f"[순열 {N}회, {lab}, seed 20261214] " + " | ".join(out.values()))

(OUT / "analysis_log.txt").write_text(LOG.getvalue(), encoding="utf-8")
