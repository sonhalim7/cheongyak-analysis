# 서울 vs 지방 쏠림 비교(추가 분석). 실행: python -I analysis_서울지방비교.py
# 입력: data_2026-12-14_단지_종합사본.csv(기존 결과, 읽기만), agg_시도_전기간_종합.csv, agg_지역시_접수공급비중_순열기준선.csv
# 출력: agg_서울지방_*.csv, analysis_서울지방비교_log.txt. 기존 파일은 수정하지 않는다(analysis_2차.py 재실행 안 함).
import math
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent  # 수집 데이터는 OUT.parent.parent(저장소 루트)/collect 아래
SEED, NBOOT, NPERM = 20261214, 1000, 1000
rng = np.random.default_rng(SEED)
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.append(s)


def save(df, name):
    df.to_csv(OUT / name, index=False, encoding="utf-8-sig"); log(f"[저장] {name}: {len(df):,}행 x {df.shape[1]}열")


def flag_n(n, lo=2, mid=4):
    return np.where(n <= lo, "표본적음", np.where(n <= mid, "표본주의", ""))


def top_share(sel, req, frac=0.10):
    n = len(sel); k = max(1, math.ceil(frac * n))
    idx = np.argsort(-np.asarray(sel, float), kind="stable")[:k]
    return req[idx].sum() / req.sum(), k


def q(x, p):
    return float(np.quantile(x, p)) if len(x) else np.nan


def rd(n):
    return pd.read_csv(OUT / n, encoding="utf-8-sig", dtype=str, keep_default_na=False)


# ------------------------------------------------------------ 0. 로드·점검
u = rd("data_2026-12-14_단지_종합사본.csv")
log(f"=== 0. 로드: 단지 종합 사본 {u.shape[0]:,}행 x {u.shape[1]}열 (dtype=str, utf-8-sig, keep_default_na=False)")
for c in ["has_일반", "가점유효_01", "미달_최종"]:
    assert set(u[c]) <= {"True", "False", ""}, c
    u[c] = u[c] == "True"
for c in ["sup", "req1", "rate1", "미달세대수", "가점01_최저", "연도"]:
    u[c] = pd.to_numeric(u[c], errors="coerce")
assert u.HOUSE_MANAGE_NO.is_unique and u.has_일반.sum() == 2531 and u.가점유효_01.sum() == 1600
assert u[u.has_일반].rate1.notna().all() and (u[u.has_일반].sup > 0).all()
assert u.SIDO.ne("").all()
METRO5 = ["부산", "대구", "광주", "대전", "울산"]
SIDOS = sorted(u.SIDO.unique()); assert len(SIDOS) == 17
log("  시도 17개, SIDO 빈칸 0, 단지 키 중복 0, 일반 단지 2,531(공급>0, 경쟁률 결측 0), 가점 유효 1,600")

BASE4 = ["서울", "수도권(경기·인천)", "지방 광역시", "그 외 지방"]


def make_grp(sido, seoul="서울", metro=METRO5, capital=("경기", "인천")):
    return np.select([sido == seoul, sido.isin(capital), sido.isin(metro)], [BASE4[0], BASE4[1], BASE4[2]], BASE4[3])


u["지역군"] = make_grp(u.SIDO)
# 지역군 정의(기본): 서울 / 수도권(경기·인천 전체, 인천은 한 칸) / 지방 광역시(부산·대구·광주·대전·울산) / 그 외 지방(도 지역·세종·제주)
tx = u.groupby(["지역군", "SIDO"]).size().rename("단지(합집합)").reset_index()
log("  지역군x시도 단지(합집합 2,817):\n" + tx.to_string(index=False))
# 기존 시도 표와 대조(기존 값 재현)
sd = rd("agg_시도_전기간_종합.csv")
chk = u.groupby("SIDO").agg(일반=("has_일반", "sum"), 가점=("가점유효_01", "sum"))
for s_, r_ in sd.set_index("SIDO").iterrows():
    assert chk.loc[s_, "일반"] == int(r_["단지수_일반"]) and chk.loc[s_, "가점"] == int(r_["단지수_가점유효"]), s_
log("  [대조] 시도별 일반·가점 단지 수가 agg_시도_전기간_종합.csv와 17/17 일치")
cg = u[u.has_일반].groupby("지역군").size()
log("  일반 단지: " + str(cg.to_dict()) + f" 합 {cg.sum()} (기존: 수도권(서울+경기+인천) 1,083 / 비수도권 1,448)")
assert cg["서울"] + cg["수도권(경기·인천)"] == 1083 and cg["지방 광역시"] + cg["그 외 지방"] == 1448

COMP = {  # 비교 집합 -> 기본군 목록, 역할
    "서울": (["서울"], "4분·3분·2분"),
    "수도권(경기·인천)": (["수도권(경기·인천)"], "4분·3분(비서울 수도권)"),
    "지방 광역시": (["지방 광역시"], "4분"),
    "그 외 지방": (["그 외 지방"], "4분"),
    "지방(비수도권)": (["지방 광역시", "그 외 지방"], "3분의 지방(= 광역시+그 외)"),
    "서울 제외 전부": (BASE4[1:], "2분의 지방 전체(서울 제외 전부, 경기·인천 포함)"),
}
PERIODS = [("전기간", "전기간", None)] + [(str(y), "연도", ("연도", y)) for y in range(2020, 2027)] + \
          [(p, "기간3", ("기간3", p)) for p in ["2020~2021", "2022~2023", "2024~2026"]]


def pmask(df, spec):
    if spec is None: return np.ones(len(df), bool)
    col, val = spec
    return (df[col] == val).values if col == "기간3" else (df[col] == val).values


# ------------------------------------------------------------ 1. 지역군 x 기간 종합
def metrics(g, v, nat_req, nat_sup, topids):
    n = len(g); req = g.req1.values.astype(float); sup = g.sup.values.astype(float); rate = g.rate1.values.astype(float)
    d = {"단지수_일반": n, "접수합_1순위": int(req.sum()), "공급세대합": int(sup.sum())}
    d["접수비중"] = req.sum() / nat_req if nat_req else np.nan; d["공급비중"] = sup.sum() / nat_sup if nat_sup else np.nan
    d["접수/공급_비중비"] = d["접수비중"] / d["공급비중"] if n and d["공급비중"] else np.nan
    d.update({"경쟁률_중앙": q(rate, .5), "경쟁률_q25": q(rate, .25), "경쟁률_q75": q(rate, .75), "경쟁률_p10": q(rate, .10), "경쟁률_p90": q(rate, .90)})
    d["경쟁률10이상_단지비율"] = float((rate >= 10).mean()) if n else np.nan; d["경쟁률30이상_단지비율"] = float((rate >= 30).mean()) if n else np.nan
    d["가중경쟁률_접수합/공급합(참고)"] = req.sum() / sup.sum() if n else np.nan
    und = g.미달_최종.values.astype(bool)
    d["미달단지수"] = int(und.sum()); d["미달단지비율"] = float(und.mean()) if n else np.nan
    d["미달세대수합"] = int(g.미달세대수.sum()); d["미달세대_공급대비"] = g.미달세대수.sum() / sup.sum() if n else np.nan
    d["쏠림지수_군내상위10%단지의_접수비중"] = top_share(req, req)[0] if n >= 10 else np.nan
    d["쏠림지수_상위단지수"] = math.ceil(.1 * n) if n >= 10 else np.nan
    d["전국접수상위10%에_드는_단지비율"] = g.HOUSE_MANAGE_NO.isin(topids).mean() if n else np.nan
    sc = v.가점01_최저.values.astype(float)
    d.update({"단지수_가점유효": len(sc), "최저가점_중앙": q(sc, .5), "최저가점_q25": q(sc, .25), "최저가점_q75": q(sc, .75), "최저가점_p10": q(sc, .10), "최저가점_p90": q(sc, .90)})
    return d


def boot_ci(g, v, nb=NBOOT):
    n = len(g); req = g.req1.values.astype(float); rate = g.rate1.values.astype(float); und = g.미달_최종.values.astype(float); sc = v.가점01_최저.values.astype(float)
    out = {k: [] for k in ["med", "und", "top", "sc"]}
    if n == 0: return {}
    for _ in range(nb):
        b = rng.integers(0, n, n); out["med"].append(np.median(rate[b])); out["und"].append(und[b].mean())
        if n >= 10: out["top"].append(top_share(req[b], req[b])[0])
        if len(sc): out["sc"].append(np.median(sc[rng.integers(0, len(sc), len(sc))]))
    f = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))) if len(a) else (np.nan, np.nan)
    return {"경쟁률_중앙": f(out["med"]), "미달단지비율": f(out["und"]), "쏠림지수": f(out["top"]), "최저가점_중앙": f(out["sc"])}


log("\n=== 1. 지역군 x 기간 종합(센 기준=단지; 접수/공급 비중의 분모=그 기간의 전국 일반 단지 전체) ===")
rows = []
G = u[u.has_일반]; V = u[u.가점유효_01]
for pname, kind, spec in PERIODS:
    gp = G[pmask(G, spec)]; vp = V[pmask(V, spec)]
    nat_req, nat_sup = gp.req1.sum(), gp.sup.sum()
    k = max(1, math.ceil(.1 * len(gp))); topids = set(gp.sort_values("req1", ascending=False, kind="stable").head(k).HOUSE_MANAGE_NO)
    for cname, (members, role) in COMP.items():
        g = gp[gp.지역군.isin(members)]; v = vp[vp.지역군.isin(members)]
        d = {"지역군": cname, "구분(역할)": role, "기간": pname, "기간종류": kind, "구성": "+".join(members)}
        d.update(metrics(g, v, nat_req, nat_sup, topids))
        ci = boot_ci(g, v)
        for key, (lo, hi) in ci.items():
            d[f"{key}_95%하한"] = lo; d[f"{key}_95%상한"] = hi
        d["시단위_지역수_일반"] = int(g[g.지역시 != "지역 확인 안 됨"].지역시.nunique()); d["지역확인안됨_단지_일반"] = int((g.지역시 == "지역 확인 안 됨").sum())
        d["표본플래그_일반"] = flag_n(np.array([d["단지수_일반"]]))[0]; d["표본플래그_가점"] = flag_n(np.array([d["단지수_가점유효"]]))[0]
        d["쏠림_산출가능(단지10이상)"] = d["단지수_일반"] >= 10
        d["표본적음_지역군(단지<30)"] = d["단지수_일반"] < 30
        rows.append(d)
T = pd.DataFrame(rows)
# 전국 행(참고)
# 정합성: 4분 군의 단지·접수·공급 합 = 전국
for pname, kind, spec in PERIODS:
    t = T[(T.기간 == pname) & T.지역군.isin(BASE4)]
    gp = G[pmask(G, spec)]
    assert t.단지수_일반.sum() == len(gp) and t.접수합_1순위.sum() == int(gp.req1.sum()) and t.공급세대합.sum() == int(gp.sup.sum()), pname
    assert abs(t.접수비중.sum() - 1) < 1e-9 and abs(t.공급비중.sum() - 1) < 1e-9
log("  [대조] 4분 군의 단지·접수합·공급합 합계가 11개 기간 모두 전국과 일치, 접수·공급 비중 합 = 1")
save(T, "agg_서울지방_지역군x기간_종합.csv")
show = T[T.기간종류.isin(["전기간"])]
cols = ["지역군", "단지수_일반", "접수비중", "공급비중", "접수/공급_비중비", "경쟁률_중앙", "경쟁률_q25", "경쟁률_q75", "경쟁률_p90", "경쟁률10이상_단지비율", "미달단지비율", "미달세대수합", "단지수_가점유효", "최저가점_중앙", "최저가점_q25", "최저가점_q75", "쏠림지수_군내상위10%단지의_접수비중", "전국접수상위10%에_드는_단지비율"]
log("  전기간:\n" + show[cols].round(3).to_string(index=False))
log("  전기간 95% 부트스트랩(단지 재표집):\n" + show[["지역군", "경쟁률_중앙_95%하한", "경쟁률_중앙_95%상한", "미달단지비율_95%하한", "미달단지비율_95%상한", "쏠림지수_95%하한", "쏠림지수_95%상한", "최저가점_중앙_95%하한", "최저가점_중앙_95%상한"]].round(3).to_string(index=False))

# ------------------------------------------------------------ 2. 세 지표 일관성(연도·기간별 4군 순위)
log("\n=== 2. 비중비 / 경쟁률 중앙 / 최저가점 중앙: 4군 중 서울 순위 (기간별) ===")
rk = []
for pname, kind, spec in PERIODS:
    t = T[(T.기간 == pname) & T.지역군.isin(BASE4)].set_index("지역군")
    r_ = {"기간": pname, "기간종류": kind}
    for m in ["접수/공급_비중비", "경쟁률_중앙", "최저가점_중앙", "미달단지비율", "쏠림지수_군내상위10%단지의_접수비중"]:
        for c_ in BASE4: r_[f"{m}|{c_}"] = t.loc[c_, m]
        ok = t[m].notna()
        if m == "미달단지비율":
            r_["서울순위|" + m] = int(t.loc[ok, m].rank(ascending=True)["서울"]) if ok["서울"] else np.nan  # 1 = 미달 가장 적음
        else:
            r_["서울순위|" + m] = int(t.loc[ok, m].rank(ascending=False)["서울"]) if ok["서울"] else np.nan  # 1 = 가장 높음
    r_["서울_세지표_모두_1위"] = bool(r_["서울순위|접수/공급_비중비"] == 1 and r_["서울순위|경쟁률_중앙"] == 1 and r_["서울순위|최저가점_중앙"] == 1)
    # 서울 vs 지방(비수도권), 서울 vs 서울 제외 전부 방향
    for other in ["지방(비수도권)", "서울 제외 전부"]:
        o = T[(T.기간 == pname) & (T.지역군 == other)].iloc[0]; s_ = T[(T.기간 == pname) & (T.지역군 == "서울")].iloc[0]
        r_[f"서울>{other}|비중비"] = s_["접수/공급_비중비"] > o["접수/공급_비중비"]
        r_[f"서울>{other}|경쟁률중앙"] = s_["경쟁률_중앙"] > o["경쟁률_중앙"]
        r_[f"서울>{other}|최저가점"] = (s_["최저가점_중앙"] > o["최저가점_중앙"]) if pd.notna(s_["최저가점_중앙"]) and pd.notna(o["최저가점_중앙"]) else np.nan
    r_["서울단지수_일반"] = int(T[(T.기간 == pname) & (T.지역군 == "서울")].단지수_일반.iloc[0]); r_["서울단지수_가점"] = int(T[(T.기간 == pname) & (T.지역군 == "서울")].단지수_가점유효.iloc[0])
    rk.append(r_)
RK = pd.DataFrame(rk); save(RK, "agg_서울지방_세지표_일관성.csv")
log(RK[["기간", "서울순위|접수/공급_비중비", "서울순위|경쟁률_중앙", "서울순위|최저가점_중앙", "서울순위|미달단지비율", "서울순위|쏠림지수_군내상위10%단지의_접수비중", "서울_세지표_모두_1위", "서울단지수_일반", "서울단지수_가점"]].to_string(index=False))

# ------------------------------------------------------------ 3. 서울 vs 군 격차: 부트스트랩(4군 층화, 단지) + 순열(연도 내 라벨)
log("\n=== 3. 서울 대비 격차: 부트스트랩 95%(군별 단지 재표집) + 연도 내 라벨 순열 기준선 ===")
PAIRS = ["서울 제외 전부", "수도권(경기·인천)", "지방(비수도권)", "지방 광역시", "그 외 지방"]
GAPM = ["비중비_차", "경쟁률중앙_비", "미달비율_차(pp)", "최저가점중앙_차(점)", "쏠림지수_차(pp)"]


def comp_stats(R, S, RATE, UND, nat_req, nat_sup, SC):
    """한 집합의 지표 5개(+가점 중앙). R,S,RATE,UND = 일반 단지 배열"""
    n = len(R)
    return {"비중비": (R.sum() / nat_req) / (S.sum() / nat_sup) if n and S.sum() > 0 else np.nan, "med": np.median(RATE) if n else np.nan,
            "und": UND.mean() if n else np.nan, "top": top_share(R, R)[0] if n >= 10 else np.nan, "sc": np.median(SC) if len(SC) else np.nan}


def gaps(a, b):
    return {"비중비_차": a["비중비"] - b["비중비"], "경쟁률중앙_비": a["med"] / b["med"] if b["med"] else np.nan, "미달비율_차(pp)": 100 * (a["und"] - b["und"]),
            "최저가점중앙_차(점)": a["sc"] - b["sc"], "쏠림지수_차(pp)": 100 * (a["top"] - b["top"])}


gap_rows = []
for pname, kind, spec in [p for p in PERIODS if p[1] in ("전기간", "기간3")]:
    gp = G[pmask(G, spec)].reset_index(drop=True); vp = V[pmask(V, spec)].reset_index(drop=True)
    nat_req, nat_sup = gp.req1.sum(), gp.sup.sum()
    base = {}
    for c_ in BASE4:
        a = gp[gp.지역군 == c_]; b = vp[vp.지역군 == c_]
        base[c_] = (a.req1.values.astype(float), a.sup.values.astype(float), a.rate1.values.astype(float), a.미달_최종.values.astype(float), b.가점01_최저.values.astype(float))

    def collect(parts):  # parts: dict 기본군 -> 배열 튜플
        out = {}
        for cname, (members, _) in COMP.items():
            if cname in PAIRS or cname == "서울":
                arr = [np.concatenate([parts[m][i] for m in members]) for i in range(5)]
                out[cname] = comp_stats(arr[0], arr[1], arr[2], arr[3], nat_req_cur, nat_sup_cur, arr[4])
        return out
    # 관측
    nat_req_cur, nat_sup_cur = nat_req, nat_sup
    obs = collect(base)
    # 부트스트랩
    bs = {c_: [] for c_ in PAIRS}
    for _ in range(NBOOT):
        parts = {}
        for c_ in BASE4:
            arr = base[c_]; n = len(arr[0]); b = rng.integers(0, n, n); m = len(arr[4]); b2 = rng.integers(0, m, m)
            parts[c_] = (arr[0][b], arr[1][b], arr[2][b], arr[3][b], arr[4][b2])
        nat_req_cur = sum(p[0].sum() for p in parts.values()); nat_sup_cur = sum(p[1].sum() for p in parts.values())
        st = collect(parts)
        for c_ in PAIRS: bs[c_].append(gaps(st["서울"], st[c_]))
    nat_req_cur, nat_sup_cur = nat_req, nat_sup
    # 순열(연도 내 라벨 섞기, 비교 두 집합만)
    for c_ in PAIRS:
        members = COMP[c_][0]
        gi = gp[gp.지역군.isin(["서울"] + members)]; vi = vp[vp.지역군.isin(["서울"] + members)]
        li = (gi.지역군 == "서울").values; lv = (vi.지역군 == "서울").values
        yi = [np.where(gi.연도.values == y)[0] for y in np.unique(gi.연도.values)]; yv = [np.where(vi.연도.values == y)[0] for y in np.unique(vi.연도.values)]
        Ri, Si, RAi, Ui = gi.req1.values.astype(float), gi.sup.values.astype(float), gi.rate1.values.astype(float), gi.미달_최종.values.astype(float); SCv = vi.가점01_최저.values.astype(float)
        pm = []
        for _ in range(NPERM):
            a_, b_ = li.copy(), lv.copy()
            for ix in yi: a_[ix] = rng.permutation(a_[ix])
            for ix in yv: b_[ix] = rng.permutation(b_[ix])
            sa = comp_stats(Ri[a_], Si[a_], RAi[a_], Ui[a_], nat_req, nat_sup, SCv[b_]); sb = comp_stats(Ri[~a_], Si[~a_], RAi[~a_], Ui[~a_], nat_req, nat_sup, SCv[~b_])
            pm.append(gaps(sa, sb))
        og = gaps(obs["서울"], obs[c_])
        for m in GAPM:
            bv = np.array([x[m] for x in bs[c_]], float); pv = np.array([x[m] for x in pm], float)
            gap_rows.append({"기간": pname, "비교": f"서울 vs {c_}", "지표": m, "관측": og[m], "부트스트랩_95%하한": np.nanpercentile(bv, 2.5), "부트스트랩_95%상한": np.nanpercentile(bv, 97.5),
                             "순열기준선_2.5%": np.nanpercentile(pv, 2.5), "순열기준선_중앙": np.nanpercentile(pv, 50), "순열기준선_97.5%": np.nanpercentile(pv, 97.5),
                             "관측이_순열범위_밖": bool(og[m] < np.nanpercentile(pv, 2.5) or og[m] > np.nanpercentile(pv, 97.5)),
                             "부트스트랩이_0(경쟁률은1)을_포함": bool(np.nanpercentile(bv, 2.5) <= (1 if m == "경쟁률중앙_비" else 0) <= np.nanpercentile(bv, 97.5)),
                             "서울_단지수_일반": len(base["서울"][0]), "비교군_단지수_일반": int(sum(len(base[m_][0]) for m_ in members)),
                             "서울_단지수_가점": len(base["서울"][4]), "비교군_단지수_가점": int(sum(len(base[m_][4]) for m_ in members))})
GP = pd.DataFrame(gap_rows); save(GP, "agg_서울지방_격차_부트스트랩순열.csv")
log(GP[GP.기간 == "전기간"][["비교", "지표", "관측", "부트스트랩_95%하한", "부트스트랩_95%상한", "순열기준선_2.5%", "순열기준선_97.5%", "관측이_순열범위_밖", "서울_단지수_일반", "비교군_단지수_일반", "서울_단지수_가점", "비교군_단지수_가점"]].round(3).to_string(index=False))

# ------------------------------------------------------------ 4. 서울 자치구
log("\n=== 4. 서울 자치구(일반 단지 188 중 177) ===")
gs = G[G.SIDO == "서울"]; vs_ = V[V.SIDO == "서울"]
nat_req, nat_sup = G.req1.sum(), G.sup.sum()
rows = []
for gu, a in gs.groupby("SIGUNGU_CITY"):
    b = vs_[vs_.SIGUNGU_CITY == gu]
    d = {"자치구": gu, "단지수_일반": len(a), "접수합_1순위": int(a.req1.sum()), "공급세대합": int(a.sup.sum()),
         "접수비중_서울내": a.req1.sum() / gs.req1.sum(), "공급비중_서울내": a.sup.sum() / gs.sup.sum(), "접수비중_전국": a.req1.sum() / nat_req, "공급비중_전국": a.sup.sum() / nat_sup}
    d["접수/공급_비중비_전국기준"] = d["접수비중_전국"] / d["공급비중_전국"]
    d.update({"경쟁률_중앙": a.rate1.median(), "경쟁률_q25": a.rate1.quantile(.25), "경쟁률_q75": a.rate1.quantile(.75), "미달단지비율": a.미달_최종.mean(),
              "단지수_가점유효": len(b), "최저가점_중앙": b.가점01_최저.median() if len(b) else np.nan, "최저가점_q25": b.가점01_최저.quantile(.25) if len(b) else np.nan, "최저가점_q75": b.가점01_최저.quantile(.75) if len(b) else np.nan})
    rows.append(d)
SG = pd.DataFrame(rows).sort_values("경쟁률_중앙", ascending=False).reset_index(drop=True)
SG["표본플래그_일반"] = flag_n(SG.단지수_일반.values); SG["표본플래그_가점"] = flag_n(SG.단지수_가점유효.values)
SG["표본5이상(표 포함)"] = SG.단지수_일반 >= 5
seoul_med = gs.rate1.median(); nonseoul_med = G[G.SIDO != "서울"].rate1.median()
pbi = G[~G.SIDO.isin(["서울", "경기", "인천"])]
SG["경쟁률중앙>지방(비수도권)단지_p90"] = SG.경쟁률_중앙 > pbi.rate1.quantile(.9)
SG["경쟁률중앙>서울 제외 전부 중앙"] = SG.경쟁률_중앙 > nonseoul_med
save(SG, "agg_서울지방_서울자치구.csv")
log(SG[["자치구", "단지수_일반", "접수비중_서울내", "공급비중_서울내", "접수/공급_비중비_전국기준", "경쟁률_중앙", "경쟁률_q25", "경쟁률_q75", "미달단지비율", "단지수_가점유효", "최저가점_중앙"]].round(3).to_string(index=False))
log(f"  서울 일반 단지 {len(gs)}, 자치구 {gs.SIGUNGU_CITY.nunique()}개(5개 이상 {int((SG.단지수_일반 >= 5).sum())}개), 서울 단지 경쟁률 중앙 {seoul_med:.2f}, 서울 제외 전부 중앙 {nonseoul_med:.2f}, 지방(비수도권) p90 {pbi.rate1.quantile(.9):.2f}")
big3 = ["강남구", "서초구", "송파구"]
gs3 = gs[gs.SIGUNGU_CITY.isin(big3)]; gso = gs[~gs.SIGUNGU_CITY.isin(big3)]
log(f"  강남3구: 단지 {len(gs3)}, 서울 접수의 {gs3.req1.sum() / gs.req1.sum():.1%}, 서울 공급의 {gs3.sup.sum() / gs.sup.sum():.1%}, 전국 접수의 {gs3.req1.sum() / nat_req:.2%}, 전국 공급의 {gs3.sup.sum() / nat_sup:.2%}")
log(f"  강남3구 제외 서울: 단지 {len(gso)}, 경쟁률 중앙 {gso.rate1.median():.2f}(q25 {gso.rate1.quantile(.25):.2f}~q75 {gso.rate1.quantile(.75):.2f}), 미달 {gso.미달_최종.mean():.1%}, 비중비 {(gso.req1.sum() / nat_req) / (gso.sup.sum() / nat_sup):.2f}")
log(f"  강남3구: 경쟁률 중앙 {gs3.rate1.median():.2f}(q25 {gs3.rate1.quantile(.25):.2f}~q75 {gs3.rate1.quantile(.75):.2f}), 비중비 {(gs3.req1.sum() / nat_req) / (gs3.sup.sum() / nat_sup):.2f}")
# 서울 내 접수 상위 10% 단지
k = math.ceil(.1 * len(gs)); top = gs.sort_values("req1", ascending=False).head(k)
log(f"  서울 접수 상위 10% 단지 {k}개의 자치구: {top.SIGUNGU_CITY.value_counts().to_dict()}, 서울 접수의 {top.req1.sum() / gs.req1.sum():.1%}")
s5 = SG[SG["표본5이상(표 포함)"]]
log(f"  자치구(단지 5이상 {len(s5)}개) 중 경쟁률 중앙 > 서울 제외 전부 중앙({nonseoul_med:.2f}): {int(s5['경쟁률중앙>서울 제외 전부 중앙'].sum())}개, > 지방(비수도권) 단지 p90: {int(s5['경쟁률중앙>지방(비수도권)단지_p90'].sum())}개, 경쟁률 중앙이 10 이상: {int((s5.경쟁률_중앙 >= 10).sum())}개, 서울 전체 중앙 이상: {int((s5.경쟁률_중앙 >= seoul_med).sum())}개")
# 서울 단지(일반) 중 경쟁률 10 이상 비율, 지방 광역시 등과 비교
for nm, g in [("서울", gs), ("강남3구 제외 서울", gso), ("수도권(경기·인천)", G[G.SIDO.isin(["경기", "인천"])]), ("지방(비수도권)", pbi)]:
    log(f"  {nm}: 단지 {len(g)}, 경쟁률 10 이상 {(g.rate1 >= 10).mean():.1%}, 30 이상 {(g.rate1 >= 30).mean():.1%}, 100 이상 {(g.rate1 >= 100).mean():.1%}, 미달 {g.미달_최종.mean():.1%}")
# 강남3구 제외 서울 쏠림지수
for nm, g in [("서울", gs), ("강남3구 제외 서울", gso)]:
    r_ = g.req1.values.astype(float); b = [top_share(r_[(bb := rng.integers(0, len(r_), len(r_)))], r_[bb])[0] for _ in range(NBOOT)]
    log(f"  {nm} 쏠림지수(군내 상위10%) {top_share(r_, r_)[0]:.3f} (95% 부트스트랩 {np.percentile(b, 2.5):.3f}~{np.percentile(b, 97.5):.3f}, 단지 {len(g)})")

# ------------------------------------------------------------ 5. 지방 안의 분산(시 단위, 시도 단위)
log("\n=== 5. 지방(비수도권) 안의 분산 ===")
perm = rd("agg_지역시_접수공급비중_순열기준선.csv").set_index("지역시")
rows = []
for unit, key in [("시 단위", ["지역시", "SIDO"]), ("시도", ["SIDO"])]:
    for kk, a in G.groupby(key):
        kk = kk if isinstance(kk, tuple) else (kk,)
        if kk[-1] in ("서울",): pass
        sido = kk[-1]
        if unit == "시 단위" and kk[0] == "지역 확인 안 됨": continue
        b = V[(V.지역시 == kk[0]) & (V.SIDO == sido)] if unit == "시 단위" else V[V.SIDO == sido]
        d = {"단위": unit, "지역": kk[0], "SIDO": sido, "지역군": make_grp(pd.Series([sido]))[0], "단지수_일반": len(a), "공급세대합": int(a.sup.sum()), "접수합_1순위": int(a.req1.sum()),
             "접수/공급_비중비": (a.req1.sum() / nat_req) / (a.sup.sum() / nat_sup), "경쟁률_중앙": a.rate1.median(), "경쟁률_q25": a.rate1.quantile(.25), "경쟁률_q75": a.rate1.quantile(.75),
             "경쟁률_p90": a.rate1.quantile(.9), "경쟁률10이상_단지비율": (a.rate1 >= 10).mean(), "미달단지비율": a.미달_최종.mean(), "단지수_가점유효": len(b),
             "최저가점_중앙": b.가점01_최저.median() if len(b) else np.nan, "최저가점_q25": b.가점01_최저.quantile(.25) if len(b) else np.nan, "최저가점_q75": b.가점01_최저.quantile(.75) if len(b) else np.nan}
        d["순열기준선대비(연도내 지역라벨, 시 단위·단지5이상만)"] = perm.loc[kk[0], "기준선대비"] if unit == "시 단위" and kk[0] in perm.index else ""
        rows.append(d)
LD = pd.DataFrame(rows)
LD["표본플래그_일반"] = flag_n(LD.단지수_일반.values); LD["표본플래그_가점"] = flag_n(LD.단지수_가점유효.values)
s_q25, s_med, s_q75 = gs.rate1.quantile(.25), gs.rate1.median(), gs.rate1.quantile(.75)
LD["경쟁률중앙>=서울단지_q25"] = LD.경쟁률_중앙 >= s_q25
LD["경쟁률중앙>=서울단지_중앙"] = LD.경쟁률_중앙 >= s_med
sg_q25 = vs_.가점01_최저.quantile(.25)
LD["최저가점중앙>=서울단지_q25"] = LD.최저가점_중앙 >= sg_q25
LD["서울수준_쏠림_표시(단지5이상 & 경쟁률중앙>=서울q25)"] = (LD.단지수_일반 >= 5) & LD["경쟁률중앙>=서울단지_q25"]
LD = LD[LD.SIDO.map(lambda s: make_grp(pd.Series([s]))[0]) != "서울"]
save(LD.sort_values(["단위", "지역군", "경쟁률_중앙"], ascending=[True, True, False]), "agg_서울지방_지방시단위분포.csv")
log(f"  서울 단지 경쟁률 q25 {s_q25:.2f} / 중앙 {s_med:.2f} / q75 {s_q75:.2f}, 서울 단지 최저가점 q25 {sg_q25:.1f} (가점 {len(vs_)}단지). 이 값을 '서울 수준' 기준선으로 쓴다(임의 기준).")
LP = LD[(LD.단위 == "시 단위") & LD.지역군.isin(BASE4[2:])]
LP5 = LP[LP.단지수_일반 >= 5]
log(f"  지방(비수도권) 시 단위 지역 {len(LP)}개(일반 단지>0), 단지 5이상 {len(LP5)}개, 1~2단지(표본적음) {int((LP.단지수_일반 <= 2).sum())}개, 3~4단지 {int(LP.단지수_일반.between(3, 4).sum())}개")
log(f"  단지 5이상 지역의 경쟁률 중앙들의 분포: 중앙 {LP5.경쟁률_중앙.median():.2f}, q25 {LP5.경쟁률_중앙.quantile(.25):.2f}, q75 {LP5.경쟁률_중앙.quantile(.75):.2f}, 최소 {LP5.경쟁률_중앙.min():.2f}, 최대 {LP5.경쟁률_중앙.max():.2f}")
for grp_, a in LP5.groupby("지역군"):
    log(f"    {grp_}: 지역 {len(a)}개, 경쟁률 중앙들의 중앙 {a.경쟁률_중앙.median():.2f}(q25 {a.경쟁률_중앙.quantile(.25):.2f}~q75 {a.경쟁률_중앙.quantile(.75):.2f}, {a.경쟁률_중앙.min():.2f}~{a.경쟁률_중앙.max():.2f})")
cols = ["지역", "지역군", "단지수_일반", "경쟁률_중앙", "경쟁률_q25", "경쟁률_q75", "미달단지비율", "접수/공급_비중비", "단지수_가점유효", "최저가점_중앙", "순열기준선대비(연도내 지역라벨, 시 단위·단지5이상만)"]
log("  높은 쪽 10(단지 5이상):\n" + LP5.sort_values("경쟁률_중앙", ascending=False).head(10)[cols].round(3).to_string(index=False))
log("  낮은 쪽 10(단지 5이상):\n" + LP5.sort_values("경쟁률_중앙").head(10)[cols].round(3).to_string(index=False))
log("  지방 중 서울 수준(경쟁률 중앙 >= 서울 단지 q25, 단지 5이상):\n" + LP5[LP5["경쟁률중앙>=서울단지_q25"]][cols].round(3).to_string(index=False))
log("  지방 중 경쟁률 중앙 >= 서울 단지 중앙(단지 5이상): " + str(LP5[LP5["경쟁률중앙>=서울단지_중앙"]].지역.tolist()))
log("  단지 1~4개 지역 중 경쟁률 중앙 >= 서울 q25(표본 적음, 참고): " + str(LP[(LP.단지수_일반 < 5) & LP["경쟁률중앙>=서울단지_q25"]][["지역", "단지수_일반", "경쟁률_중앙"]].round(2).values.tolist()))
LS = LD[(LD.단위 == "시도") & LD.지역군.isin(BASE4[2:])].sort_values("경쟁률_중앙", ascending=False)
log("  지방 시도(12개) 단지 경쟁률 중앙:\n" + LS[["지역", "지역군", "단지수_일반", "경쟁률_중앙", "경쟁률_q25", "경쟁률_q75", "미달단지비율", "접수/공급_비중비", "단지수_가점유효", "최저가점_중앙"]].round(3).to_string(index=False))
# 지방 단지 단위 상위
gtop = pbi.sort_values("rate1", ascending=False).head(10)[["HOUSE_MANAGE_NO", "지역시", "공고월", "sup", "req1", "rate1"]]
log("  지방(비수도권) 단지 경쟁률 상위 10:\n" + gtop.round(1).to_string(index=False))
for thr in [10, 30, 100]:
    a = pbi[pbi.rate1 >= thr]; log(f"  지방(비수도권) 단지 중 경쟁률 {thr} 이상: {len(a)}/{len(pbi)}({len(a) / len(pbi):.1%}), 이 중 세종 {int((a.SIDO == '세종').sum())}, 대구 {int((a.SIDO == '대구').sum())}")
# 지방 광역시 5개 시도별
log("  지방 광역시 5개 시도: " + str({s: (int((G.SIDO == s).sum()), round(float(G[G.SIDO == s].rate1.median()), 2)) for s in METRO5}))

# ------------------------------------------------------------ 6. 민감도: 지역군 경계
log("\n=== 6. 지역군 경계 민감도(전기간) ===")


def variant(name, grpfun, desc):
    gname = grpfun(u.SIDO.values, u.SIGUNGU_CITY.values)
    uu = u.assign(군=gname); out = []
    gg = uu[uu.has_일반]; vv = uu[uu.가점유효_01]
    for c_ in sorted(set(gname), key=lambda x: (x != "서울", x)):
        a = gg[gg.군 == c_]; b = vv[vv.군 == c_]
        r_ = a.req1.values.astype(float)
        out.append({"변형": name, "설명": desc, "지역군": c_, "단지수_일반": len(a), "접수/공급_비중비": (a.req1.sum() / nat_req) / (a.sup.sum() / nat_sup),
                    "경쟁률_중앙": a.rate1.median(), "미달단지비율": a.미달_최종.mean(), "단지수_가점유효": len(b), "최저가점_중앙": b.가점01_최저.median(),
                    "쏠림지수": top_share(r_, r_)[0] if len(a) >= 10 else np.nan})
    d = pd.DataFrame(out); s_ = d[d.지역군 == "서울"].iloc[0]; o = d[~d.지역군.isin(["서울", "제외", "서울 강남3구"])]
    d["서울이_비중비·경쟁률·가점_모두_1위"] = bool((s_["접수/공급_비중비"] > o["접수/공급_비중비"].max()) and (s_["경쟁률_중앙"] > o["경쟁률_중앙"].max()) and (s_["최저가점_중앙"] > o["최저가점_중앙"].max()))
    d["서울/군_경쟁률중앙비"] = s_["경쟁률_중앙"] / d["경쟁률_중앙"]; d["서울-군_미달비율차(pp)"] = 100 * (s_["미달단지비율"] - d["미달단지비율"]); d["서울-군_최저가점중앙차(점)"] = s_["최저가점_중앙"] - d["최저가점_중앙"]
    return d


def sido_map(mapping, seoul_excl=None):
    def f(sido, gu):
        r = np.array([mapping.get(s, "그 외 지방") for s in sido], dtype=object)
        if seoul_excl: r = np.where((sido == "서울") & np.isin(gu, seoul_excl), "서울 강남3구", r)
        return r
    return f


M0 = {"서울": "서울", "경기": BASE4[1], "인천": BASE4[1], **{s: BASE4[2] for s in METRO5}}
V_ = []
V_.append(variant("V0 기본", sido_map(M0), "서울 / 경기·인천 / 부산·대구·광주·대전·울산 / 나머지(세종·제주 포함)"))
V_.append(variant("V1 세종을 광역시군으로", sido_map({**M0, "세종": BASE4[2]}), "세종 20단지를 지방 광역시로 이동"))
V_.append(variant("V2 광주를 그 외 지방으로", sido_map({**M0, "광주": "그 외 지방"}), "전남광주통합 표기를 따라 광주·전남을 한 덩어리(그 외 지방)로 취급"))
V_.append(variant("V3 인천을 광역시군으로", sido_map({**M0, "인천": BASE4[2]}), "수도권 = 경기만, 인천은 지방 광역시군"))
V_.append(variant("V4 세종·제주를 제외", sido_map({**M0, "세종": "제외", "제주": "제외"}), "세종·제주 단지를 그 외 지방에서 빼고 '제외'로 둠"))
V_.append(variant("V5 강남3구를 서울에서 분리", sido_map(M0, seoul_excl=big3), "서울을 강남·서초·송파와 나머지 서울로 분리"))
SV = pd.concat(V_, ignore_index=True)
# V4/V5 비교용: 제외 군은 비교에서 빼기 어렵지만 행으로 남긴다
save(SV, "agg_서울지방_민감도.csv")
log(SV[["변형", "지역군", "단지수_일반", "접수/공급_비중비", "경쟁률_중앙", "미달단지비율", "단지수_가점유효", "최저가점_중앙", "쏠림지수", "서울이_비중비·경쟁률·가점_모두_1위"]].round(3).to_string(index=False))
# V5의 '서울 강남3구'는 서울이 아님 -> 서울 행이 '서울(강남3구 제외)'로 읽힘; 위 판정에서 강남3구가 서울 아닌 군으로 들어가 판정이 False일 수 있음(의도)

# ------------------------------------------------------------ 7. 대안 해석 보조: 상한제·투기과열·조정대상, 공급 규모, 접수 총량
log("\n=== 7. 대안 해석 보조(단지 단위 기술 통계, 인과 아님) ===")
rows = []
for flag in ["PARCPRC_ULS_AT", "SPECLT_RDN_EARTH_AT", "MDAT_TRGET_AREA_SECD"]:
    for c_ in BASE4 + ["지방(비수도권)"]:
        members = COMP[c_][0] if c_ in COMP else [c_]
        for val in ["Y", "N"]:
            a = G[G.지역군.isin(members) & (G[flag] == val)]
            rows.append({"플래그": {"PARCPRC_ULS_AT": "분양가상한제", "SPECLT_RDN_EARTH_AT": "투기과열지구", "MDAT_TRGET_AREA_SECD": "조정대상지역"}[flag], "값": val, "지역군": c_, "단지수_일반": len(a),
                         "군내_단지비율": len(a) / len(G[G.지역군.isin(members)]), "경쟁률_중앙": a.rate1.median() if len(a) else np.nan, "경쟁률_q25": a.rate1.quantile(.25) if len(a) else np.nan,
                         "경쟁률_q75": a.rate1.quantile(.75) if len(a) else np.nan, "미달단지비율": a.미달_최종.mean() if len(a) else np.nan, "표본플래그": flag_n(np.array([len(a)]))[0]})
AL = pd.DataFrame(rows)
rows = []
for c_ in COMP:
    a = G[G.지역군.isin(COMP[c_][0])]
    rows.append({"플래그": "단지당 공급세대", "값": "", "지역군": c_, "단지수_일반": len(a), "군내_단지비율": np.nan, "경쟁률_중앙": a.sup.median(), "경쟁률_q25": a.sup.quantile(.25), "경쟁률_q75": a.sup.quantile(.75), "미달단지비율": np.nan, "표본플래그": ""})
for c_ in ["서울", "수도권(경기·인천)", "지방(비수도권)"]:
    a = G[G.지역군.isin(COMP[c_][0])]
    rows.append({"플래그": "공급세대-경쟁률 Spearman rho", "값": f"{a.sup.corr(a.rate1, method='spearman'):.3f}", "지역군": c_, "단지수_일반": len(a), "군내_단지비율": np.nan, "경쟁률_중앙": np.nan, "경쟁률_q25": np.nan, "경쟁률_q75": np.nan, "미달단지비율": np.nan, "표본플래그": ""})
AL = pd.concat([AL, pd.DataFrame(rows)], ignore_index=True).rename(columns={"경쟁률_중앙": "중앙(경쟁률 또는 공급세대)", "경쟁률_q25": "q25", "경쟁률_q75": "q75"})
save(AL, "agg_서울지방_대안해석_보조.csv")
log(AL[AL.플래그 == "분양가상한제"].round(3).to_string(index=False)); log(AL[AL.플래그 == "단지당 공급세대"].round(1).to_string(index=False))
# 접수 총량 변화(군별) 2020 -> 2025, 2026
pv = T[T.기간종류 == "연도"].pivot(index="지역군", columns="기간", values="접수합_1순위")
log("  군별 1순위 접수합 [단지 기준 합]:\n" + pv.to_string())
log("  2025/2020 접수 비율: " + str((pv["2025"] / pv["2020"]).round(3).to_dict()))
sh = T[(T.기간종류 == "연도") & T.지역군.isin(BASE4)].pivot(index="지역군", columns="기간", values="접수비중")
log("  군별 접수비중(연도):\n" + sh.round(3).to_string())
sp = T[(T.기간종류 == "연도") & T.지역군.isin(BASE4)].pivot(index="지역군", columns="기간", values="공급비중")
log("  군별 공급비중(연도):\n" + sp.round(3).to_string())
for m in ["경쟁률_중앙", "미달단지비율", "쏠림지수_군내상위10%단지의_접수비중", "최저가점_중앙", "접수/공급_비중비", "단지수_일반", "단지수_가점유효"]:
    log(f"  {m}(연도별):\n" + T[(T.기간종류 == "연도") & T.지역군.isin(BASE4)].pivot(index="지역군", columns="기간", values=m).round(3).to_string())
log("  기간3:\n" + T[(T.기간종류 == "기간3") & T.지역군.isin(COMP.keys())][["지역군", "기간", "단지수_일반", "접수/공급_비중비", "경쟁률_중앙", "경쟁률_q25", "경쟁률_q75", "미달단지비율", "단지수_가점유효", "최저가점_중앙", "쏠림지수_군내상위10%단지의_접수비중"]].round(3).to_string(index=False))

# 쏠림지수 기계적 효과: 접수 총량이 줄면 군내 상위10% 비중이 어떻게 변하나(군별 연도 내 접수합 대비) - 군내 단지 수와 접수합 병기
log("\n[8] 연도별 쏠림지수 + 95% 부트스트랩 (군내 상위 10% 단지의 접수 비중, 단지 10 이상만)")
log(T[(T.기간종류 == "연도") & T.지역군.isin(["서울", "수도권(경기·인천)", "지방 광역시", "그 외 지방", "서울 제외 전부"])][["지역군", "기간", "단지수_일반", "쏠림지수_군내상위10%단지의_접수비중", "쏠림지수_95%하한", "쏠림지수_95%상한"]].round(3).to_string(index=False))

# ------------------------------------------------------------ 9. 포함률: 지역마스터의 APT 공고 대비 일반 경쟁률 API에 있는 단지 (군별·연도별)
log("\n=== 9. API 포함률(지역마스터 HOUSE_SECD_NM=APT 2,829 대비 일반 경쟁률 단지) ===")
ms = pd.read_csv(OUT.parent.parent / "collect" / "sale_info" / "data_2026-12-14_결합_지역마스터.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
ma = ms[ms.HOUSE_SECD_NM == "APT"].copy(); assert ma.HOUSE_MANAGE_NO.is_unique and len(ma) == 2829
ma["일반포함"] = ma.HOUSE_MANAGE_NO.isin(set(G.HOUSE_MANAGE_NO)); assert ma.일반포함.sum() == 2531
ma["지역군"] = make_grp(ma.SIDO); ma["연도"] = ma.RCRIT_PBLANC_DE.str[:4]
cv = []
for per in ["전기간"] + [str(y) for y in range(2020, 2027)]:
    mm = ma if per == "전기간" else ma[ma.연도 == per]
    for c_, (members, _) in COMP.items():
        a = mm[mm.지역군.isin(members)]
        cv.append({"기간": per, "지역군": c_, "APT_공고_단지(마스터)": len(a), "일반경쟁률_단지": int(a.일반포함.sum()), "포함률": a.일반포함.mean() if len(a) else np.nan})
CV = pd.DataFrame(cv); save(CV, "agg_서울지방_API포함률.csv")
log(CV.pivot(index="지역군", columns="기간", values="포함률").round(3).to_string())
log(CV[CV.기간 == "전기간"].to_string(index=False))

# ------------------------------------------------------------ 10. 분양가(대안 해석): 단지 분양가/공급면적 분위 구간별로 군 비교 (단위 미확인, 구간은 전국 4분위)
log("\n=== 10. 분양가 구간별 비교(단지 = 주택형 최고분양금액/공급면적의 중앙값; 금액 단위 미확인이라 구간은 전국 4분위로만 사용) ===")
md = pd.read_csv(OUT.parent.parent / "collect" / "sale_info" / "data_2026-12-14_getAPTLttotPblancMdl.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
assert not md.duplicated(["HOUSE_MANAGE_NO", "MODEL_NO"]).any()
md["amt"] = pd.to_numeric(md.LTTOT_TOP_AMOUNT, errors="coerce"); md["ar"] = pd.to_numeric(md.SUPLY_AR, errors="coerce")
md = md[md.HOUSE_MANAGE_NO.isin(set(G.HOUSE_MANAGE_NO)) & (md.amt > 0) & (md.ar > 0)].copy(); md["ppa"] = md.amt / md.ar
pp = md.groupby("HOUSE_MANAGE_NO").ppa.median().rename("분양가_면적당")
Gp = G.merge(pp, on="HOUSE_MANAGE_NO", how="left", validate="1:1")
log(f"  일반 단지 {len(G):,} 중 분양가 있는 단지 {int(Gp.분양가_면적당.notna().sum()):,}(없는 단지 {int(Gp.분양가_면적당.isna().sum())}), 분양가 열 0 이하·결측 주택형은 제외")
Gp = Gp[Gp.분양가_면적당.notna()].copy()
qs = Gp.분양가_면적당.quantile([.25, .5, .75]).values
Gp["분양가구간"] = np.select([Gp.분양가_면적당 <= qs[0], Gp.분양가_면적당 <= qs[1], Gp.분양가_면적당 <= qs[2]], ["1(하위25%)", "2", "3"], "4(상위25%)")
rows = []
for c_ in ["서울", "수도권(경기·인천)", "지방(비수도권)"]:
    a = Gp[Gp.지역군.isin(COMP[c_][0])]
    rows.append({"지역군": c_, "분양가구간": "전체", "단지수_일반": len(a), "군내_단지비율": 1.0, "분양가_면적당_중앙": a.분양가_면적당.median(), "경쟁률_중앙": a.rate1.median(), "경쟁률_q25": a.rate1.quantile(.25), "경쟁률_q75": a.rate1.quantile(.75), "미달단지비율": a.미달_최종.mean()})
    for bnd, b in a.groupby("분양가구간"):
        rows.append({"지역군": c_, "분양가구간": bnd, "단지수_일반": len(b), "군내_단지비율": len(b) / len(a), "분양가_면적당_중앙": b.분양가_면적당.median(), "경쟁률_중앙": b.rate1.median(), "경쟁률_q25": b.rate1.quantile(.25), "경쟁률_q75": b.rate1.quantile(.75), "미달단지비율": b.미달_최종.mean()})
PB = pd.DataFrame(rows); PB["표본플래그"] = flag_n(PB.단지수_일반.values); PB["구간경계(전국 4분위, 금액/면적 단위 미확인)"] = f"{qs[0]:.1f} / {qs[1]:.1f} / {qs[2]:.1f}"
save(PB, "agg_서울지방_분양가구간별.csv"); log(PB.round(3).to_string(index=False))

(OUT / "analysis_서울지방비교_log.txt").write_text("\n".join(LOG), encoding="utf-8")
print("완료")
