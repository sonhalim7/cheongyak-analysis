# 청약 2차 분석(단지 단위). 실행: python -I analysis_2차.py  (원본은 읽기만, 산출물은 이 폴더에만 쓴다)
import math, re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]  # 저장소 루트
API = ROOT / "collect" / "extra_data" / "special_supply_api"
BUN = ROOT / "collect" / "sale_info"
ADD = ROOT / "collect" / "extra_data"
OUT = Path(__file__).resolve().parent
OUT.mkdir(parents=True, exist_ok=True)
RNG_SEED = 20261214
NPERM = 1000
NBOOT = 500
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


def rd(p):
    return pd.read_csv(p, encoding="utf-8-sig", dtype=str, keep_default_na=False)


def save(df, name):
    df.to_csv(OUT / name, index=False, encoding="utf-8-sig")
    log(f"[저장] {name}: {len(df):,}행 x {df.shape[1]}열")


def qd(x, p=""):
    x = pd.Series(x, dtype=float).dropna()
    if len(x) == 0:
        return {f"{p}n": 0}
    return {f"{p}n": len(x), f"{p}중앙": x.median(), f"{p}q25": x.quantile(.25), f"{p}q75": x.quantile(.75),
            f"{p}p10": x.quantile(.10), f"{p}p90": x.quantile(.90), f"{p}min": x.min(), f"{p}max": x.max()}


def gini(x):
    x = np.sort(np.asarray(x, float)); n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum())) if x.sum() > 0 else np.nan


def top_share(sel, req, sup, frac=0.10):
    """sel 값이 큰 순으로 상위 ceil(frac*n)개 단지. 반환: (접수비중, 공급비중, 개수)"""
    n = len(sel); k = max(1, math.ceil(frac * n))
    idx = np.argsort(-np.asarray(sel, float), kind="stable")[:k]
    return req[idx].sum() / req.sum(), sup[idx].sum() / sup.sum(), k


def flag_n(n, lo=2, mid=4):
    return np.where(n <= lo, "표본적음", np.where(n <= mid, "표본주의", ""))


def pdate(s):
    return pd.to_datetime(s.str.replace("-", "", regex=False), format="%Y%m%d", errors="coerce")


# ---------------------------------------------------------------- 0. 로드
log("=== 0. 로드(전부 문자열, utf-8-sig, keep_default_na=False) ===")
cm = rd(API / "data_2026-12-14_getAPTLttotPblancCmpet.csv")
sc = rd(BUN / "data_2026-12-14_결합_가점.csv")
sp = rd(BUN / "data_2026-12-14_결합_특별공급신청현황.csv")
ms = rd(BUN / "data_2026-12-14_결합_지역마스터.csv")
det = rd(BUN / "data_2026-12-14_getAPTLttotPblancDetail.csv")
mdl = rd(BUN / "data_2026-12-14_getAPTLttotPblancMdl.csv")
for n, d in [("경쟁률(APT)", cm), ("가점 결합", sc), ("특공신청현황 결합", sp), ("지역마스터", ms), ("APT Detail", det), ("APT Mdl", mdl)]:
    log(f"  {n}: {d.shape[0]:,}행 x {d.shape[1]}열")
assert ms.HOUSE_MANAGE_NO.is_unique and det.HOUSE_MANAGE_NO.is_unique
assert not mdl.duplicated(["HOUSE_MANAGE_NO", "MODEL_NO"]).any()

# ---------------------------------------------------------------- A1. 경쟁률 행 파싱
log("\n=== A1. 경쟁률 행 파싱 (56,694행, 행 단위 = 단지x주택형x순위x거주구분) ===")
r = cm.CMPET_RATE
cm["rate_kind"] = np.select([r.str.startswith("("), r == "-", r == ""], ["미달표기", "대시", "빈칸"], "숫자")
log("  CMPET_RATE 종류:", cm.rate_kind.value_counts().to_dict())
cm["tri_N"] = pd.to_numeric(r.where(cm.rate_kind == "미달표기").str.replace(r"[()△,]", "", regex=True), errors="coerce")
cm["rate_api"] = pd.to_numeric(r.where(cm.rate_kind == "숫자").str.replace(",", "", regex=False), errors="coerce")
assert cm.tri_N[cm.rate_kind == "미달표기"].notna().all() and cm.rate_api[cm.rate_kind == "숫자"].notna().all()
log("  쉼표 포함 CMPET_RATE 칸:", int(r.str.contains(",").sum()), "(쉼표 제거 후 변환, 변환 후 NaN 잔여 0)")
cm["req"] = cm.REQ_CNT.astype(int)
cm["sup"] = cm.SUPLY_HSHLDCO.astype(int)
cm["미달여부_행"] = cm.rate_kind == "미달표기"
cm["미달세대수_행(API표기)"] = cm.tri_N.where(cm.미달여부_행)
cm["rate_calc"] = cm.req / cm.sup
# 대조 1: 숫자 칸 vs 접수/공급 직접 재계산
nu = cm[cm.rate_kind == "숫자"]
dif = (nu.rate_api - nu.rate_calc)
ok = dif.abs() <= 0.0051
log(f"  [대조1] 숫자 {len(nu):,}행 중 |API-재계산|<=0.005: {int(ok.sum()):,}행({ok.mean():.1%}). 불일치 {int((~ok).sum()):,}행")
bad = nu[~ok]
log(f"    불일치 행의 거주구분: {bad.RESIDE_SECD.value_counts().to_dict()}, API>재계산인 행 {int((bad.rate_api > bad.rate_calc).sum()):,}/{len(bad):,}"
    " (분모가 단지 전체 공급세대보다 작은 지역배정분일 가능성, 확인 못 함)")
# 대조 2: (△N) = 공급 - 누적접수 (거주구분 순서 01->03->02, 순위 1->2)
order = {"01": 0, "03": 1, "02": 2}
cs = cm.assign(_o=cm.RESIDE_SECD.map(order)).sort_values(["HOUSE_MANAGE_NO", "HOUSE_TY", "MODEL_NO", "SUBSCRPT_RANK_CODE", "_o"])
cs["cum"] = cs.groupby(["HOUSE_MANAGE_NO", "HOUSE_TY", "MODEL_NO"]).req.cumsum()
tri = cs[cs.rate_kind == "미달표기"]
okt = (tri.sup - tri.cum) == tri.tri_N
log(f"  [대조2] (△N) {len(tri):,}행 중 N == 공급-누적접수(순위1->2, 해당->기타경기->기타지역): {int(okt.sum()):,}행({okt.mean():.1%}), 불일치 {int((~okt).sum()):,}행(거주구분 {tri[~okt].RESIDE_SECD.value_counts().to_dict()})")
# 대조 3: 대시 / 빈칸
dsh = cm[cm.rate_kind == "대시"]; bl = cm[cm.rate_kind == "빈칸"]
log(f"  [대조3] '-' {len(dsh):,}행: 접수0 {int((dsh.req == 0).sum()):,}행, 접수>0 {int((dsh.req > 0).sum()):,}행(앞 순서에서 공급이 이미 찬 뒤의 칸으로 보임, 확정 못 함). 빈칸 {len(bl)}행 전부 접수 {sorted(bl.req.unique())}")
z = cm[(cm.rate_kind == "숫자") & (cm.rate_api == 0)]
log(f"  접수 0건 '0.00' 행 {len(z)}, 접수<공급인데 (△)표기 없는 숫자 행: {int(((cm.rate_kind == '숫자') & (cm.req < cm.sup)).sum()):,}")
save(cm[["HOUSE_MANAGE_NO", "PBLANC_NO", "MODEL_NO", "HOUSE_TY", "SUBSCRPT_RANK_CODE", "RESIDE_SECD", "sup", "req", "CMPET_RATE",
         "rate_kind", "rate_api", "미달여부_행", "미달세대수_행(API표기)", "rate_calc"]], "data_2026-12-14_경쟁률_행파싱사본.csv")

# ---------------------------------------------------------------- A2. 주택형 -> 단지
log("\n=== A2. 단지x주택형 집계(공급세대 가중 = 합계 비율) ===")
K = ["HOUSE_MANAGE_NO", "PBLANC_NO", "MODEL_NO", "HOUSE_TY"]
assert cm.groupby(K).sup.nunique().max() == 1
rows_per = cm.groupby(K).size()
log("  주택형당 행 수 분포:", rows_per.value_counts().to_dict(), "(4=순위2x거주2, 6=거주 3종)")
h = cm.groupby(K).agg(sup=("sup", "first")).reset_index()
p1 = cm[cm.SUBSCRPT_RANK_CODE == "1"].pivot_table(index=K, columns="RESIDE_SECD", values="req", aggfunc="sum", fill_value=0)
p1.columns = [f"req1_{c}" for c in p1.columns]
p2 = cm[cm.SUBSCRPT_RANK_CODE == "2"].groupby(K).req.sum().rename("req2")
h = h.merge(p1.reset_index(), on=K, how="left", validate="1:1").merge(p2.reset_index(), on=K, how="left", validate="1:1")
for c_ in ["req1_01", "req1_02", "req1_03", "req2"]:
    h[c_] = h[c_].fillna(0).astype(int)
h["req1"] = h.req1_01 + h.req1_02 + h.req1_03
h["reqall"] = h.req1 + h.req2
h["rate1"] = h.req1 / h.sup
h["rate_all"] = h.reqall / h.sup
h["미달세대수"] = (h.sup - h.reqall).clip(lower=0)
h["미달_최종"] = h.reqall < h.sup
h["미달_1순위"] = h.req1 < h.sup
log(f"  행 수 {len(cm):,} -> 주택형 {len(h):,} (단지 {h.HOUSE_MANAGE_NO.nunique():,}). 공급세대 0 주택형: {int((h.sup == 0).sum())}")
log(f"  주택형 미달(최종, 1+2순위<공급) {int(h.미달_최종.sum()):,}/{len(h):,}={h.미달_최종.mean():.1%}, 1순위 미달 {int(h.미달_1순위.sum()):,}={h.미달_1순위.mean():.1%}")
log(f"  주택형 1순위 경쟁률: 중앙 {h.rate1.median():.2f}, q25 {h.rate1.quantile(.25):.2f}, q75 {h.rate1.quantile(.75):.2f}, 최대 {h.rate1.max():.1f}")

g = h.groupby("HOUSE_MANAGE_NO")
d1 = g.agg(n_주택형=("sup", "size"), sup=("sup", "sum"), req1=("req1", "sum"), req2=("req2", "sum"), reqall=("reqall", "sum"),
           미달세대수=("미달세대수", "sum"), 미달주택형수=("미달_최종", "sum"), 주택형rate1_중앙=("rate1", "median")).reset_index()
d1["rate1"] = d1.req1 / d1.sup
d1["rate_all"] = d1.reqall / d1.sup
d1["미달_최종"] = d1.reqall < d1.sup
d1["미달_1순위"] = d1.req1 < d1.sup
d1["일부주택형_미달"] = d1.미달주택형수 > 0
log(f"  단지 {len(d1):,}: 가중 경쟁률(합계비) 중앙 {d1.rate1.median():.2f}, 주택형 단순 중앙값의 단지 중앙 {d1.주택형rate1_중앙.median():.2f}")
log(f"  단지 미달(최종) {int(d1.미달_최종.sum()):,}={d1.미달_최종.mean():.1%} / 1순위 미달 {int(d1.미달_1순위.sum()):,}={d1.미달_1순위.mean():.1%} / 일부 주택형이라도 미달 {int(d1.일부주택형_미달.sum()):,}={d1.일부주택형_미달.mean():.1%}")
log(f"  가중 vs 단순: 가중 미달 판정과 '모든 주택형 미달' 불일치 단지 {int((d1.미달_최종 != (d1.미달주택형수 == d1.n_주택형)).sum()):,}")
save(h, "data_2026-12-14_주택형_일반공급집계.csv")

# ---------------------------------------------------------------- A3. 지역/연도 부여
log("\n=== A3. 지역(시 단위)·연도(공고일) 부여 ===")
ids_c = set(d1.HOUSE_MANAGE_NO); ids_s = set(sc.HOUSE_MANAGE_NO); ids_p = set(sp.HOUSE_MANAGE_NO)
U = sorted(ids_c | ids_s | ids_p)
log(f"  단지 수: 경쟁률 {len(ids_c):,}, 가점 {len(ids_s):,}, 특공 {len(ids_p):,}, 합집합 {len(U):,}, 교집합(3종) {len(ids_c & ids_s & ids_p):,}")
log(f"  경쟁률only {len(ids_c - ids_s - ids_p)}, 가점에만 있고 경쟁률에 없는 단지 {len(ids_s - ids_c):,}, 경쟁률에만 있고 가점에 없는 단지 {len(ids_c - ids_s):,}")
u = pd.DataFrame({"HOUSE_MANAGE_NO": U})
mm = ms[["HOUSE_MANAGE_NO", "HOUSE_NM", "HOUSE_SECD_NM", "RCRIT_PBLANC_DE", "SIDO", "SIGUNGU", "SIGUNGU_CITY", "PARSE_STAT"]]
u = u.merge(mm, on="HOUSE_MANAGE_NO", how="left", validate="1:1", indicator=True)
log(f"  단지 합집합 {len(u):,} x 지역마스터 left merge(validate 1:1): 매칭 {int((u._merge == 'both').sum()):,}, 미매칭 {int((u._merge == 'left_only').sum())}, 행 수 {len(U):,} -> {len(u):,}")
u = u.drop(columns="_merge")
u["공고일"] = pdate(u.RCRIT_PBLANC_DE)
log(f"  공고일 길이 분포 {u.RCRIT_PBLANC_DE.str.len().value_counts().to_dict()}, 파싱 실패 {int(u.공고일.isna().sum())}, 범위 {u.공고일.min().date()}~{u.공고일.max().date()}")
u["연도"] = u.공고일.dt.year
u["공고월"] = u.공고일.dt.strftime("%Y-%m")
u["기간3"] = np.select([u.연도 <= 2021, u.연도 <= 2023], ["2020~2021", "2022~2023"], "2024~2026")
# 결정(인천 처리): SIDO=인천은 구·시군구 빈칸 포함 모두 '인천 전체'(지도 경계 key와 동일) 한 칸
u["지역시"] = np.where(u.SIDO == "인천", "인천 전체", np.where(u.SIGUNGU_CITY == "", "지역 확인 안 됨", u.SIDO + " " + u.SIGUNGU_CITY))
INC_BLANK = int(((u.SIDO == "인천") & (u.SIGUNGU_CITY == "")).sum())
log(f"  인천 합산: SIDO=인천 단지 {int((u.SIDO == '인천').sum())}(경쟁률/가점/특공 합집합), 이 중 시군구 빈칸 {INC_BLANK}. 구별 값은 만들지 않음")
nb = {k: int(((u.지역시 == "지역 확인 안 됨") & u[f"has_{k}"]).sum()) if f"has_{k}" in u else None for k in []}
u["has_일반"] = u.HOUSE_MANAGE_NO.isin(ids_c)
u["has_가점"] = u.HOUSE_MANAGE_NO.isin(ids_s)
u["has_특공"] = u.HOUSE_MANAGE_NO.isin(ids_p)
log(f"  '지역 확인 안 됨'(시군구 빈칸) 단지: 합집합 {int((u.지역시 == '지역 확인 안 됨').sum())}, 일반 {int(((u.지역시 == '지역 확인 안 됨') & u.has_일반).sum())}, 가점 {int(((u.지역시 == '지역 확인 안 됨') & u.has_가점).sum())}, 특공 {int(((u.지역시 == '지역 확인 안 됨') & u.has_특공).sum())}. 시도는 전부 있음(빈칸 {int((u.SIDO == '').sum())})")
log(f"  시 단위 지역 수(지역 확인 안 됨 제외): {u[u.지역시 != '지역 확인 안 됨'].지역시.nunique()} (일반 {u[u.has_일반 & (u.지역시 != '지역 확인 안 됨')].지역시.nunique()}, 가점 {u[u.has_가점 & (u.지역시 != '지역 확인 안 됨')].지역시.nunique()})")
log("  분양구분(HOUSE_SECD_NM) 단지 수 - 일반 경쟁률 단지:", u[u.has_일반].HOUSE_SECD_NM.value_counts().to_dict(),
    "/ 가점 단지:", u[u.has_가점].HOUSE_SECD_NM.value_counts().to_dict(), "/ 특공 단지:", u[u.has_특공].HOUSE_SECD_NM.value_counts().to_dict())
dd = det[["HOUSE_MANAGE_NO", "RCEPT_ENDDE", "HOUSE_DTL_SECD_NM", "SPECLT_RDN_EARTH_AT", "MDAT_TRGET_AREA_SECD", "PARCPRC_ULS_AT", "TOT_SUPLY_HSHLDCO"]]
u = u.merge(dd, on="HOUSE_MANAGE_NO", how="left", validate="1:1", indicator=True)
log(f"  APT Detail 결합 매칭 {int((u._merge == 'both').sum()):,}/{len(u):,}"); u = u.drop(columns="_merge")
log(f"  접수종료일이 2026-12-14 이후인 일반 경쟁률 단지: {int(((u.RCEPT_ENDDE >= '2026-12-14') & u.has_일반).sum())} (접수 진행 중 단지 없음)")
# 202301 가점
u["_ym"] = u.공고월
t = u[u._ym.between("2022-11", "2023-03")].groupby("_ym").agg(단지=("HOUSE_MANAGE_NO", "size"), 일반=("has_일반", "sum"), 가점=("has_가점", "sum"), 특공=("has_특공", "sum"))
log("  [202301 확인] 공고월별 단지 수(2022-11~2023-03):\n" + t.to_string())

# 단지 일반공급 컬럼 결합
u = u.merge(d1, on="HOUSE_MANAGE_NO", how="left", validate="1:1")
log(f"  일반 집계 결합 후 행 {len(u):,}, 일반 컬럼 값 있는 단지 {int(u.rate1.notna().sum()):,}")

# ---------------------------------------------------------------- 가점 정제
log("\n=== A4. 가점 정제 (30,697행, 주택형x거주구분) ===")
for col in ["AVRG_SCORE", "LWET_SCORE", "TOP_SCORE"]:
    v = sc[col]
    log(f"  {col}: '-' {int((v == '-').sum()):,}, '0' {int((v == '0').sum()):,}, 빈칸 {int((v == '').sum())}")
    sc[col + "_v"] = pd.to_numeric(v.where(~v.isin(["-", "0", ""])), errors="coerce")
zero3 = (sc.AVRG_SCORE == "0") & (sc.LWET_SCORE == "0") & (sc.TOP_SCORE == "0")
log(f"  3열 동시 '0' {int(zero3.sum()):,}행(= '0' 행 전부), '-'는 3열 동시 {int(((sc.AVRG_SCORE == '-') & (sc.LWET_SCORE == '-') & (sc.TOP_SCORE == '-')).sum()):,}행. 0과 '-'를 모두 결측(NaN) 처리")
okv = sc.dropna(subset=["LWET_SCORE_v"])
log(f"  유효 점수 행 {len(okv):,}/{len(sc):,}({len(okv) / len(sc):.1%}), 최저 {okv.LWET_SCORE_v.min():.0f}~{okv.LWET_SCORE_v.max():.0f}, 순서 위반(최저>평균 또는 평균>최고) {int(((okv.LWET_SCORE_v > okv.AVRG_SCORE_v) | (okv.AVRG_SCORE_v > okv.TOP_SCORE_v)).sum())}, 84 초과 {int((okv.TOP_SCORE_v > 84).sum())}")
log("  거주구분별 유효 행:", okv.RESIDE_SECD.value_counts().to_dict(), "/ 전체 행:", sc.RESIDE_SECD.value_counts().to_dict())
chk = sc.merge(ms[["HOUSE_MANAGE_NO", "SIGUNGU_CITY", "SIDO"]], on="HOUSE_MANAGE_NO", how="left", validate="m:1")
log(f"  결합본의 분양_SIGUNGU_CITY vs 지역마스터 SIGUNGU_CITY 불일치 행: {int((chk.분양_SIGUNGU_CITY != chk.SIGUNGU_CITY).sum())} / {len(chk):,}")
sc["RESIDE_SECD"] = sc.RESIDE_SECD.astype(str)
sg = sc.dropna(subset=["LWET_SCORE_v"])
for res in ["01", "02"]:
    a = sg[sg.RESIDE_SECD == res].groupby("HOUSE_MANAGE_NO").agg(**{
        f"가점{res}_주택형수": ("LWET_SCORE_v", "size"), f"가점{res}_최저": ("LWET_SCORE_v", "min"), f"가점{res}_주택형최저중앙": ("LWET_SCORE_v", "median"),
        f"가점{res}_평균": ("AVRG_SCORE_v", "mean"), f"가점{res}_최고": ("TOP_SCORE_v", "max")}).reset_index()
    u = u.merge(a, on="HOUSE_MANAGE_NO", how="left", validate="1:1")
u["가점유효_01"] = u["가점01_최저"].notna()
log(f"  단지 가점 유효(해당지역 01 기준): {int(u.가점유효_01.sum()):,}/{int(u.has_가점.sum()):,} 가점 단지 ({u.가점유효_01.sum() / u.has_가점.sum():.1%}); 가점 유효 없음(전부 '-' 또는 0 = 추첨제 위주 등으로 보임, 확인 못 함) {int((u.has_가점 & ~u.가점유효_01).sum()):,}")
log("  단지 최저가점(01) 분포: " + str({k: round(v, 1) for k, v in qd(u.가점01_최저).items()}))
t2 = u[u._ym.between("2022-11", "2023-03")].groupby("_ym").agg(가점단지=("has_가점", "sum"), 가점유효01=("가점유효_01", "sum"))
log("  [202301] 가점 유효(01) 단지, 공고월별:\n" + t2.to_string())

# ---------------------------------------------------------------- 특별공급 정제
log("\n=== A5. 특별공급 신청현황 정제 (12,738행, 단지x주택형) ===")
TY = {"신혼부부": ("NWWDS_NMTW", "NWWDS_NMTW_HSHLDCO", True), "생애최초": ("LFE_FRST", "LFE_FRST_HSHLDCO", True), "청년": ("YGMN", "YGMN_HSHLDCO", True),
      "다자녀": ("MNYCH", "MNYCH_HSHLDCO", True), "노부모부양": ("OPS", "OLD_PARNTS_SUPORT_HSHLDCO", True), "신생아": ("NWBB_NWBBSHR", "NWBB_NWBBSHR_HSHLDCO", True)}
numc = [c_ for c_ in sp.columns if c_.endswith("_CNT") or c_.endswith("HSHLDCO")]
for c_ in numc:
    assert sp[c_].str.fullmatch(r"\d+").all(), c_
    sp[c_] = sp[c_].astype(int)
log(f"  숫자열 {len(numc)}개 전부 정수, 음수 {int((sp[numc] < 0).sum().sum())}, 키(단지,공고,주택형) 중복 {int(sp.duplicated(['HOUSE_MANAGE_NO', 'PBLANC_NO', 'HOUSE_TY']).sum())}")
sp["sup_types"] = sum(sp[v[1]] for v in TY.values()) + sp.INSTT_RECOMEND_HSHLDCO + sp.TRANSR_INSTT_ENFSN_HSHLDCO
log(f"  SPSPLY_HSHLDCO(총) vs 유형별 공급 합: 같음 {int((sp.sup_types == sp.SPSPLY_HSHLDCO).sum()):,}/{len(sp):,}행, 합이 총보다 큼 {int((sp.sup_types > sp.SPSPLY_HSHLDCO).sum()):,}, 작음 {int((sp.sup_types < sp.SPSPLY_HSHLDCO).sum()):,}")
sums = {}
for t_, (pre, supc, split) in TY.items():
    for ar, nm in [("CRSPAREA", "해당"), ("CTPRVN", "경기"), ("ETC_AREA", "기타")]:
        sp[f"{t_}_신청_{nm}"] = sp[f"{ar}_{pre}_CNT"]
    sp[f"{t_}_신청"] = sp[f"{t_}_신청_해당"] + sp[f"{t_}_신청_경기"] + sp[f"{t_}_신청_기타"]
    sp[f"{t_}_공급"] = sp[supc]
sp["기관추천_신청"] = sp.INSTT_RECOMEND_DCSN_CNT; sp["기관추천_공급"] = sp.INSTT_RECOMEND_HSHLDCO
sp["이전기관_신청"] = sp.TRANSR_INSTT_ENFSN_CNT; sp["이전기관_공급"] = sp.TRANSR_INSTT_ENFSN_HSHLDCO
TYPES = list(TY) + ["기관추천", "이전기관"]
for t_ in TYPES:
    s_, q_ = sp[f"{t_}_공급"].sum(), sp[f"{t_}_신청"].sum()
    log(f"  {t_}: 공급합 {s_:,}, 신청합 {q_:,}, 공급>0 주택형 {int((sp[f'{t_}_공급'] > 0).sum()):,}, 공급0인데 신청>0 주택형 {int(((sp[f'{t_}_공급'] == 0) & (sp[f'{t_}_신청'] > 0)).sum())}")
log(f"  기관추천 예비자 접수(PREPAR) 합 {int(sp.INSTT_RECOMEND_PREPAR_CNT.sum()):,} (경쟁률 분자에는 DCSN만 사용)")
sp["총_신청"] = sum(sp[f"{t_}_신청"] for t_ in TYPES)
sp["총_공급"] = sp.sup_types
agg_cols = {}
for t_ in TYPES:
    agg_cols[f"sp_{t_}_공급"] = (f"{t_}_공급", "sum"); agg_cols[f"sp_{t_}_신청"] = (f"{t_}_신청", "sum")
    if t_ in TY:
        for nm in ["해당", "경기", "기타"]:
            agg_cols[f"sp_{t_}_신청_{nm}"] = (f"{t_}_신청_{nm}", "sum")
agg_cols["sp_총_공급"] = ("총_공급", "sum"); agg_cols["sp_총_신청"] = ("총_신청", "sum"); agg_cols["sp_n_주택형"] = ("HOUSE_TY", "size")
d3 = sp.groupby("HOUSE_MANAGE_NO").agg(**agg_cols).reset_index()
for t_ in TYPES + ["총"]:
    d3[f"sp_{t_}_경쟁률"] = np.where(d3[f"sp_{t_}_공급"] > 0, d3[f"sp_{t_}_신청"] / d3[f"sp_{t_}_공급"].where(d3[f"sp_{t_}_공급"] > 0), np.nan)
d3["sp_총_미달"] = np.where(d3.sp_총_공급 > 0, d3.sp_총_신청 < d3.sp_총_공급, np.nan)
log(f"  행 {len(sp):,} -> 단지 {len(d3):,}. 총 공급 0 단지 {int((d3.sp_총_공급 == 0).sum())}")
u = u.merge(d3, on="HOUSE_MANAGE_NO", how="left", validate="1:1")

u = u.sort_values("HOUSE_MANAGE_NO").reset_index(drop=True)
KNOWN = u.지역시 != "지역 확인 안 됨"

# 전국 상위 10% 단지(접수 기준) 표식: 연도 내, 전기간
u["전국상위10_접수_연도내"] = False; u["전국상위10_접수_전기간"] = False
gi = u[u.has_일반]
idx = gi.index.values
k = max(1, math.ceil(.1 * len(gi))); u.loc[idx[np.argsort(-gi.req1.values, kind="stable")[:k]], "전국상위10_접수_전기간"] = True
for y, gg in gi.groupby("연도"):
    k = max(1, math.ceil(.1 * len(gg))); u.loc[gg.index.values[np.argsort(-gg.req1.values, kind="stable")[:k]], "전국상위10_접수_연도내"] = True

save(u, "data_2026-12-14_단지_종합사본.csv")
G = u[u.has_일반].copy()      # 일반 경쟁률 단지 universe
assert len(G) == len(ids_c) and G.rate1.notna().all()

# ---------------------------------------------------------------- B. 쏠림
log("\n=== B1. 쏠림 지수(핵심) = 상위 10% 단지의 접수 비중 ===")
log("  정의: 단지 수 n에서 상위 ceil(0.1n)개 단지가 가진 1순위 접수건수 / 전체 단지 1순위 접수건수합. 분모=해당 연도(또는 전기간) 일반 경쟁률 단지 전체. 센 기준=단지.")
log("  선택 기준 3종: 접수 기준(정의상 최대), 공급세대 기준(규모만큼 접수하면 '쏠림 없음' 기준선), 경쟁률 기준(1순위 접수/공급).")
rng = np.random.default_rng(RNG_SEED)
rowsB = []
groups = [("전기간", G)] + [(str(y), gg) for y, gg in G.groupby("연도")]
for nm, gg in groups:
    req = gg.req1.values.astype(float); sup = gg.sup.values.astype(float); rate = gg.rate1.values
    sa, sa_s, k = top_share(req, req, sup); sb, sb_s, _ = top_share(sup, req, sup); sc_, sc_s, _ = top_share(rate, req, sup)
    boots = []
    n = len(gg)
    for _ in range(NBOOT):
        b = rng.integers(0, n, n); boots.append(top_share(req[b], req[b], sup[b])[0])
    perms = []
    for _ in range(NPERM):
        rp = rng.permutation(rate); rq = rp * sup; perms.append(top_share(rq, rq, sup)[0])
    rowsB.append({"기간": nm, "단지수": n, "상위10%단지수": k, "접수합": int(req.sum()), "공급합": int(sup.sum()),
                  "쏠림지수_접수기준": sa, "쏠림지수_95%부트스트랩하한": np.percentile(boots, 2.5), "쏠림지수_95%부트스트랩상한": np.percentile(boots, 97.5),
                  "접수기준_상위의_공급비중": sa_s, "공급기준_접수비중": sb, "공급기준_공급비중": sb_s, "경쟁률기준_접수비중": sc_, "경쟁률기준_공급비중": sc_s,
                  "순열기준선_접수비중_중앙": np.median(perms), "순열기준선_2.5%": np.percentile(perms, 2.5), "순열기준선_97.5%": np.percentile(perms, 97.5),
                  "순열이_관측이상인_비율": float(np.mean(np.array(perms) >= sa)),
                  "접수지니": gini(req), "공급지니": gini(sup), "경쟁률_중앙": np.median(rate), "경쟁률_q25": np.quantile(rate, .25), "경쟁률_q75": np.quantile(rate, .75),
                  "가중경쟁률(접수합/공급합)": req.sum() / sup.sum()})
tb = pd.DataFrame(rowsB)
tb["표본"] = np.where(tb.단지수 < 100, "표본적음", "")
save(tb, "agg_연도_쏠림지수.csv")
log(tb[["기간", "단지수", "상위10%단지수", "쏠림지수_접수기준", "쏠림지수_95%부트스트랩하한", "쏠림지수_95%부트스트랩상한", "접수기준_상위의_공급비중", "공급기준_접수비중", "공급기준_공급비중", "경쟁률기준_접수비중", "경쟁률기준_공급비중",
        "순열기준선_접수비중_중앙", "순열기준선_2.5%", "순열기준선_97.5%", "접수지니", "공급지니", "경쟁률_중앙", "경쟁률_q25", "경쟁률_q75"]].round(3).to_string())
log("  (순열 기준선: 같은 연도 단지끼리 경쟁률 값을 섞어 공급은 고정, 접수=섞은 경쟁률x공급. '규모와 경쟁률이 무관'일 때의 상위 10% 접수 비중)")
# 접수에 2순위 포함 민감도
sens = []
for nm, gg in groups:
    ra = gg.reqall.values.astype(float); sp_ = gg.sup.values.astype(float)
    sens.append((nm, top_share(ra, ra, sp_)[0]))
log("  [민감도] 1+2순위 접수로 계산한 쏠림지수:", {a: round(b, 3) for a, b in sens})

# 지역(시) 접수/공급 점유비 + 순열
log("\n=== B2. 지역(시 단위) 접수 비중 / 공급 비중, 지역 라벨 순열(연도 내) 기준선 ===")
Gk = G.reset_index(drop=True)
reg_codes, reg_names = pd.factorize(Gk.지역시)
yr = Gk.연도.values
creq = Gk.req1.values.astype(float); csup = Gk.sup.values.astype(float)
rate_v = Gk.rate1.values; und_v = Gk.미달_최종.values.astype(float)
T_LIST = [10, 30]
yidx = {y: np.where(yr == y)[0] for y in np.unique(yr)}
yi_code = pd.factorize(yr)[0]; NY = yi_code.max() + 1


UNK = int(np.where(reg_names == '지역 확인 안 됨')[0][0])


def region_stats(codes):
    rq = np.bincount(codes, weights=creq, minlength=len(reg_names)); sp_ = np.bincount(codes, weights=csup, minlength=len(reg_names))
    cell = codes * NY + yi_code
    nc = np.bincount(cell, minlength=len(reg_names) * NY)
    out = {"ratio": (rq / rq.sum()) / np.where(sp_ > 0, sp_ / sp_.sum(), np.nan)}
    cells_valid = (nc >= 5) & ((np.arange(len(nc)) // NY) != UNK)  # '지역 확인 안 됨'은 지역이 아니므로 셀에서 제외
    out["ncell"] = int(cells_valid.sum())
    und = np.bincount(cell, weights=und_v, minlength=len(reg_names) * NY)
    for T in T_LIST:
        hi = np.bincount(cell, weights=(rate_v >= T).astype(float), minlength=len(reg_names) * NY)
        out[f"both{T}"] = int((cells_valid & (hi > 0) & (und > 0)).sum())
        out[f"hi{T}"] = int((cells_valid & (hi > 0)).sum())
    out["und"] = int((cells_valid & (und > 0)).sum())
    return out


obs = region_stats(reg_codes)
perm_ratio = np.zeros((NPERM, len(reg_names))); perm_both = {T: [] for T in T_LIST}
for i in range(NPERM):
    codes = reg_codes.copy()
    for y, ix in yidx.items():
        codes[ix] = reg_codes[ix][rng.permutation(len(ix))]
    s = region_stats(codes); perm_ratio[i] = s["ratio"]
    for T in T_LIST:
        perm_both[T].append(s[f"both{T}"])
cnt = pd.Series(reg_codes).value_counts()
reg_df = pd.DataFrame({"지역시": reg_names, "단지수": [int(cnt[i]) for i in range(len(reg_names))], "접수합": np.bincount(reg_codes, weights=creq).astype(int),
                       "공급합": np.bincount(reg_codes, weights=csup).astype(int)})
reg_df["접수비중"] = reg_df.접수합 / reg_df.접수합.sum(); reg_df["공급비중"] = reg_df.공급합 / reg_df.공급합.sum()
reg_df["접수/공급_비중비"] = obs["ratio"]
reg_df["순열_2.5%"] = np.nanpercentile(perm_ratio, 2.5, axis=0); reg_df["순열_중앙"] = np.nanpercentile(perm_ratio, 50, axis=0); reg_df["순열_97.5%"] = np.nanpercentile(perm_ratio, 97.5, axis=0)
reg_df["기준선대비"] = np.where(reg_df["접수/공급_비중비"] > reg_df["순열_97.5%"], "기준선 위", np.where(reg_df["접수/공급_비중비"] < reg_df["순열_2.5%"], "기준선 아래", "범위 안"))
reg_df["표본"] = flag_n(reg_df.단지수)
reg_df = reg_df.merge(Gk.drop_duplicates("지역시")[["지역시", "SIDO"]], on="지역시").sort_values("접수/공급_비중비", ascending=False)
save(reg_df, "agg_지역시_접수공급비중_순열기준선.csv")
rr = reg_df[(reg_df.표본 == "") & (reg_df.지역시 != "지역 확인 안 됨")]
log(f"  지역 {len(reg_df)}개 중 표본 단지 5 이상 {len(rr)}개. 기준선 위 {int((rr.기준선대비 == '기준선 위').sum())}, 아래 {int((rr.기준선대비 == '기준선 아래').sum())}, 범위 안 {int((rr.기준선대비 == '범위 안').sum())}")
log("  접수/공급 비중비 상위 8(표본 단지>=5):\n" + rr.head(8)[["지역시", "단지수", "접수비중", "공급비중", "접수/공급_비중비", "순열_2.5%", "순열_97.5%", "기준선대비"]].round(3).to_string())
log("  하위 8:\n" + rr.tail(8)[["지역시", "단지수", "접수비중", "공급비중", "접수/공급_비중비", "순열_2.5%", "순열_97.5%", "기준선대비"]].round(3).to_string())
log("  (비중비 1=접수가 공급 규모만큼. 순열 기준선=같은 연도 안에서 지역 라벨을 단지 사이로 섞은 값의 2.5~97.5%)")
# 지역 합산 집중
top5 = reg_df.sort_values("접수합", ascending=False).head(5)
log(f"  접수 상위 5개 지역의 접수 비중 합 {top5.접수비중.sum():.1%}, 같은 5곳 공급 비중 합 {top5.공급비중.sum():.1%}")

log("\n=== B3. 쏠림과 미달의 공존 (시 단위 지역 x 연도 셀, 셀 단지 수>=5) ===")
log(f"  셀 수(단지>=5) {obs['ncell']}, 미달 단지(최종) 있는 셀 {obs['und']}")
cobs = []
for T in T_LIST:
    pb = np.array(perm_both[T])
    log(f"  경쟁률(1순위)>={T}인 단지와 미달 단지가 한 셀에 모두 있는 셀: 관측 {obs[f'both{T}']} (경쟁률>={T} 단지 있는 셀 {obs[f'hi{T}']}), 순열 중앙 {np.median(pb):.0f} (2.5~97.5%: {np.percentile(pb, 2.5):.0f}~{np.percentile(pb, 97.5):.0f}), 순열이 관측 이상인 비율 {np.mean(pb >= obs[f'both{T}']):.3f}")
    cobs.append({"T": T, "셀수_단지5이상": obs["ncell"], "미달단지있는셀": obs["und"], "T이상단지있는셀": obs[f"hi{T}"], "공존셀_관측": obs[f"both{T}"],
                 "순열중앙": np.median(pb), "순열2.5%": np.percentile(pb, 2.5), "순열97.5%": np.percentile(pb, 97.5), "순열이_관측이상인_비율": float(np.mean(pb >= obs[f"both{T}"]))})
save(pd.DataFrame(cobs), "agg_쏠림미달_공존_기준선.csv")
log(f"  전국 단지 중 1순위 경쟁률>=10 비율 {np.mean(rate_v >= 10):.1%}, >=30 {np.mean(rate_v >= 30):.1%}, 미달(최종) {und_v.mean():.1%}")
# 연도별 공존 단지 수준
yy = []
for y, gg in G.groupby("연도"):
    yy.append({"연도": y, "단지수": len(gg), "경쟁률>=10 단지": int((gg.rate1 >= 10).sum()), "미달(최종) 단지": int(gg.미달_최종.sum()), "미달 단지 비율": gg.미달_최종.mean(),
               "미달 단지의 공급세대 비중": gg[gg.미달_최종].sup.sum() / gg.sup.sum(), "경쟁률>=10 단지의 접수 비중": gg[gg.rate1 >= 10].req1.sum() / gg.req1.sum(),
               "미달세대수합": int(gg.미달세대수.sum())})
yy = pd.DataFrame(yy); save(yy, "agg_연도_미달공존요약.csv"); log(yy.round(3).to_string())

# ---------------------------------------------------------------- 지역(시/시도) x 연도 표
def region_table(by, label):
    rows = []
    for key, gg in u.groupby(by, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        a = gg[gg.has_일반]; b = gg[gg.가점유효_01]; s_ = gg[gg.has_특공 & (gg.sp_총_공급 > 0)]
        r_ = dict(zip(by, key))
        r_.update({"단지수_일반": len(a), "공급세대합": int(a.sup.sum()) if len(a) else 0, "접수건수합_1순위": int(a.req1.sum()) if len(a) else 0})
        r_["가중경쟁률"] = a.req1.sum() / a.sup.sum() if len(a) and a.sup.sum() else np.nan
        r_.update({k_: v for k_, v in qd(a.rate1, "경쟁률_").items() if k_ != "경쟁률_n"})
        if len(a) >= 10:
            r_["상위10%_접수비중_지역내"] = top_share(a.req1.values.astype(float), a.req1.values.astype(float), a.sup.values.astype(float))[0]
        else:
            r_["상위10%_접수비중_지역내"] = np.nan
        r_["전국상위10%단지_비율"] = a.전국상위10_접수_연도내.mean() if (len(a) and "연도" in by) else (a.전국상위10_접수_전기간.mean() if len(a) else np.nan)
        r_["미달단지수"] = int(a.미달_최종.sum()); r_["미달단지비율"] = a.미달_최종.mean() if len(a) else np.nan
        r_["미달단지비율_1순위"] = a.미달_1순위.mean() if len(a) else np.nan
        r_["미달세대수합"] = int(a.미달세대수.sum()) if len(a) else 0
        r_["단지수_가점유효"] = len(b)
        r_.update({k_: v for k_, v in qd(b.가점01_최저, "최저가점_").items() if k_ != "최저가점_n"})
        r_["평균가점_중앙"] = b.가점01_평균.median() if len(b) else np.nan
        r_["단지수_특공"] = len(s_); r_["특공경쟁률_중앙"] = s_.sp_총_경쟁률.median() if len(s_) else np.nan
        r_["특공_미달단지비율"] = s_.sp_총_미달.mean() if len(s_) else np.nan
        rows.append(r_)
    t = pd.DataFrame(rows)
    t["표본적음_일반"] = flag_n(t.단지수_일반); t["표본적음_가점"] = flag_n(t.단지수_가점유효); t["표본적음_특공"] = flag_n(t.단지수_특공)
    t["상위10%_산출가능"] = t.단지수_일반 >= 10
    # 괴리: 경쟁률 중앙값 순위 백분위 - 최저가점 중앙값 순위 백분위 (일반>=3, 가점>=3인 지역만, 연도 내)
    ok_ = (t.단지수_일반 >= 3) & (t.단지수_가점유효 >= 3)
    if "지역시" in by and (t.지역시 == "지역 확인 안 됨").any():
        ok_ &= t.지역시 != "지역 확인 안 됨"
    t["괴리_산출가능"] = ok_
    t["경쟁률순위백분위"] = np.nan; t["점수순위백분위"] = np.nan
    grp_cols = [c_ for c_ in ("연도", "기간3") if c_ in by]
    for _, ix in (t[ok_].groupby(grp_cols[0] if len(grp_cols) == 1 else grp_cols).groups.items() if grp_cols else [(None, t[ok_].index)]):
        t.loc[ix, "경쟁률순위백분위"] = t.loc[ix, "경쟁률_중앙"].rank(pct=True)
        t.loc[ix, "점수순위백분위"] = t.loc[ix, "최저가점_중앙"].rank(pct=True)
    t["괴리"] = t.경쟁률순위백분위 - t.점수순위백분위
    t["괴리_해석"] = np.where(t.괴리.isna(), "", np.where(t.괴리 >= 0.25, "경쟁률 상대 높음·점수 상대 낮음", np.where(t.괴리 <= -0.25, "경쟁률 상대 낮음·점수 상대 높음", "비슷")))
    return t


log("\n=== 지역 x 연도 집계 ===")
if True:
    t_si_y = region_table(["지역시", "SIDO", "연도"], "시x연도"); save(t_si_y, "agg_지역시x연도_종합.csv")
    t_si_p = region_table(["지역시", "SIDO", "기간3"], "시x기간3"); save(t_si_p, "agg_지역시x기간3_종합.csv")
    t_si = region_table(["지역시", "SIDO"], "시"); save(t_si, "agg_지역시_전기간_종합.csv")
    t_do_y = region_table(["SIDO", "연도"], "시도x연도"); save(t_do_y, "agg_시도x연도_종합.csv")
    t_do = region_table(["SIDO"], "시도"); save(t_do, "agg_시도_전기간_종합.csv")
Kn = t_si[t_si.지역시 != "지역 확인 안 됨"]
log(f"  시 단위 전기간: 지역 {len(Kn)}개, 일반 단지수 중앙 {Kn.단지수_일반.median():.0f}(q25 {Kn.단지수_일반.quantile(.25):.0f}, q75 {Kn.단지수_일반.quantile(.75):.0f}). 표본적음(<=2) {int((Kn.표본적음_일반 == '표본적음').sum())}, 표본주의(3~4) {int((Kn.표본적음_일반 == '표본주의').sum())}, 5이상 {int((Kn.표본적음_일반 == '').sum())}")
ky = t_si_y[t_si_y.지역시 != "지역 확인 안 됨"]
log(f"  시x연도 셀 {len(ky)}개(일반 단지>0 {int((ky.단지수_일반 > 0).sum())}): 표본적음 {int((ky.표본적음_일반 == '표본적음').sum())}({(ky.표본적음_일반 == '표본적음').mean():.0%}), 5이상 {int((ky.단지수_일반 >= 5).sum())}")
kp = t_si_p[t_si_p.지역시 != "지역 확인 안 됨"]
log(f"  시x기간3(2020~21/2022~23/2024~26) 셀 {len(kp)}개(일반 단지>0 {int((kp.단지수_일반 > 0).sum())}): 표본적음 {int((kp.표본적음_일반 == '표본적음').sum())}, 표본주의 {int((kp.표본적음_일반 == '표본주의').sum())}, 5이상 {int((kp.단지수_일반 >= 5).sum())}")
log("  시 단위 전기간 경쟁률(1순위) 중앙 상위 10(일반 단지>=5):\n" + Kn[Kn.단지수_일반 >= 5].sort_values("경쟁률_중앙", ascending=False).head(10)[["지역시", "단지수_일반", "경쟁률_중앙", "경쟁률_q25", "경쟁률_q75", "미달단지비율", "최저가점_중앙", "단지수_가점유효"]].round(2).to_string())
log("  하위 10:\n" + Kn[Kn.단지수_일반 >= 5].sort_values("경쟁률_중앙").head(10)[["지역시", "단지수_일반", "경쟁률_중앙", "경쟁률_q25", "경쟁률_q75", "미달단지비율", "최저가점_중앙", "단지수_가점유효"]].round(2).to_string())
# 유형x지역x연도 분위수 (일반/특별 전체)
rows = []
for typ, sub, col in [("일반공급(1순위)", u[u.has_일반], "rate1"), ("특별공급(전체유형)", u[u.has_특공 & (u.sp_총_공급 > 0)], "sp_총_경쟁률")]:
    for by in (["지역시", "SIDO", "연도"], ["지역시", "SIDO"], ["SIDO", "연도"], ["SIDO"], ["연도"]):
        for key, gg in sub.groupby(by):
            key = key if isinstance(key, tuple) else (key,)
            r_ = {"유형": typ, "지역시": "", "SIDO": "", "연도": "전기간"}; r_.update(dict(zip(by, key)))
            r_["집계단위"] = "+".join(by); r_.update(qd(gg[col])); r_["미달비율"] = ((gg.미달_최종) if col == "rate1" else (gg.sp_총_미달 == 1)).mean()
            rows.append(r_)
ql = pd.DataFrame(rows); ql["표본"] = flag_n(ql.n)
save(ql, "agg_지역x유형x연도_경쟁률분위수.csv")
# 연도 전국 일반/특공
log("  전국 연도별 단지 경쟁률(1순위, 일반) 중앙·q25·q75 / 특별(전체유형) 중앙·q25·q75:")
for y in sorted(u.연도.unique()):
    a = u[(u.연도 == y) & u.has_일반].rate1; b = u[(u.연도 == y) & u.has_특공 & (u.sp_총_공급 > 0)].sp_총_경쟁률
    log(f"    {y}: 일반 n={len(a)} 중앙 {a.median():.2f} ({a.quantile(.25):.2f}~{a.quantile(.75):.2f}), 특별 n={len(b)} 중앙 {b.median():.2f} ({b.quantile(.25):.2f}~{b.quantile(.75):.2f})")


# ---------------------------------------------------------------- 추가 점검
log("\n=== 추가 점검: 확인 후보 / 민간사전청약 / 월별 단지 수 ===")
lg = np.log10(G.rate1 + 0.1); q1, q3 = lg.quantile(.25), lg.quantile(.75); lo_b, hi_b = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
hi_c = G[lg > hi_b]; lo_c = G[lg < lo_b]
log(f"  이상치 '확인 후보'(log10(경쟁률+0.1) IQR 1.5배, 센 기준=단지 {len(G):,}): 위쪽 {len(hi_c)}개(경쟁률>{10 ** hi_b - 0.1:.0f}), 아래쪽 {len(lo_c)}개. 접수 0건 단지 {int((G.req1 == 0).sum())}, 1+2순위 접수 0건 단지 {int((G.reqall == 0).sum())}")
log("  위쪽 상위 5(원자료 대조 필요):\n" + hi_c.sort_values("rate1", ascending=False).head(5)[["HOUSE_MANAGE_NO", "지역시", "공고월", "sup", "req1", "rate1"]].round(1).to_string())
log(f"  위쪽 후보 {len(hi_c)}개가 전체 접수에서 차지하는 비중 {hi_c.req1.sum() / G.req1.sum():.1%}; 후보 제외 시 전기간 쏠림지수 {top_share(G.drop(hi_c.index).req1.values.astype(float), G.drop(hi_c.index).req1.values.astype(float), G.drop(hi_c.index).sup.values.astype(float))[0]:.3f}")
pv = u[u.가점유효_01]
log(f"  민간사전청약 단지: 가점 유효 {int((pv.HOUSE_SECD_NM == '민간사전청약').sum())}/{len(pv)}. 이를 뺀 최저가점 중앙 {pv[pv.HOUSE_SECD_NM != '민간사전청약'].가점01_최저.median():.1f} (포함 {pv.가점01_최저.median():.1f}). 일반 경쟁률 단지에는 0개")
mc = u.groupby("공고월").size()
log(f"  공고월 단지 수(합집합 {len(u):,}) {len(mc)}개월: 중앙 {mc.median():.0f}, 최소 {mc.min()}({mc.idxmin()}), 10 미만 월 {mc[mc < 10].to_dict()}")

# ---------------------------------------------------------------- C. 점수
log("\n=== C. 어디에 몇 점이면 붙는가 (가점제 기준, 해당지역(01) 거주 기준; 추첨제 물량은 점수와 무관) ===")
V = u[u.가점유효_01 & KNOWN]
log(f"  가점 유효 단지 {int(u.가점유효_01.sum()):,}, 이 중 지역 확인 안 됨 {int((u.가점유효_01 & ~KNOWN).sum())}, 시 단위 지역 {V.지역시.nunique()}개")
log("  전국 단지 최저가점 분포(01): " + str({k_: round(v, 1) for k_, v in qd(u.가점01_최저).items()}))
sh = t_si[(t_si.지역시 != '지역 확인 안 됨') & (t_si.단지수_가점유효 >= 5)].sort_values("최저가점_중앙", ascending=False)
log(f"  시 단위 지역 중 가점 유효 단지>=5: {len(sh)}개. 최저가점 중앙 상위 8:\n" + sh.head(8)[["지역시", "단지수_가점유효", "최저가점_중앙", "최저가점_q25", "최저가점_q75", "최저가점_min", "최저가점_max"]].round(1).to_string())
log("  하위 8:\n" + sh.tail(8)[["지역시", "단지수_가점유효", "최저가점_중앙", "최저가점_q25", "최저가점_q75", "최저가점_min", "최저가점_max"]].round(1).to_string())
log(f"  지역 중앙값들의 분포(표본>=5 지역 {len(sh)}개): 중앙 {sh.최저가점_중앙.median():.1f}, q25 {sh.최저가점_중앙.quantile(.25):.1f}, q75 {sh.최저가점_중앙.quantile(.75):.1f}, 범위 {sh.최저가점_중앙.min():.1f}~{sh.최저가점_중앙.max():.1f}")
yrs = u[u.가점유효_01].groupby("연도").가점01_최저.agg(["size", "median", lambda s: s.quantile(.25), lambda s: s.quantile(.75)])
yrs.columns = ["n단지", "중앙", "q25", "q75"]; log("  연도별 단지 최저가점(01):\n" + yrs.round(1).to_string())
# 202301 처리
n2301 = u[(u.공고월 == "2023-01")]
log(f"  202301 처리: 단지 단위 API는 월 열이 없고 단지 키라 월 누락이 직접 영향 없음. 2023-01 공고 단지 {len(n2301)}개 중 가점 있음 {int(n2301.has_가점.sum())}, 유효 {int(n2301.가점유효_01.sum())}. 지역 월 API(1차)의 202301 누락과는 별개이며 시계열 월 단위 비교는 쓰지 않음(연도 단위로만 집계)")
# 점수 필터
hv = sg[(sg.RESIDE_SECD == "01")].merge(u[["HOUSE_MANAGE_NO", "지역시", "SIDO", "연도"]], on="HOUSE_MANAGE_NO", how="left", validate="m:1")
log(f"  주택형 단위 유효 행(01) {len(hv):,} (단지 {hv.HOUSE_MANAGE_NO.nunique():,})")
SC = np.arange(10, 85)
rows = []
for per, mask_u, mask_h in [("전기간(2020~2026)", u.연도 >= 0, hv.연도 >= 0), ("최근(2024~2026)", u.연도 >= 2024, hv.연도 >= 2024)]:
    uu = u[u.가점유효_01 & mask_u]; hh = hv[mask_h]
    for reg in ["전국"] + sorted(uu[uu.지역시 != "지역 확인 안 됨"].지역시.unique()):
        ua = uu if reg == "전국" else uu[uu.지역시 == reg]; ha = hh if reg == "전국" else hh[hh.지역시 == reg]
        lw_u = np.sort(ua.가점01_최저.values); lw_h = np.sort(ha.LWET_SCORE_v.values)
        sido = "" if reg == "전국" else ua.SIDO.iloc[0]
        for s in SC:
            ku = int(np.searchsorted(lw_u, s, side="right")); kh = int(np.searchsorted(lw_h, s, side="right"))
            rows.append((reg, sido, per, int(s), len(lw_u), ku, ku / len(lw_u) if len(lw_u) else np.nan, len(lw_h), kh, kh / len(lw_h) if len(lw_h) else np.nan))
flt = pd.DataFrame(rows, columns=["지역시", "SIDO", "기간", "내점수", "가점유효_과거단지수", "최저당첨가점이_내점수이하인_단지수", "과거단지중_최저당첨가점이_내점수이하인_비율", "가점유효_과거주택형수", "최저당첨가점이_내점수이하인_주택형수", "과거주택형중_최저당첨가점이_내점수이하인_비율"])
flt["표본"] = flag_n(flt.가점유효_과거단지수)
save(flt, "agg_점수필터_지역x점수.csv")
log("  점수필터 정의: 비율 = (그 지역·기간의 가점 유효 단지 중 '단지 최저 당첨가점(해당지역, 주택형 중 최저) <= 내 점수'인 단지 수) / 유효 단지 수. 당첨 확률 아님.")
# 점수 구간별 과거 단지 비율 구간 지역(확률 아님)
bands = [(10, 29), (30, 39), (40, 49), (50, 59), (60, 69), (70, 84)]
rows = []
fa = flt[(flt.기간 == "전기간(2020~2026)") & (flt.지역시 != "전국")]
for lo, hi in bands:
    a = fa[fa.내점수 == lo].set_index("지역시"); b = fa[fa.내점수 == hi].set_index("지역시")
    for reg in a.index:
        n = int(a.loc[reg, "가점유효_과거단지수"])
        lo_r, hi_r = a.loc[reg, "과거단지중_최저당첨가점이_내점수이하인_비율"], b.loc[reg, "과거단지중_최저당첨가점이_내점수이하인_비율"]
        lab = "해당 없음(표본 적음)" if n <= 2 else ("하한점수에서_절반이상" if lo_r >= .5 else ("상한점수에서_절반이상" if hi_r >= .5 else "상한점수에서도_절반미만"))
        rows.append({"점수구간": f"{lo}~{hi}", "지역시": reg, "SIDO": a.loc[reg, "SIDO"], "가점유효_과거단지수": n, "하한점수에서_과거단지_비율": lo_r, "상한점수에서_과거단지_비율": hi_r, "비율구간": lab, "표본": a.loc[reg, "표본"]})
bd = pd.DataFrame(rows); save(bd, "agg_점수구간별_비율구간지역.csv")
log("  점수 구간별 지역 수(전기간, 표본 단지>=5 지역만 집계; 하한점수에서_절반이상=구간 하한 점수로도 과거 단지 절반 이상 / 상한점수에서_절반이상=구간 상한에서 절반 이상 / 상한점수에서도_절반미만; 0.5 기준은 임의):")
bt = bd[bd.가점유효_과거단지수 >= 5].groupby(["점수구간", "비율구간"]).size().unstack(fill_value=0)
log(bt.to_string())
log("  구간별 비율은 해당 지역 최저가점 분포이므로 '최저 당첨가점이 내 점수 이하인 과거 단지의 비율'이지 당첨 가능성이 아님")
# 가점구간 x 경쟁률
cmn = u[u.has_일반 & u.가점유효_01].copy()
cmn["최저가점구간"] = pd.cut(cmn.가점01_최저, [0, 29.99, 44.99, 59.99, 100], labels=["<30", "30~44", "45~59", "60+"])
rows = []
for b_, gg in cmn.groupby("최저가점구간", observed=True):
    r_ = {"단지최저가점구간": b_}; r_.update(qd(gg.rate1)); r_["미달단지비율"] = gg.미달_최종.mean(); rows.append(r_)
ck = pd.DataFrame(rows); save(ck, "agg_가점구간x경쟁률.csv")
log(f"  경쟁률 단지 중 가점 유효 단지 {len(cmn):,}/{len(G):,}. 최저가점 구간별 경쟁률(1순위):\n" + ck.round(2).to_string())

# ---------------------------------------------------------------- D. 특별공급
log("\n=== D. 특별공급 유형별 경쟁 (신청건수 / 공급세대, 단지 단위 합계비) ===")
SP = u[u.has_특공].copy()
log(f"  특공 단지 {len(SP):,}(총 공급>0 {int((SP.sp_총_공급 > 0).sum()):,})")
rows = []
for t_ in TYPES + ["총"]:
    sub = SP[SP[f"sp_{t_}_공급"] > 0]
    for by in (["연도"], ["SIDO"], ["지역시", "SIDO"], ["지역시", "SIDO", "연도"], ["SIDO", "연도"]):
        for key, gg in sub.groupby(by):
            key = key if isinstance(key, tuple) else (key,)
            r_ = {"유형": t_ if t_ != "총" else "전체(합)", "지역시": "", "SIDO": "", "연도": "전기간"}; r_.update(dict(zip(by, key)))
            r_["집계단위"] = "+".join(by)
            r_.update(qd(gg[f"sp_{t_}_경쟁률"]))
            r_["미달단지비율"] = (gg[f"sp_{t_}_신청"] < gg[f"sp_{t_}_공급"]).mean()
            r_["공급세대합"] = int(gg[f"sp_{t_}_공급"].sum()); r_["신청건수합"] = int(gg[f"sp_{t_}_신청"].sum())
            r_["가중경쟁률(신청합/공급합)"] = r_["신청건수합"] / r_["공급세대합"]
            if t_ in TY:
                tot = gg[f"sp_{t_}_신청"].sum()
                r_["해당지역신청비중"] = gg[f"sp_{t_}_신청_해당"].sum() / tot if tot else np.nan
                r_["기타경기신청비중"] = gg[f"sp_{t_}_신청_경기"].sum() / tot if tot else np.nan
                r_["기타지역신청비중"] = gg[f"sp_{t_}_신청_기타"].sum() / tot if tot else np.nan
            rows.append(r_)
dsp = pd.DataFrame(rows); dsp["표본"] = flag_n(dsp.n)
save(dsp, "agg_특별공급_유형x지역x연도_경쟁률.csv")
nat = dsp[(dsp.집계단위 == "연도")]
log("  전국 유형x연도 특공 경쟁률(단지 단위, 중앙 [q25~q75], n단지, 미달 단지 비율):")
for t_ in ["전체(합)"] + TYPES:
    s = nat[nat.유형 == t_].sort_values("연도")
    log(f"    {t_}: " + "; ".join(f"{r.연도} {r.중앙:.2f} [{r.q25:.2f}~{r.q75:.2f}] n={int(r.n)} 미달{r.미달단지비율:.0%}" for r in s.itertuples()))
alltime = dsp[(dsp.집계단위 == "연도")]
tot_t = []
for t_ in TYPES:
    sub = SP[SP[f"sp_{t_}_공급"] > 0]
    r_ = {"유형": t_}; r_.update(qd(sub[f"sp_{t_}_경쟁률"])); r_["미달단지비율"] = (sub[f"sp_{t_}_신청"] < sub[f"sp_{t_}_공급"]).mean()
    r_["공급세대합"] = int(sub[f"sp_{t_}_공급"].sum()); r_["신청건수합"] = int(sub[f"sp_{t_}_신청"].sum())
    if t_ in TY:
        tt = sub[f"sp_{t_}_신청"].sum()
        r_["해당지역신청비중"] = sub[f"sp_{t_}_신청_해당"].sum() / tt; r_["기타경기신청비중"] = sub[f"sp_{t_}_신청_경기"].sum() / tt; r_["기타지역신청비중"] = sub[f"sp_{t_}_신청_기타"].sum() / tt
    tot_t.append(r_)
tot_t = pd.DataFrame(tot_t); save(tot_t, "agg_특별공급_유형별_전기간.csv"); log(tot_t.round(3).to_string())
# 내 유형별 예상 경쟁률 표 (지역x유형, 전기간 + 최근)
rows = []
for t_ in TYPES:
    for per, mk in [("전기간", SP.연도 >= 0), ("최근(2024~2026)", SP.연도 >= 2024)]:
        sub = SP[mk & (SP[f"sp_{t_}_공급"] > 0)]
        for scope, by in [("시", ["지역시", "SIDO"]), ("시도", ["SIDO"]), ("전국", None)]:
            it = sub.groupby(by) if by else [((), sub)]
            for key, gg in it:
                key = key if isinstance(key, tuple) else (key,)
                r_ = {"유형": t_, "기간": per, "단위": scope, "지역시": "", "SIDO": ""}
                if by: r_.update(dict(zip(by, key)))
                r_.update(qd(gg[f"sp_{t_}_경쟁률"])); r_["미달단지비율"] = (gg[f"sp_{t_}_신청"] < gg[f"sp_{t_}_공급"]).mean(); rows.append(r_)
my = pd.DataFrame(rows); my["표본"] = flag_n(my.n)
save(my, "agg_내유형별_과거경쟁률범위.csv")
log("  (내 유형별 예상 경쟁률 표 = 과거 단지 경쟁률의 중앙값·사분위·범위. 개인 예측·당첨 확률 아님. 신청 건수는 사람 수가 아닐 수 있음)")
# 해당/기타 구성 시도별 (신혼부부 예)
log("  유형별 해당지역/기타경기/기타지역 신청 비중(전기간 합산, 신청합 분모):")
for r in tot_t.itertuples():
    if hasattr(r, "해당지역신청비중") and not pd.isna(getattr(r, "해당지역신청비중", np.nan)):
        log(f"    {r.유형}: 해당 {r.해당지역신청비중:.1%}, 기타경기 {r.기타경기신청비중:.1%}, 기타지역 {r.기타지역신청비중:.1%} (신청합 {r.신청건수합:,})")
# 일반 vs 특공 지역 상관
both = t_si[(t_si.단지수_일반 >= 5) & (t_si.단지수_특공 >= 5) & (t_si.지역시 != "지역 확인 안 됨")]
log(f"  시 단위(일반>=5, 특공>=5 단지 지역 {len(both)}개) 일반 경쟁률 중앙과 특공 경쟁률 중앙의 Spearman rho {both.경쟁률_중앙.corr(both.특공경쟁률_중앙, method='spearman'):.2f}")

# ---------------------------------------------------------------- E. 괴리
log("\n=== E. 괴리 지표 (경쟁률 순위 백분위 - 최저가점 순위 백분위) ===")
ge = t_si[t_si.괴리_산출가능]
log(f"  시 단위 전기간 산출 가능 지역(일반>=3, 가점유효>=3) {len(ge)}개. Spearman(경쟁률 중앙, 최저가점 중앙) = {ge.경쟁률_중앙.corr(ge.최저가점_중앙, method='spearman'):.2f}")
log("  괴리 상위(경쟁률 상대 높음·점수 상대 낮음) 8:\n" + ge.sort_values("괴리", ascending=False).head(8)[["지역시", "단지수_일반", "단지수_가점유효", "경쟁률_중앙", "최저가점_중앙", "경쟁률순위백분위", "점수순위백분위", "괴리"]].round(2).to_string())
log("  괴리 하위(경쟁률 상대 낮음·점수 상대 높음) 8:\n" + ge.sort_values("괴리").head(8)[["지역시", "단지수_일반", "단지수_가점유효", "경쟁률_중앙", "최저가점_중앙", "경쟁률순위백분위", "점수순위백분위", "괴리"]].round(2).to_string())
log("  구분 수:", ge.괴리_해석.value_counts().to_dict())
ey = t_si_y[t_si_y.괴리_산출가능]
log(f"  시x연도 산출 가능 셀 {len(ey)}개 (연도별 {ey.groupby('연도').size().to_dict()})")
gdo = t_do[t_do.괴리_산출가능]
log(f"  시도 단위 전기간 산출 가능 {len(gdo)}개, Spearman {gdo.경쟁률_중앙.corr(gdo.최저가점_중앙, method='spearman'):.2f}")

# ---------------------------------------------------------------- F. 원인 탐색 (RF)
log("\n=== F. 원인 탐색: 랜덤포레스트 중요도 (인과 아님) ===")
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.inspection import permutation_importance
ho = h.merge(u[["HOUSE_MANAGE_NO", "SIDO", "공고일", "HOUSE_SECD_NM", "HOUSE_DTL_SECD_NM", "SPECLT_RDN_EARTH_AT", "MDAT_TRGET_AREA_SECD", "PARCPRC_ULS_AT"]], on="HOUSE_MANAGE_NO", how="left", validate="m:1")
hm = mdl[["HOUSE_MANAGE_NO", "MODEL_NO", "LTTOT_TOP_AMOUNT"]]
n0 = len(ho)
ho = ho.merge(hm, on=["HOUSE_MANAGE_NO", "MODEL_NO"], how="left", validate="m:1", indicator=True)
log(f"  주택형 {n0:,} x Mdl(분양가 LTTOT_TOP_AMOUNT) 결합: 매칭 {int((ho._merge == 'both').sum()):,}, 미매칭 {int((ho._merge == 'left_only').sum()):,}, 행 {n0:,} -> {len(ho):,}")
ho["분양가"] = pd.to_numeric(ho.LTTOT_TOP_AMOUNT, errors="coerce")
log(f"  분양가(만원 추정, 최고금액) 결측 {int(ho.분양가.isna().sum())}, 중앙 {ho.분양가.median():,.0f}, 범위 {ho.분양가.min():,.0f}~{ho.분양가.max():,.0f}")
ho["수도권"] = ho.SIDO.isin(["서울", "경기", "인천"]).astype(int)
ho["전용면적"] = ho.HOUSE_TY.str.extract(r"^(\d+\.?\d*)")[0].astype(float)
ho["분양시기"] = ho.공고일.dt.year + (ho.공고일.dt.month - 1) / 12
ho["단지공급합"] = ho.groupby("HOUSE_MANAGE_NO").sup.transform("sum")
ho["투기과열"] = (ho.SPECLT_RDN_EARTH_AT == "Y").astype(int); ho["조정대상"] = (ho.MDAT_TRGET_AREA_SECD == "Y").astype(int); ho["상한제"] = (ho.PARCPRC_ULS_AT == "Y").astype(int)
ho["민영"] = (ho.HOUSE_DTL_SECD_NM == "민영").astype(int)
ho["y"] = np.log10(ho.rate1 + 0.1)
FA = ["수도권", "전용면적", "sup", "분양시기"]
FB = FA + ["분양가", "단지공급합", "투기과열", "조정대상", "상한제", "민영"]
gkf = GroupKFold(n_splits=5)
grp = ho.HOUSE_MANAGE_NO.values
res = []
for mname, feats in [("모델A(수도권·면적·공급세대·분양시기)", FA), ("모델B(A+분양가·단지공급합·규제지역·민영)", FB)]:
    X = ho[feats].values; y = ho.y.values; r2s = []; imps = []
    for tr, te in gkf.split(X, y, grp):
        rf = RandomForestRegressor(n_estimators=150, min_samples_leaf=5, n_jobs=-1, random_state=RNG_SEED).fit(X[tr], y[tr])
        r2s.append(rf.score(X[te], y[te]))
        pi = permutation_importance(rf, X[te], y[te], n_repeats=5, random_state=RNG_SEED, n_jobs=-1)
        imps.append(pi.importances_mean)
    imps = np.array(imps)
    log(f"  {mname}: 5겹(단지 단위 분할) 검증 R2 평균 {np.mean(r2s):.3f}, 겹별 {np.round(r2s, 3).tolist()}")
    for i, f in enumerate(feats):
        res.append({"모델": mname, "설명변수": f, "순열중요도_평균(R2감소)": imps[:, i].mean(), "겹간_표준편차": imps[:, i].std(), "검증R2_평균": np.mean(r2s), "표본_주택형": len(ho), "표본_단지": ho.HOUSE_MANAGE_NO.nunique()})
rf_df = pd.DataFrame(res); save(rf_df, "agg_원인탐색_RF중요도.csv")
log(rf_df.round(4).to_string())
log("  y = log10(주택형 1순위 경쟁률+0.1). 공급세대는 경쟁률의 분모이므로 기계적 관계 포함. 분양가는 주택형 최고 분양금액(공급 시점 단위 확인 못 함). 인과 아님.")
# 단순 비교: 수도권 vs 비수도권
for v_, gg in ho.groupby("수도권"):
    log(f"  수도권={v_}: 주택형 n={len(gg):,} 1순위 경쟁률 중앙 {gg.rate1.median():.2f} (q25 {gg.rate1.quantile(.25):.2f}, q75 {gg.rate1.quantile(.75):.2f}), 미달(최종) {gg.미달_최종.mean():.1%}")
for v_, gg in G.assign(수도권=G.SIDO.isin(["서울", "경기", "인천"]).astype(int)).groupby("수도권"):
    log(f"  단지 단위 수도권={v_}: n={len(gg):,} 경쟁률 중앙 {gg.rate1.median():.2f} (q25 {gg.rate1.quantile(.25):.2f}, q75 {gg.rate1.quantile(.75):.2f}), 미달 단지 {gg.미달_최종.mean():.1%}")

# ---------------------------------------------------------------- G. LH
log("\n=== G. LH 공공분양 당첨자 구성 (공공분양·신혼희망타운 한정, 5번 참고 상자) ===")
lh = pd.read_csv(ADD / "data_2026-12-14_LH공공분양_당첨자통계.csv", encoding="cp949")
log(f"  86행 기대, 실제 {lh.shape[0]}행 x {lh.shape[1]}열")
AGE = ["30 미만", "30대", "40대", "50대", "60대 이상"]; SEX = ["남성", "여성"]
INC = ["200만원 이하", "200만원 초과 400만원 이하", "400만원 초과 600만원 이하", "600만원 초과 800만원 이하", "800만원 초과"]
lh["소득합"] = lh[INC].sum(axis=1)
assert (lh[AGE].sum(axis=1) == lh.당첨자수).all() and (lh[SEX].sum(axis=1) == lh.당첨자수).all()
z11 = lh.소득합 == 0
log(f"  연령합=성별합=당첨자수 전 행 일치(assert). 소득합 0인 행 {int(z11.sum())}(당첨자 {int(lh[z11].당첨자수.sum()):,}명) 소득 구성에서 제외. 소득 분석 행 {int((~z11).sum())}")
SIDOMAP = {"경기도": "경기", "인천광역시": "인천", "서울특별시": "서울", "울산광역시": "울산", "세종특별자치시": "세종", "광주광역시": "광주", "경상남도": "경남",
           "전북특별자치도": "전북", "강원특별자치도": "강원", "대전광역시": "대전", "충청북도": "충북"}
fw = lh.지역.str.split().str[0]
lh["시도"] = fw.map(SIDOMAP)
log(f"  시도 추출 실패 {int(lh.시도.isna().sum())}행, 시도 분포 {lh.시도.value_counts().to_dict()}")
rows = []
def comp(gg, grp_label, grp_val):
    for kind, cols, den_name in [("연령", AGE, "당첨자수"), ("성별", SEX, "당첨자수")]:
        den = gg[den_name].sum()
        for c_ in cols:
            rows.append({"구분": kind, "그룹기준": grp_label, "그룹": grp_val, "항목": c_, "인원": int(gg[c_].sum()), "분모": int(den), "비율": gg[c_].sum() / den if den else np.nan, "단지행수": len(gg), "표본": "표본적음" if len(gg) <= 2 else ""})
    ig = gg[gg.소득합 > 0]; den = ig.소득합.sum()
    for c_ in INC:
        rows.append({"구분": "소득(소득합>0 행만)", "그룹기준": grp_label, "그룹": grp_val, "항목": c_, "인원": int(ig[c_].sum()), "분모": int(den), "비율": ig[c_].sum() / den if den else np.nan, "단지행수": len(ig), "표본": "표본적음" if len(ig) <= 2 else ""})
comp(lh, "전체", "전체")
for v_, gg in lh.groupby("유형"): comp(gg, "유형", v_)
for v_, gg in lh.groupby("공급년도"): comp(gg, "공급년도", str(v_))
for (a_, b_), gg in lh.groupby(["유형", "공급년도"]): comp(gg, "유형x공급년도", f"{a_} {b_}")
for v_, gg in lh.groupby("시도"): comp(gg, "시도", v_)
lc = pd.DataFrame(rows); save(lc, "agg_LH_당첨자_구성.csv")
a0 = lc[(lc.그룹기준 == "전체")]
log("  전체 구성(인원, 분모, 비율):\n" + a0[["구분", "항목", "인원", "분모", "비율", "단지행수"]].round(3).to_string())
r30 = ((lh["30 미만"] + lh["30대"]) / lh.당첨자수)
log(f"  단지행(86) 30대 이하 비율 중앙 {r30.median():.3f}, q25 {r30.quantile(.25):.3f}, q75 {r30.quantile(.75):.3f}, 범위 {r30.min():.3f}~{r30.max():.3f}")
for v_, gg in lh.groupby("유형"):
    log(f"  {v_}: 행 {len(gg)}, 당첨자 {int(gg.당첨자수.sum()):,}, 30대 이하 {(gg['30 미만'].sum() + gg['30대'].sum()) / gg.당첨자수.sum():.1%}, 남성 {gg.남성.sum() / gg.당첨자수.sum():.1%}, 사전청약당첨자 {int(gg.사전청약당첨자.sum()):,}")
byy = lc[(lc.그룹기준 == "공급년도") & (lc.구분 == "연령") & (lc.항목.isin(["30 미만", "30대"]))].groupby("그룹").agg(인원=("인원", "sum"), 분모=("분모", "first"), 행=("단지행수", "first"))
byy["30대이하비율"] = byy.인원 / byy.분모; log("  공급년도별 30대 이하 비율:\n" + byy.round(3).to_string())


# ---------------------------------------------------------------- 핵심 수치 표 (정책 제안서용)
kv = []
def kadd(지표, 값, 분모, 산포, 기간, 센기준, 파일):
    kv.append({"지표": 지표, "값": 값, "분모/표본": 분모, "산포(중앙·사분위·범위)": 산포, "기간": 기간, "센 기준": 센기준, "출처 파일": 파일})
t0 = tb.iloc[0]; t20 = tb[tb.기간 == "2020"].iloc[0]; t25 = tb[tb.기간 == "2025"].iloc[0]
kadd("쏠림 지수(상위10% 단지의 접수 비중, 접수 기준)", f"{t0.쏠림지수_접수기준:.1%}", f"{int(t0.단지수)}단지, 상위 {int(t0['상위10%단지수'])}단지", f"95% 부트스트랩 {t0['쏠림지수_95%부트스트랩하한']:.1%}~{t0['쏠림지수_95%부트스트랩상한']:.1%}", "공고 2020-02~2026-11", "단지(1순위 접수합)", "agg_연도_쏠림지수.csv")
kadd("같은 상위 10% 단지의 공급세대 비중", f"{t0.접수기준_상위의_공급비중:.1%}", f"공급 {int(t0.공급합):,}세대", "", "전기간", "단지", "agg_연도_쏠림지수.csv")
kadd("공급 기준 상위10% 단지의 접수 비중 / 공급 비중", f"{t0.공급기준_접수비중:.1%} / {t0.공급기준_공급비중:.1%}", f"{int(t0.단지수)}단지", "", "전기간", "단지", "agg_연도_쏠림지수.csv")
kadd("경쟁률 기준 상위10% 단지의 접수 비중 / 공급 비중", f"{t0.경쟁률기준_접수비중:.1%} / {t0.경쟁률기준_공급비중:.1%}", f"{int(t0.단지수)}단지", "", "전기간", "단지", "agg_연도_쏠림지수.csv")
kadd("쏠림 지수 2020 -> 2025", f"{t20.쏠림지수_접수기준:.1%} -> {t25.쏠림지수_접수기준:.1%}", f"{int(t20.단지수)} / {int(t25.단지수)}단지", f"부트스트랩 {t20['쏠림지수_95%부트스트랩하한']:.1%}~{t20['쏠림지수_95%부트스트랩상한']:.1%} / {t25['쏠림지수_95%부트스트랩하한']:.1%}~{t25['쏠림지수_95%부트스트랩상한']:.1%}", "연도(공고일)", "단지", "agg_연도_쏠림지수.csv")
kadd("일반공급 1순위 경쟁률 단지 중앙값", f"{t0.경쟁률_중앙:.2f}", f"{int(t0.단지수)}단지", f"q25 {t0.경쟁률_q25:.2f}, q75 {t0.경쟁률_q75:.2f}", "전기간", "단지(가중=접수합/공급합)", "agg_연도_쏠림지수.csv")
kadd("미달 단지 비율(1+2순위 접수<공급) 2020 -> 2026", f"{yy.iloc[0]['미달 단지 비율']:.1%} -> {yy.iloc[-1]['미달 단지 비율']:.1%}", f"{int(yy.iloc[0].단지수)} / {int(yy.iloc[-1].단지수)}단지", "", "연도", "단지", "agg_연도_미달공존요약.csv")
kadd("미달 단지 비율(전기간)", f"{G.미달_최종.mean():.1%}", f"{int(G.미달_최종.sum())}/{len(G)}단지", "", "전기간", "단지", "data_2026-12-14_단지_종합사본.csv")
ndo = G.assign(수도권=G.SIDO.isin(["서울", "경기", "인천"]))
for v_, gg in ndo.groupby("수도권"):
    kadd(f"{'수도권' if v_ else '비수도권'} 단지 경쟁률 중앙 / 미달 단지 비율", f"{gg.rate1.median():.2f} / {gg.미달_최종.mean():.1%}", f"{len(gg)}단지", f"q25 {gg.rate1.quantile(.25):.2f}, q75 {gg.rate1.quantile(.75):.2f}", "전기간", "단지", "data_2026-12-14_단지_종합사본.csv")
for nm_ in ["서울 강남구", "서울 서초구", "경기 과천시", "제주 제주시"]:
    r_ = t_si[t_si.지역시 == nm_].iloc[0]
    rate_txt = f"{r_.경쟁률_중앙:.1f}" if r_.경쟁률_중앙 >= 10 else f"{r_.경쟁률_중앙:.2f}"  # 10 미만은 소수 둘째 자리(본문과 맞춤)
    kadd(f"{nm_} 경쟁률 중앙 / 최저가점 중앙", f"{rate_txt} / {r_.최저가점_중앙:.1f}", f"일반 {int(r_.단지수_일반)}단지 / 가점 {int(r_.단지수_가점유효)}단지", f"경쟁률 q25 {r_.경쟁률_q25:.1f}~q75 {r_.경쟁률_q75:.1f}; 최저가점 q25 {r_.최저가점_q25:.1f}~q75 {r_.최저가점_q75:.1f}", "전기간", "단지(가점제, 해당지역)", "agg_지역시_전기간_종합.csv")
kadd("전국 단지 최저 당첨가점(해당지역, 가점제) 중앙", f"{u.가점01_최저.median():.1f}", f"{int(u.가점유효_01.sum())}단지", f"q25 {u.가점01_최저.quantile(.25):.1f}, q75 {u.가점01_최저.quantile(.75):.1f}, p10 {u.가점01_최저.quantile(.1):.1f}, p90 {u.가점01_최저.quantile(.9):.1f}", "전기간", "단지(주택형 중 최저)", "data_2026-12-14_단지_종합사본.csv")
for r_ in ck.itertuples():
    kadd(f"최저가점 {r_.단지최저가점구간} 단지의 1순위 경쟁률 중앙", f"{r_.중앙:.2f}", f"{int(r_.n)}단지", f"q25 {r_.q25:.2f}, q75 {r_.q75:.2f}", "전기간", "단지", "agg_가점구간x경쟁률.csv")
for r_ in tot_t.itertuples():
    if r_.유형 in ("신혼부부", "생애최초", "다자녀", "노부모부양"):
        kadd(f"특별공급 {r_.유형} 경쟁률(신청건수/공급세대) 단지 중앙", f"{r_.중앙:.2f}", f"{int(r_.n)}단지", f"q25 {r_.q25:.2f}, q75 {r_.q75:.2f}, 미달 단지 {r_.미달단지비율:.0%}", "전기간", "단지(신청 건수는 사람 수 아닐 수 있음)", "agg_특별공급_유형별_전기간.csv")
for _, r_ in pd.DataFrame(cobs).iterrows():
    kadd(f"쏠림-미달 공존 셀(경쟁률>={int(r_['T'])} & 미달) 관측 vs 순열", f"{int(r_.공존셀_관측)} vs {r_.순열중앙:.0f}", f"지역x연도 셀 {int(r_.셀수_단지5이상)}", f"순열 2.5~97.5% {r_['순열2.5%']:.0f}~{r_['순열97.5%']:.0f}", "연도 내 지역 라벨 순열", "셀(시 단위x연도, 단지>=5)", "agg_쏠림미달_공존_기준선.csv")
kadd("랜덤포레스트 검증 R2 (모델A / 모델B)", f"{rf_df[rf_df.모델.str.startswith('모델A')].검증R2_평균.iloc[0]:.2f} / {rf_df[rf_df.모델.str.startswith('모델B')].검증R2_평균.iloc[0]:.2f}", f"{len(ho):,}주택형, {ho.HOUSE_MANAGE_NO.nunique()}단지", "5겹 단지 단위 분할", "전기간", "주택형", "agg_원인탐색_RF중요도.csv")
kadd("LH 공공분양+신혼희망타운 당첨자 30대 이하 비율(30미만+30대)", f"{(lh['30 미만'].sum() + lh['30대'].sum()) / lh.당첨자수.sum():.1%}", f"{int(lh.당첨자수.sum()):,}명, 86행", f"행별 중앙 {r30.median():.1%}, q25 {r30.quantile(.25):.1%}, q75 {r30.quantile(.75):.1%}", "공급년도 2021~2026", "단지행(공공분양 한정)", "agg_LH_당첨자_구성.csv")
ig = lh[lh.소득합 > 0]
kadd("LH 소득 400만원 초과 비중(소득합>0 75행, 분모=소득합)", f"{ig[INC[2:]].sum().sum() / ig.소득합.sum():.1%}", f"{int(ig.소득합.sum()):,}명", "", "공급년도 2021~2026", "소득합>0 행(공공분양 한정)", "agg_LH_당첨자_구성.csv")
save(pd.DataFrame(kv), "핵심수치표_2차기본28행.csv")  # 핵심수치표.csv(확장판 50행)를 덮어쓰지 않도록 이름 분리

# ---------------------------------------------------------------- 최종 파일 재계산 검증
log("\n=== 제출 전 점검: 최종 CSV를 다시 읽어 핵심 수치 재계산 ===")
chk_u = rd_u = pd.read_csv(OUT / "data_2026-12-14_단지_종합사본.csv", encoding="utf-8-sig", dtype={"HOUSE_MANAGE_NO": str})
cg = chk_u[chk_u.has_일반]
a, _, k = top_share(cg.req1.values.astype(float), cg.req1.values.astype(float), cg.sup.values.astype(float))
log(f"  단지_종합사본 재계산 전기간 쏠림지수 {a:.6f} (표 {tb.iloc[0].쏠림지수_접수기준:.6f}), 일반 단지 {len(cg)} (표 {int(tb.iloc[0].단지수)})")
assert abs(a - tb.iloc[0].쏠림지수_접수기준) < 1e-9 and len(cg) == int(tb.iloc[0].단지수)
for y in cg.연도.unique():
    gg = cg[cg.연도 == y]; a2 = top_share(gg.req1.values.astype(float), gg.req1.values.astype(float), gg.sup.values.astype(float))[0]
    assert abs(a2 - tb[tb.기간 == str(int(y))].쏠림지수_접수기준.iloc[0]) < 1e-9
log("  연도별 쏠림지수 6~7개 모두 재계산 일치")
rg = pd.read_csv(OUT / "agg_지역시x연도_종합.csv", encoding="utf-8-sig")
log(f"  지역시x연도 종합: 단지수_일반 합 {int(rg.단지수_일반.sum())} (일반 단지 {len(cg)}와 일치해야 함), 가점유효 합 {int(rg.단지수_가점유효.sum())} (단지 {int(chk_u.가점유효_01.sum())}), 특공 합 {int(rg.단지수_특공.sum())} (총 공급>0 특공 단지 {int((chk_u.has_특공 & (chk_u.sp_총_공급 > 0)).sum())})")
assert int(rg.단지수_일반.sum()) == len(cg) and int(rg.단지수_가점유효.sum()) == int(chk_u.가점유효_01.sum())
fl = pd.read_csv(OUT / "agg_점수필터_지역x점수.csv", encoding="utf-8-sig")
x = fl[(fl.지역시 == "전국") & (fl.기간 == "전기간(2020~2026)") & (fl.내점수 == 50)].iloc[0]
log(f"  점수필터 전국 50점: 유효단지 {int(x.가점유효_과거단지수)}, 이하 {int(x.최저당첨가점이_내점수이하인_단지수)}, 비율 {x.과거단지중_최저당첨가점이_내점수이하인_비율:.3f}; 직접 재계산 {(chk_u.가점01_최저.dropna() <= 50).mean():.3f}")
assert abs(x.과거단지중_최저당첨가점이_내점수이하인_비율 - (chk_u.가점01_최저.dropna() <= 50).mean()) < 1e-9
log("  재계산 일치 확인 완료. 결과 문서 수치는 이 로그에서 옮긴다.")

(OUT / "analysis_log.txt").write_text("\n".join(LOG), encoding="utf-8")
