"""LH 공공분양 당첨자 통계 CSV 점검(읽기 전용). 사용: python -I check_lh.py <csv>"""
import sys, pandas as pd
p = sys.argv[1]
df = pd.read_csv(p, encoding="cp949", dtype=str, keep_default_na=False)
print("shape", df.shape); print(list(df.columns))
for c in ["공급년도","지역","유형","블록"]:
    print(c, df[c].value_counts(dropna=False).sort_index().to_dict() if c!="블록" else df[c].nunique())
num = df.columns[5:]
n = df[num].apply(lambda s: pd.to_numeric(s.str.replace(",",""), errors="coerce"))
print("빈칸/비숫자 수\n", ((n.isna()) & True).sum().to_dict())
print("비숫자 값 예", {c: sorted(set(df[c][n[c].isna()]))[:5] for c in num if n[c].isna().any()})
print("0 수\n", (n==0).sum().to_dict())
print("음수", (n<0).sum().sum())
age=n[["30 미만","30대","40대","50대","60대 이상"]].sum(axis=1); sex=n[["남성","여성"]].sum(axis=1)
inc=n[list(num[-5:])].sum(axis=1); w=n["당첨자수"]
print("당첨자수 합", w.sum(), "공급호수 합", n["공급호수"].sum())
print("연령합!=당첨", (age!=w).sum(), " 성별합!=당첨", (sex!=w).sum(), " 소득합!=당첨", (inc!=w).sum(), " 소득합>당첨", (inc>w).sum())
print("소득합 총", inc.sum(), " 사전청약 총", n["사전청약당첨자"].sum(), " 당첨-사전-소득 합", (w-n['사전청약당첨자']-inc).sum())
print("(당첨-사전)!=소득 행", ((w-n['사전청약당첨자'])!=inc).sum())
print("당첨>공급 행", (w>n['공급호수']).sum())
print("완전중복행", df.duplicated().sum(), " 키(공급년도,지역,사업지구,블록,유형)중복", df.duplicated(["공급년도","지역","사업지구","블록","유형"],keep=False).sum())
print("키(사업지구,블록,유형)중복", df.duplicated(["사업지구","블록","유형"],keep=False).sum())
print(df.groupby(["공급년도","유형"]).size().unstack(fill_value=0))
print(df.head(5).to_string())
# --- 추가 점검: 소득 전부 0 행, 시도(지역 첫 토큰), 소득합 vs 당첨-사전
z = inc==0
print("소득합==0 행", z.sum(), " 그중 사전청약==0:", (z & (n['사전청약당첨자']==0)).sum(), " 당첨합", w[z].sum())
nz = ~z
print("소득합>0 행", nz.sum(), " 소득합/(당첨-사전) 비율 요약", ((inc[nz])/(w-n['사전청약당첨자'])[nz]).describe().round(3).to_dict())
print("소득>0행 중 소득합>당첨-사전", (inc[nz]>(w-n['사전청약당첨자'])[nz]).sum())
print("시도 첫토큰", df["지역"].str.split().str[0].value_counts().to_dict())
print("사전청약>0 행", (n['사전청약당첨자']>0).sum(), " 사전청약>당첨", (n['사전청약당첨자']>w).sum())
print("공급년도별 당첨합", n.groupby(df["공급년도"])["당첨자수"].sum().to_dict())
