"""우리 데이터 지역 이름 <-> 시 단위 경계(sido_city_boundary.geojson) 매핑표·미매칭 목록·옛이름 대응표·출처표시 생성.

선행: build_boundary.py 실행(sido_city_boundary.geojson 필요). 실행: python build_mapping.py
읽기 전용 입력: 허용목록 CSV, 결합_지역마스터 CSV, 읍면동 원본 GeoJSON(속성만 사용). 원본은 수정하지 않는다.
"""
import json, os, re, collections
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "collect", "sale_info")
SRC = os.path.join(HERE, "raw", "HangJeongDong_ver20261001.geojson")  # 원본 경계 파일은 저장소에 없음(README 참조)
REORG = pd.Timestamp("2026-07-01")   # 인천 구 개편 시점(추정): 조사 노트의 '2026-07-01 이전/이후 경계' 구분에 따름, 공식 확인 못 함

SIDO_FULL = {"서울": "서울특별시", "부산": "부산광역시", "대구": "대구광역시", "인천": "인천광역시", "대전": "대전광역시",
             "울산": "울산광역시", "세종": "세종특별자치시", "경기": "경기도", "강원": "강원특별자치도", "충북": "충청북도",
             "충남": "충청남도", "전북": "전북특별자치도", "경북": "경상북도", "경남": "경상남도", "제주": "제주특별자치도",
             "광주": "전남광주통합특별시", "전남": "전남광주통합특별시", "전남광주통합": "전남광주통합특별시"}
GWANGJU_GU = {"12210", "12240", "12270", "12300", "12330"}   # 경계 파일의 시도 12 안 광주 5개 구 코드(조사 노트 + 파일에서 확인)

INC_MISSING = "(시군구 결측)"
INC_BOUND = "인천광역시"   # 경계의 인천 1칸 이름
# --- 입력
gj = json.load(open(os.path.join(HERE, "sido_city_boundary.geojson"), encoding="utf-8"))["features"]
B = pd.DataFrame([f["properties"] for f in gj]).rename(columns={"sido": "경계_시도명", "city": "경계_시이름", "code": "경계_코드", "key": "경계_key"})
src = json.load(open(SRC, encoding="utf-8"))["features"]
GU = re.compile(r"^(.+시)(.+구)$")
mem = collections.defaultdict(list); emd = []
for f in src:
    p = f["properties"]; m = GU.match(p["sggnm"]); city = m.group(1) if m else p["sggnm"]
    if p["sidonm"] == "인천광역시": city = "인천광역시"   # 인천은 경계에서 1칸(build_boundary.py)
    mem[(p["sidonm"], city)].append(p["sgg"]); emd.append((p["sidonm"], city, p["sggnm"], p["adm_nm"]))
B["경계_구성_sgg코드"] = [";".join(sorted(set(mem[(a, b)]))) for a, b in zip(B.경계_시도명, B.경계_시이름)]
assert len(B) == len(set(zip(B.경계_시도명, B.경계_시이름))) == 220

allow = pd.read_csv(os.path.join(DATA, "sigungu_허용목록.csv"), encoding="utf-8-sig")
M = pd.read_csv(os.path.join(DATA, "data_2026-12-14_결합_지역마스터.csv"), encoding="utf-8-sig")
M["date"] = pd.to_datetime(M.RCRIT_PBLANC_DE.astype(str).str.replace("-", ""), format="%Y%m%d", errors="coerce")
assert M.date.notna().all() and M.HOUSE_MANAGE_NO.is_unique   # 1행 = 1공고(단지)
allow["city"] = allow.시군구.str.replace(r"^(.+시) (.+구)$", r"\1", regex=True)
assert set(allow.시도) <= set(SIDO_FULL), set(allow.시도) - set(SIDO_FULL)

# --- 우리 쪽 이름 단위: (시도, 시 단위 이름)
a_pairs = allow[["시도", "city"]].drop_duplicates()
a_pairs = a_pairs.assign(in_allow=True).rename(columns={"시도": "우리_시도", "city": "우리_시이름"})
# 인천은 한 칸이라 시군구가 결측이어도 SIDO가 인천이면 매핑 가능 -> '(시군구 결측)' 이름으로 포함
MISS0 = (int(M.SIDO.isna().sum()), int(M.SIGUNGU_CITY.isna().sum()), int((M.SIDO.isna() | M.SIGUNGU_CITY.isna()).sum()))  # 채우기 전 결측
M.loc[(M.SIDO == "인천") & M.SIGUNGU_CITY.isna(), "SIGUNGU_CITY"] = INC_MISSING
mm = M.dropna(subset=["SIDO", "SIGUNGU_CITY"])
m_pairs = mm.groupby(["SIDO", "SIGUNGU_CITY"]).size().rename("마스터_공고행수").reset_index()
m_pairs.columns = ["우리_시도", "우리_시이름", "마스터_공고행수"]
O = a_pairs.merge(m_pairs, how="outer", on=["우리_시도", "우리_시이름"], validate="1:1")
O["in_allow"] = O.in_allow.fillna(False).astype(bool); O["마스터_공고행수"] = O.마스터_공고행수.fillna(0).astype(int)
O["출처"] = ["허용목록+지역마스터" if a and n else ("허용목록만" if a else "지역마스터만") for a, n in zip(O.in_allow, O.마스터_공고행수 > 0)]
O["우리_key"] = O.우리_시도 + " " + O.우리_시이름
O["경계_시도명"] = O.우리_시도.map(SIDO_FULL)
O["_join"] = O.우리_시이름.where(O.우리_시도 != "인천", INC_BOUND)   # 인천은 구 이름과 무관하게 한 칸
O = O.merge(B, how="left", left_on=["경계_시도명", "_join"], right_on=["경계_시도명", "경계_시이름"], validate="m:1")

def status(r):
    if pd.isna(r.경계_코드): return "미매칭(경계에 없음)"
    if r.우리_시도 == "인천" and r.경계_코드 != "28000": return "이름은 맞으나 시도 불일치(인천인데 인천 1칸 아님)"
    if r.경계_코드.startswith("12"):
        gw = r.경계_코드 in GWANGJU_GU
        if r.우리_시도 == "광주" and not gw: return "이름은 맞으나 시도 불일치(광주인데 구 아님)"
        if r.우리_시도 == "전남" and gw: return "이름은 맞으나 시도 불일치(전남인데 광주 구)"
        if r.우리_시도 == "전남광주통합": return "매칭(시도 표기 통합 규칙)"
        return "매칭(시도 표기 통합 규칙)"
    if r.우리_시도 == "인천": return "매칭(인천 통합 규칙)"
    return "매칭"
O["매칭상태"] = O.apply(status, axis=1)
cols = ["우리_시도", "우리_시이름", "우리_key", "출처", "마스터_공고행수", "매칭상태", "경계_시도명", "경계_시이름", "경계_코드", "경계_구성_sgg코드", "경계_key"]
O = O[cols].sort_values(["우리_시도", "우리_시이름"]).reset_index(drop=True)
O.to_csv(os.path.join(HERE, "이름_매핑표.csv"), index=False, encoding="utf-8-sig")

# --- 미매칭 (양방향)
u1 = O[O.매칭상태.str.startswith("미매칭") | O.매칭상태.str.contains("불일치")].copy()
u1.insert(0, "방향", "우리->경계 미매칭"); u1["비고"] = u1.매칭상태
matched_keys = set(O.경계_key.dropna())
u2 = B[~B.경계_key.isin(matched_keys)].copy(); u2.insert(0, "방향", "경계->우리 미매칭(허용목록·지역마스터 모두 없음)")
# 경계 중 허용목록엔 있으나 지역마스터엔 없는 것(참고)
m_keys = set(O[O.마스터_공고행수 > 0].경계_key.dropna())
u3 = B[B.경계_key.isin(matched_keys) & ~B.경계_key.isin(m_keys)].copy(); u3.insert(0, "방향", "경계->지역마스터 없음(허용목록에는 있음)")
U = pd.concat([u1, u2, u3], ignore_index=True)
U.to_csv(os.path.join(HERE, "미매칭_목록.csv"), index=False, encoding="utf-8-sig")

# --- 옛 이름 -> 신설 구·통합 시도 대응표
inc = M[(M.SIDO == "인천")]   # 위에서 SIGUNGU_CITY 결측을 INC_MISSING으로 채운 뒤의 값
def cnt(df, nm): return int((df.SIGUNGU_CITY == nm).sum())
def post(df, nm): return int(((df.SIGUNGU_CITY == nm) & (df.date >= REORG)).sum())
rows = []
INC_NOTE = "경계 파일(ver20261001)의 인천 시군구에 옛 {n} 없음(직접 확인). 조사 노트(README 기반): {n}는 개편으로 분할/통합."
rows += [
 ["인천", "서구", "분할", "서해구(28275) 또는 검단구(28290)", "경계에 서구 없음(확인), 서해·검단구 존재(확인). 어느 쪽인지는 단지 주소의 동으로 판단해야 함", "추정(분할 사실은 파일로 확인, 개별 단지 귀속은 주소 키워드 추정)", cnt(inc, "서구"), post(inc, "서구")],
 ["인천", "중구", "분할·통합", "영종구(28155) 또는 제물포구(28125)", "경계에 중구 없음(확인). 영종도 지역은 영종구, 구도심은 제물포구로 보임", "추정(개별 단지 귀속은 주소 키워드 추정)", cnt(inc, "중구"), post(inc, "중구")],
 ["인천", "동구", "통합(이름 소멸)", "제물포구(28125)", "경계에 동구 없음(확인). 제물포구 행정동 목록에 송현·송림·화수·만석·금창동 등 옛 동구 동명이 있음(파일 확인), 옛 동구 전부가 제물포구로 갔는지는 확인 못 함", "추정", cnt(inc, "동구"), post(inc, "동구")],
 ["인천", "서해구·검단구·영종구·제물포구", "신설 이름 사용", "경계에 있음", "우리 데이터가 신설 구 이름을 그대로 씀(경계와 이름 일치)", "확인(이름 일치)", sum(cnt(inc, n) for n in ["서해구", "검단구", "영종구", "제물포구"]), sum(cnt(inc, n) for n in ["서해구", "검단구", "영종구", "제물포구"])],
]
gw = M[M.SIDO == "광주"]; jn = M[M.SIDO == "전남"]
rows += [
 ["광주", "동구·서구·남구·북구·광산구", "시도 통합(구 이름 유지)", "전남광주통합특별시 동구12210·서구12240·남구12270·북구12300·광산구12330", "경계의 시도명은 전남광주통합특별시, 구 이름은 그대로(파일 확인). 조사 노트: README가 시군구 이름 변경 없음, 시도코드만 변경이라고 적음", "확인(이름 기준, 같은 시도 내 이름이 유일함을 경계 파일에서 확인)", len(gw), "해당 없음"],
 ["전남", "22개 시·군(순천시·여수시 등)", "시도 통합(이름 유지)", "전남광주통합특별시 아래 같은 이름(코드 12110~12870)", "경계 파일에서 같은 이름 확인", "확인(이름 기준)", len(jn), "해당 없음"],
]
hw = M[M.SIGUNGU.str.startswith("화성시", na=False)]
for g, c in [("동탄구", "41597"), ("만세구", "41591"), ("병점구", "41595"), ("효행구", "41593")]:
    n = int((hw.SIGUNGU == f"화성시 {g}").sum())
    rows.append(["경기", f"화성시 {g}", "구 신설(2026-02-01, 조사 노트)", f"화성시 {g} sgg {c} -> 시 단위 '화성시'(경계코드 41590)", "시 단위 경계에서는 4구가 화성시 하나로 합쳐짐. 우리 SIGUNGU_CITY는 이미 '화성시'", "확인(합산 규칙)", n, "해당 없음"])
rows.append(["경기", "화성시(구 없이)", "구 없는 표기", "화성시(41590)", "SIGUNGU='화성시'(구 없음) 행", "확인", int((hw.SIGUNGU == "화성시").sum()), "해당 없음"])
for r_ in rows: r_.append("사용 안 함, 참고용 보존(인천은 한 칸)" if r_[0] == "인천" else "사용")
Z = pd.DataFrame(rows, columns=["우리_시도", "우리_옛이름(또는 대상)", "변화 유형", "경계 파일의 대응", "근거", "확실도", "우리 데이터 공고행수(마스터, 전체 기간)", "그중 2026-07-01 이후 행수", "사용 여부"])
Z.to_csv(os.path.join(HERE, "옛이름_신설구_대응표.csv"), index=False, encoding="utf-8-sig")

# --- 인천 옛 구 이름 행의 주소 키워드 분류(추정): 경계 파일의 행정동명 조각과 일치할 때만 신구 후보를 붙인다
KW = {  # 조각은 경계 파일 인천 행정동명에서 뽑음(검단구: 불로대곡·원당·검단·아라·당하·오류왕길·마전, 서해구: 연희·가정·석남·가좌·신현원창·청라·검암경서, 영종구: 영종·용유·운서, 제물포구: 연안·신포·신흥·도원·율목·동인천·만석·화수·화평·송현·송림·금창·개항)
 "서구": {"검단구": ["검단", "불로", "대곡", "원당", "아라", "당하", "오류", "왕길", "마전"], "서해구": ["청라", "가정", "석남", "가좌", "연희", "신현", "원창", "검암", "경서"]},
 "중구": {"영종구": ["영종", "용유", "운서"], "제물포구": ["연안", "신포", "신흥", "도원", "율목", "동인천", "만석", "화수", "화평", "송현", "송림", "금창", "개항"]},
 "동구": {"제물포구": ["송현", "송림", "화수", "화평", "만석", "금창", "동인천"]},
}
KW2 = {"중구": {"영종구": ["운남", "중산", "운북", "을왕", "덕교"]}}   # 영종도 법정동: 경계 파일로는 확인 못 한 지식 기반 추정(낮은 신뢰)
out = []
for r in inc[inc.SIGUNGU_CITY.isin(KW)].itertuples():
    hit = {new: [k for k in ks if k in r.HSSPLY_ADRES] for new, ks in KW[r.SIGUNGU_CITY].items()}
    hit = {k: v for k, v in hit.items() if v}
    tier = "경계파일 행정동명 조각 일치"
    if not hit:
        hit = {k: v for k, v in ((new, [w for w in ws if w in r.HSSPLY_ADRES]) for new, ws in KW2.get(r.SIGUNGU_CITY, {}).items()) if v}
        tier = "지식 기반(파일 확인 못함)"
    cand = "|".join(hit) if hit else "미분류"
    out.append([r.HOUSE_MANAGE_NO, r.SIGUNGU_CITY, r.RCRIT_PBLANC_DE, r.date >= REORG, cand,
                ";".join(sum(hit.values(), [])), tier if hit else "", r.HSSPLY_ADRES])
P = pd.DataFrame(out, columns=["HOUSE_MANAGE_NO", "옛구", "RCRIT_PBLANC_DE", "개편일이후", "추정_신설구", "일치한_주소조각", "근거수준", "HSSPLY_ADRES"])
P["안내"] = "사용 안 함, 참고용 보존(인천은 한 칸으로 합산, 인천 구 단위 값 금지)"   # 재실행해도 유지되도록 생성 코드에 둠
P.to_csv(os.path.join(HERE, "인천_옛구_신설구_추정.csv"), index=False, encoding="utf-8-sig")

# --- 출처표시
open(os.path.join(HERE, "출처표시.txt"), "w", encoding="utf-8").write(
"""[출처표시 문구 - 지도 하단/설명에 그대로 표기]
본 데이터는 통계청 통계지리정보서비스(SGIS, https://sgis.kostat.go.kr)에서 공공누리 제1유형으로 개방한 행정동 경계를 가공한 것이며(가공: vuski/admdongkor, https://github.com/vuski/admdongkor), CC BY 4.0으로 배포됩니다.

[이 파일의 변경 사항 고지 - CC BY 4.0 요구]
이 지도 경계(sido_city_boundary.geojson)는 위 읍면동 경계(admdongkor ver20261001, 경계 기준일 2026-10-01)를 시군구 코드로 합치고, 일반구가 있는 시 13곳은 구를 합쳐 시 단위로 만들고 인천광역시는 11개 구·군(서해·검단·영종·제물포 포함)을 합쳐 1개로 만든 뒤, 1km2 미만의 떨어진 섬을 제거하고 단순화(가중 Visvalingam 25% 유지)하여 좌표를 소수점 4자리로 줄인 2차 가공물입니다. 원 형태와 다릅니다.
라이선스 원문: https://github.com/vuski/admdongkor 의 LICENSE-DATA (가공물 CC BY 4.0, 원자료 SGIS 공공누리 제1유형, 코드는 MIT).
CC BY 4.0 전문: https://creativecommons.org/licenses/by/4.0/
[면책] 본 데이터는 "있는 그대로(as is)" 제공되며 정확성·완전성을 보증하지 않습니다. 원자료 제공기관(SGIS)은 이 저장소의 가공 과정에서 발생한 오류에 대해 책임지지 않습니다. (원 저장소 LICENSE-DATA 4. 면책 / Disclaimer)
""")

# --- 요약 출력(README 숫자 재계산용)
def p(*a): print(*a)
p("우리 이름 단위(시도,시 단위) 수:", len(O), "| 출처:", O.출처.value_counts().to_dict())
p("매칭상태:", O.매칭상태.value_counts().to_dict())
p("미매칭 방향별:", U.방향.value_counts().to_dict())
p(U[["방향", "우리_시도", "우리_시이름", "마스터_공고행수", "경계_시도명", "경계_시이름", "경계_key"]].to_string())
p(f"경계 {len(B)} 중 우리 이름과 매칭된 경계 수:", len(matched_keys), "| 마스터 행 있는 경계:", len(m_keys))
p("마스터 SIGUNGU_CITY 또는 SIDO 결측 행(매핑 불가):", *MISS0, "| 인천 시군구 결측을 인천으로 채운 행:", int((M.SIGUNGU_CITY == INC_MISSING).sum()))
p("인천 옛구 분류:", P.groupby(["옛구", "추정_신설구"]).size().to_dict())
p("인천 옛구 개편일이후:", P.groupby(["옛구", "개편일이후"]).size().to_dict())
p("인천 신설구 행의 개편일 이전 행:", int(((inc.SIGUNGU_CITY.isin(["서해구", "검단구", "영종구", "제물포구"])) & (inc.date < REORG)).sum()))
p(Z.to_string())
p("마스터 '전남광주통합특별시' 주소 행:", int(M.HSSPLY_ADRES.str.contains("전남광주통합특별시", na=False).sum()), M[M.HSSPLY_ADRES.str.contains("전남광주통합특별시", na=False)].SIDO.value_counts().to_dict())
p("허용목록 시도 전남광주통합 행:", int((allow.시도 == "전남광주통합").sum()))
