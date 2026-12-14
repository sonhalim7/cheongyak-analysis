"""분양정보(15098547) 10개 오퍼레이션 점검 + 기존 8개 API와 주택관리번호 매칭 + 지역 결합본 생성.
원본 CSV는 읽기만 한다. 산출물은 이 폴더에만 쓴다. 사용: python -I analyze_detail.py [수집일 YYYY-MM-DD]"""
import re, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "청약_추가자료" / "특별공급_경쟁률_API"
DATE = sys.argv[1] if len(sys.argv) > 1 else "2026-12-14"  # 수집일(데이터 파일명 날짜). today()를 쓰면 다른 날 재실행 시 파일을 못 찾는다
R = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False)  # 문자열 그대로(선행 0 보존, 'NA' 등 NaN 변환 방지)

DET = ["getAPTLttotPblancDetail", "getUrbtyOfctlLttotPblancDetail", "getRemndrLttotPblancDetail",
       "getPblPvtRentLttotPblancDetail", "getOPTLttotPblancDetail"]
MDL = [o.replace("Detail", "Mdl") for o in DET]
det = {o: R(HERE / f"data_{DATE}_{o}.csv") for o in DET}
mdl = {o: R(HERE / f"data_{DATE}_{o}.csv") for o in MDL}

# ---------- 1. 오퍼레이션별 프로필 ----------
SENT = {"": "빈칸", "0": "0", "-": "-"}
rows = []
for o, d in {**det, **mdl}.items():
    key = ["HOUSE_MANAGE_NO", "PBLANC_NO"] + (["MODEL_NO"] if o in mdl else [])
    cells = d.size
    sc = {n: int((d == k).sum().sum()) for k, n in SENT.items()}
    datecols = [c for c in d.columns if re.search(r"(DE|YM)$", c) and not c.endswith("CODE")]
    bad = 0; fmts = set()
    for c in datecols:
        s = d[c][d[c] != ""]
        pat = r"\d{6}" if c.endswith("YM") else r"\d{4}-\d{2}-\d{2}|\d{8}"
        bad += int((~s.str.fullmatch(pat)).sum())
        if not c.endswith("YM") and len(s): fmts.add("YYYY-MM-DD" if s.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all() else "YYYYMMDD" if s.str.fullmatch(r"\d{8}").all() else "혼합")
    pub = d["RCRIT_PBLANC_DE"][d["RCRIT_PBLANC_DE"] != ""].str.replace("-", "") if "RCRIT_PBLANC_DE" in d else None
    reg = [c for c in d.columns if c in ("SUBSCRPT_AREA_CODE", "SUBSCRPT_AREA_CODE_NM", "HSSPLY_ADRES", "HSSPLY_ZIP")]
    rows.append(dict(op=o, 행=len(d), 열=d.shape[1], 완전중복행=int(d.duplicated().sum()),
                     키중복행=int(d.duplicated(key).sum()), 키=("+".join(key)),
                     빈칸셀=sc["빈칸"], 영셀=sc["0"], 하이픈셀=sc["-"], 전체셀=cells,
                     날짜열수=len(datecols), 날짜형식불일치=bad, 날짜형식="/".join(sorted(fmts)),
                     공고일_최소=pub.min() if pub is not None else "", 공고일_최대=pub.max() if pub is not None else "",
                     당첨자발표일열="PRZWNER_PRESNATN_DE" in d, 모집공고일열="RCRIT_PBLANC_DE" in d,
                     지역열=",".join(reg)))
prof = pd.DataFrame(rows); prof.to_csv(HERE / f"profile_ops_{DATE}.csv", index=False, encoding="utf-8-sig")
print(prof.drop(columns=["지역열"]).to_string())

# ---------- 2. 지역 파싱(Detail 5개 합본) ----------
U = pd.concat([d.assign(SRC_OP=o) for o, d in det.items()], ignore_index=True)
assert not U.HOUSE_MANAGE_NO.duplicated().any(), "오퍼레이션 간 주택관리번호 충돌"
SIDO = {"서울특별시": "서울", "서울시": "서울", "서울": "서울", "경기도": "경기", "경기": "경기", "인천광역시": "인천", "인천시": "인천", "인천": "인천",
        "부산광역시": "부산", "부산시": "부산", "부산": "부산", "대구광역시": "대구", "대구": "대구", "광주광역시": "광주", "광주": "광주",
        "대전광역시": "대전", "대전": "대전", "울산광역시": "울산", "울산": "울산", "세종특별자치시": "세종", "세종": "세종",
        "강원도": "강원", "강원특별자치도": "강원", "충청북도": "충북", "충북": "충북", "충청남도": "충남", "충남": "충남", "충천남도": "충남",
        "전라북도": "전북", "전북특별자치도": "전북", "전북": "전북", "전라남도": "전남", "전남": "전남",
        "경상북도": "경북", "경산북도": "경북", "경북": "경북", "경상남도": "경남", "경남": "경남", "제주특별자치도": "제주", "제주": "제주",
        "전남광주통합특별시": "전남광주통합"}  # 2026 공고분 표기. 광주/전남 어느 쪽인지 주소만으로 불명 -> 별도 값 유지
SINGLE = set(SIDO.values()) - {"전남광주통합"}

# 일반구가 있는 시(실제 데이터에서 '시 + XX구'로 반복되는 시). 구를 붙이는 것은 이 목록의 시 뒤에서만. 새 시가 나오면 SEEN_GU assert가 잡는다.
GU_CITY = {"수원시", "성남시", "안양시", "안산시", "고양시", "용인시", "청주시", "천안시", "전주시", "포항시", "창원시", "부천시", "화성시"}
BIG = {"광역시", "특별시", "특별자치시", "특별자치도"}
BADWORD = re.compile(r"(?:지구|택지|단지)$")  # 허용 목록에서 제외하는 비행정 이름
ADM = re.compile(r"^(?:[가-힣0-9]*[읍면동리로길가]|산?\d+(?:-\d+)?(?:번지|일원)?)[,0-9]*$")  # 시군구 바로 뒤에 오는 정상 주소 성분
SEEN_GU = set()  # GU_CITY 밖인데 '시 + XX구 + 동'으로 보이는 것(있으면 목록 보강 필요)

def toks(s):
    t = s.split()
    if len(t) > 1 and t[1] in BIG: t = [t[0] + t[1]] + t[2:]  # '광주 광역시 남구' 띄어쓰기 변형
    return t

def norm(rest):
    """rest[0] 기준 시군구 후보 -> (후보, 원문(붙여쓴 일반구일 때만), 후보 뒤 첫 단어)."""
    if not rest: return "", "", ""
    a = rest[0]
    if a.endswith("특례시"): a = a[:-3] + "시"  # 화성특례시 -> 화성시
    gl = [c for c in GU_CITY if a.startswith(c[:-1]) and len(a) > len(c) and a.endswith("구")]
    if gl: return gl[0] + " " + a[len(gl[0]) - 1:], rest[0], (rest[1] if len(rest) > 1 else "")  # 용인처인구 -> 용인시 처인구
    if len(rest) > 1 and rest[1].endswith("구") and not rest[1].endswith("지구"):
        if a in GU_CITY: return a + " " + rest[1], "", (rest[2] if len(rest) > 2 else "")  # 수원시 영통구
        if a.endswith("시") and len(rest) > 2 and ADM.match(rest[2]): SEEN_GU.add(a)
    return a, "", (rest[1] if len(rest) > 1 else "")

def sido_led(addr):
    """주소가 시도로 시작하는 후보 목록(괄호 안 주소 먼저, 본 주소 나중): [(종류, 시도, 시도 뒤 토큰)]"""
    out = []
    m = re.search(r"\(((?:[가-힣]+(?:특별시|광역시|특별자치시|특별자치도|도|시))\s[^)]*)\)", addr)  # '...번지(충청남도 내포신도시 RH-14BL)'
    if m:
        t = toks(m.group(1))
        if t[0] in SIDO: out.append(("괄호", SIDO[t[0]], t[1:]))
    t = toks(addr)
    if t and t[0] in SIDO: out.append(("본", SIDO[t[0]], t[1:]))
    return out

# ---- 허용 목록(화이트리스트): '시도 + 시군구 + 읍/면/동/리/로/길/번지' 로 이어지는 정상 주소에서만 시군구 후보를 모은다 ----
ev = {}
for hmn, a in zip(U.HOUSE_MANAGE_NO, U.HSSPLY_ADRES):
    for _, sd, rest in sido_led(a):
        c, _, nx = norm(rest)
        if not (c.endswith(("시", "군", "구")) or " " in c) or not ADM.match(nx) or any(BADWORD.search(w) for w in c.split()): continue
        ev.setdefault((sd, c), set()).add(hmn)
        if " " in c: ev.setdefault((sd, c.split()[0]), set()).add(hmn)  # '수원시 영통구' 근거는 '수원시'의 근거도 된다
ev[("세종", "세종시")] = set(U.HOUSE_MANAGE_NO[U.HSSPLY_ADRES.str.startswith(("세종특별자치시", "세종시", "세종 "))])  # 세종은 시군구 없이 동으로 이어짐 -> 별도 근거
WL = {k: len(v) for k, v in ev.items() if v}
assert not SEEN_GU, f"GU_CITY에 없는 '시 + 구' 후보: {SEEN_GU}"
wl = pd.DataFrame([(a, b, n) for (a, b), n in WL.items()], columns=["시도", "시군구", "근거 단지 수"]).sort_values(["시도", "시군구"])
wl.to_csv(HERE / "sigungu_허용목록.csv", index=False, encoding="utf-8-sig")
print(f"\n[허용 목록] {len(wl)}개 (시도 {wl.시도.nunique()}개)")

def parse(addr, area_nm):
    cs = sido_led(addr); sido, sgg, stat, src, raw = "", "", "OK", "", ""
    hit = None
    for kind, sd, rest in cs:
        c, rw, _ = norm(rest)
        if (sd, c) in WL: hit = (kind, sd, c, rw, ""); break
        if " " in c and (sd, c.split()[0]) in WL: hit = (kind, sd, c.split()[0], rw, "/구허용목록밖(시로처리)"); break
    if hit:
        kind, sido, sgg, rw, extra = hit
        stat = ("괄호주소" if kind == "괄호" else "OK") + ("/붙여쓴일반구정규화" if rw else "") + extra
        raw = rw; src = "주소"
    elif cs:  # 시도로 시작하지만 시군구가 허용 목록에 없음
        kind, sido, rest = cs[-1]; src = "주소"
        raw = rest[0] if rest else ""
        stat = "허용목록밖(시군구빈칸)" if rest else "시군구없음"
    else:
        t = toks(addr)
        if t and re.search(r"[시군구]$", t[0]):  # '수원시 …'처럼 시도 생략: 거주지역 코드명이 단일 시도일 때만 시도 확정, 허용 목록에 있어야 시군구 채움
            sido = area_nm if area_nm in SINGLE else ""
            c, rw, _ = norm(t)
            if sido and (sido, c) in WL: sgg, stat, raw = c, "시도생략" + ("/붙여쓴일반구정규화" if rw else ""), rw
            else: stat, raw = "시도생략_허용목록밖", t[0]
            src = "코드명" if sido else ""
        else:
            stat = "주소파싱불가"
    if sido in ("", "전남광주통합"):  # 시도 불명/통합특별시 -> 거주지역코드명이 단일 시도일 때만 사용
        sido = area_nm if area_nm in SINGLE else ""
        src = "코드명" if sido else ""
    if sido == "세종":  # 세종은 시군구 없이 동으로 이어진다(허용 목록의 '세종시'는 별도 근거)
        sgg = "세종시"
        if stat.startswith(("허용목록밖", "시군구없음")): stat, raw = "OK", ""
    return pd.Series([sido, sgg, stat, src, raw])

U[["SIDO", "SIGUNGU", "PARSE_STAT", "SIDO_SRC", "SIGUNGU_SRC"]] = [parse(a, n) for a, n in zip(U.HSSPLY_ADRES, U.SUBSCRPT_AREA_CODE_NM)]
# 계열 보완: 허용 목록 밖이라 빈칸인 단지는, 같은 시도의 다른 행(주소/단지명에 같은 계열 이름 포함)이 '단일 시군구'로 확인될 때만 채운다
done = U.SIGUNGU.ne("") & U.PARSE_STAT.str.match(r"OK|괄호주소|시도생략$")
for i in U.index[U.PARSE_STAT.str.startswith(("허용목록밖", "시도생략_허용목록밖")) & U.SIGUNGU_SRC.ne("")]:
    stem = re.sub(r"(?:신도시|혁신도시|택지개발지구|지구|택지|단지)$", "", U.at[i, "SIGUNGU_SRC"])
    if len(stem) < 2 or ADM.match(U.at[i, "SIGUNGU_SRC"]) or not U.at[i, "SIDO"]: continue  # 읍면동 이름은 계열명이 아님
    e = U[done & U.SIDO.eq(U.at[i, "SIDO"]) & (U.HSSPLY_ADRES + " " + U.HOUSE_NM).str.contains(stem, regex=False)]
    if e.SIGUNGU.nunique() == 1 and len(e) >= 2:  # 근거 1행짜리는 보완하지 않는다
        U.at[i, "SIGUNGU"] = e.SIGUNGU.iloc[0]
        U.at[i, "PARSE_STAT"] = f"계열보완(근거 {len(e)}행: '{stem}' 포함 행이 모두 {e.SIGUNGU.iloc[0]})"
# 시도 빈칸 구분 표시: 거주지역코드명이 다중값('경기,서울,인천'/'전국')이라 단일 시도로 못 채운 것 vs 코드명 자체가 빈칸
blank = U.SIDO.eq("")
U.loc[blank, "PARSE_STAT"] += np.where(U.SUBSCRPT_AREA_CODE_NM[blank].eq(""), "/시도빈칸(코드명없음)", "/시도빈칸(다중값)")
# 시 단위 키: 일반구 시는 구 유무와 관계없이 같은 시로 묶는다(구 없이 적힌 '수원시'와 '수원시 장안구'가 갈라지지 않게)
U["SIGUNGU_CITY"] = U.SIGUNGU.str.split().str[0].fillna("")
sg = U.SIGUNGU[U.SIGUNGU != ""]
assert sg.str.contains(r"[시군구]$").all(), sg[~sg.str.contains(r"[시군구]$")].unique()  # 시/군/구로 끝나는 값만
sp = sg[sg.str.contains(" ")].str.split(expand=True)
assert not sg.str.contains(r"(?:지구|택지|단지)(?: |$)").any(), sg[sg.str.contains(r"(?:지구|택지|단지)(?: |$)")].unique()
assert sp[0].isin(GU_CITY).all() and sp[1].str.endswith("구").all() and not sp[1].str.endswith("지구").any(), "가짜 시군구('시 + 지구' 등)"
assert set(sg) <= set(wl.시군구), set(sg) - set(wl.시군구)  # 채워진 시군구는 전부 허용 목록 안
# 검토용 CSV: (a) 근거 1~2단지, (b) 비행정 단어 포함, (c) 목록 밖이라 빈칸
cols = ["HOUSE_MANAGE_NO", "HOUSE_NM", "HSSPLY_ADRES", "PARSE_STAT", "SIGUNGU_SRC"]
ra = wl[wl["근거 단지 수"] <= 2].assign(구분="(a)근거1~2단지"); rb = wl[wl.시군구.str.contains("신도시|혁신도시|지구|단지|특구|경제자유구역")].assign(구분="(b)비행정단어")
rc = U[U.SIGUNGU.eq("") ].assign(구분="(c)목록밖_빈칸", 시도=lambda x: x.SIDO, 시군구="")[["구분", "시도", "시군구"] + cols]
rv = pd.concat([ra, rb, rc], ignore_index=True)[["구분", "시도", "시군구", "근거 단지 수"] + cols]
rv.to_csv(HERE / "sigungu_검토필요.csv", index=False, encoding="utf-8-sig")
print(f"[검토필요] (a){len(ra)} (b){len(rb)} (c){len(rc)}")
# 주소 시도 vs 거주지역코드명 비교: 주소에서 시도를 얻은 행만 대상(코드명으로 채운 행은 자기 자신과 비교하는 셈이라 제외)
AREA = U.SUBSCRPT_AREA_CODE_NM.map(lambda s: set(re.split(r"[,\s]+", s)) & SINGLE)  # 다중값은 풀어서 시도 집합으로
c0 = U.SUBSCRPT_AREA_CODE.eq("")
c1 = ~c0 & U.SIDO_SRC.ne("주소")
c2 = ~c0 & U.SIDO_SRC.eq("주소") & AREA.map(len).eq(0)
CMP = ~c0 & U.SIDO_SRC.eq("주소") & AREA.map(len).gt(0)
U["SIDO_AREA_MISMATCH"] = CMP & ~pd.Series([s in a for s, a in zip(U.SIDO, AREA)], index=U.index)
print("\n[주소 파싱]"); print(U.groupby("SRC_OP").PARSE_STAT.value_counts().unstack(fill_value=0).to_string())
print(f"[시도 불일치 비교] 전체 {len(U)}행 = 비교 {int(CMP.sum())} (다중값 풀어 비교 {int((CMP & U.SUBSCRPT_AREA_CODE_NM.str.contains('[, ]')).sum())}, 단일 {int((CMP & ~U.SUBSCRPT_AREA_CODE_NM.str.contains('[, ]')).sum())})"
      f" + 제외 {int((c0 | c1 | c2).sum())} (거주지역 코드 빈칸 {int(c0.sum())}[{U[c0].SRC_OP.value_counts().to_dict()}], 시도를 코드명으로 채움/빈칸 {int(c1.sum())}"
      f"[통합특별시 표기 {int((c1 & U.HSSPLY_ADRES.str.contains('전남광주통합특별시')).sum())}], 코드명에 시도 없음 {int(c2.sum())})")
assert int(CMP.sum()) + int((c0 | c1 | c2).sum()) == len(U)
print("시도 불일치:", int(U.SIDO_AREA_MISMATCH.sum()), "/ 비교", int(CMP.sum()))
print(U[U.SIDO_AREA_MISMATCH][["SRC_OP", "HOUSE_MANAGE_NO", "SUBSCRPT_AREA_CODE_NM", "SIDO", "HSSPLY_ADRES"]].head(8).to_string())
print("시도 비어있음:", int((U.SIDO == "").sum()), " 시군구 비어있음:", int((U.SIGUNGU == "").sum()), " 일반구 시인데 구 없이 기재(SIGUNGU==시):", U.SIGUNGU.isin(GU_CITY).sum(), U.SIGUNGU[U.SIGUNGU.isin(GU_CITY)].value_counts().to_dict())
U["SIGUNGU_KEY"] = (U.SIDO + " " + U.SIGUNGU).str.strip()
REG = U[["HOUSE_MANAGE_NO", "PBLANC_NO", "SRC_OP", "HOUSE_NM", "HOUSE_SECD_NM", "RCRIT_PBLANC_DE", "PRZWNER_PRESNATN_DE",
         "SUBSCRPT_AREA_CODE", "SUBSCRPT_AREA_CODE_NM", "HSSPLY_ZIP", "HSSPLY_ADRES", "SIDO", "SIGUNGU", "SIGUNGU_CITY", "PARSE_STAT", "SIDO_SRC", "SIGUNGU_SRC"]]
REG.to_csv(HERE / f"data_{DATE}_결합_지역마스터.csv", index=False, encoding="utf-8-sig")

# 시군구 표본 단지 수 분포 (APT 상세 기준 / 전체 기준)
def dist(df, name):
    g = df[df.SIGUNGU != ""].groupby("SIGUNGU_KEY").size().sort_values(ascending=False)
    print(f"\n[{name}] 시군구 {len(g)}개, 단지 {int(g.sum())}, 중앙값 {g.median()}, 사분위 {g.quantile(.25)}~{g.quantile(.75)}")
    print("상위10:", g.head(10).to_dict()); print("하위(1단지) 개수:", int((g == 1).sum()), " <5단지:", int((g < 5).sum()), " >=30단지:", int((g >= 30).sum()))
    c = df[df.SIGUNGU != ""].assign(k=lambda x: x.SIDO + " " + x.SIGUNGU_CITY).groupby("k").size()  # 일반구 시를 시 단위로 합친 기준
    print(f"시 단위(SIGUNGU_CITY) 합산 기준: {len(c)}개, 중앙값 {c.median()}, 1단지 {int((c == 1).sum())}, <5단지 {int((c < 5).sum())}, >=30단지 {int((c >= 30).sum())}, 상위5 {c.sort_values(ascending=False).head(5).to_dict()}")
    return g
dist(U[U.SRC_OP == DET[0]], "APT 상세").rename("단지수").to_csv(HERE / f"sigungu_단지수_APT_{DATE}.csv", encoding="utf-8-sig")
dist(U, "전체 상세 5종").rename("단지수").to_csv(HERE / f"sigungu_단지수_전체_{DATE}.csv", encoding="utf-8-sig")

# ---------- 3. 기존 8개 API와 주택관리번호 매칭 ----------
OLDOPS = {"getAPTLttotPblancCmpet": DET[0], "getAPTSpsplyReqstStus": DET[0], "getAptLttotPblancScore": DET[0],
          "getUrbtyOfctlLttotPblancCmpet": DET[1], "getRemndrLttotPblancCmpet": DET[2],
          "getPblPvtRentLttotPblancCmpet": DET[3], "getOPTLttotPblancCmpet": DET[4], "getCancResplLttotPblancCmpet": None}
allhmn = set(U.HOUSE_MANAGE_NO); allkey = set(zip(U.HOUSE_MANAGE_NO, U.PBLANC_NO))
mrows = []; olds = {}; unm_all = []
for o, tgt in OLDOPS.items():
    d = R(OLD / f"data_{DATE}_{o}.csv"); olds[o] = d
    h = set(d.HOUSE_MANAGE_NO)
    tg = set(det[tgt].HOUSE_MANAGE_NO) if tgt else allhmn
    inu = d.HOUSE_MANAGE_NO.isin(allhmn)
    keym = pd.Series(list(zip(d.HOUSE_MANAGE_NO, d.PBLANC_NO)), index=d.index).isin(allkey)
    mrows.append(dict(기존API=o, 대응_분양정보=tgt or "(대응 없음: 5종 합본)", 행=len(d), 단지수=len(h),
                      단지매칭_대응op=len(h & tg), 단지매칭률_대응op=round(len(h & tg) / len(h), 4),
                      단지매칭_5종합본=len(h & allhmn), 단지매칭률_5종합본=round(len(h & allhmn) / len(h), 4),
                      행매칭률_5종합본=round(inu.mean(), 4), 키쌍매칭률_5종합본=round(keym.mean(), 4), 미매칭단지=len(h - allhmn)))
    um = d[~inu].drop_duplicates("HOUSE_MANAGE_NO").assign(API=o)[["API", "HOUSE_MANAGE_NO"]]
    unm_all.append(um)
M = pd.DataFrame(mrows); M.to_csv(HERE / f"match_summary_{DATE}.csv", index=False, encoding="utf-8-sig")
print("\n[매칭]"); print(M.to_string())
UN = pd.concat(unm_all); UN["연도"] = UN.HOUSE_MANAGE_NO.str[:4]
print("\n[미매칭 단지 연도별]"); print(UN.groupby(["API", "연도"]).size().unstack(fill_value=0).to_string())
print("\n[분양정보 쪽 연도별 단지수(5종)]"); print(U.groupby([U.HOUSE_MANAGE_NO.str[:4], "SRC_OP"]).size().unstack(fill_value=0).to_string())
print("\n[기존 API 연도별 단지수 대비 미매칭률 — 가점/신청현황]")
for o in ["getAptLttotPblancScore", "getAPTSpsplyReqstStus", "getAPTLttotPblancCmpet"]:
    d = olds[o].drop_duplicates("HOUSE_MANAGE_NO"); d = d.assign(yr=d.HOUSE_MANAGE_NO.str[:4], m=d.HOUSE_MANAGE_NO.isin(allhmn))
    print(o, d.groupby("yr").m.agg(["size", "sum"]).assign(미매칭=lambda x: x["size"] - x["sum"]).T.to_dict())
print("\n[역방향] 분양정보 단지 중 기존 8개 API 어디에도 없는 단지(연도/유형)")
seen = set().union(*[set(d.HOUSE_MANAGE_NO) for d in olds.values()])
U["IN_OLD"] = U.HOUSE_MANAGE_NO.isin(seen)
print(U.groupby("SRC_OP").IN_OLD.agg(["size", "sum"]).assign(없음=lambda x: x["size"] - x["sum"], 없음률=lambda x: (1 - x["sum"] / x["size"]).round(3)).to_string())
print(U[~U.IN_OLD].groupby([U.HOUSE_MANAGE_NO.str[:4], "SRC_OP"]).size().unstack(fill_value=0).to_string())
print("없는 단지 접수시작일 최소/최대(APT):", U[(~U.IN_OLD) & (U.SRC_OP == DET[0])].RCEPT_BGNDE.agg(["min", "max"]).tolist(), " 오늘 이후 접수 시작:", int(((~U.IN_OLD) & (U.SRC_OP == DET[0]) & (U.RCEPT_BGNDE > DATE)).sum()))
print("취소후재공급 단지가 속한 분양정보 오퍼레이션:", U[U.HOUSE_MANAGE_NO.isin(set(olds["getCancResplLttotPblancCmpet"].HOUSE_MANAGE_NO))].SRC_OP.value_counts().to_dict())
UN.to_csv(HERE / f"unmatched_hmn_{DATE}.csv", index=False, encoding="utf-8-sig")

# ---------- 4. 결합본 (가점, 특별공급 신청현황) ----------
# 분양정보 5종은 HOUSE_MANAGE_NO가 서로 겹치지 않고(assert) 각 오퍼레이션 내 유일 -> m:1 병합 시 행 수 불변이어야 함.
rcols = [c for c in REG.columns if c not in ("PBLANC_NO",)]
rg = REG[rcols].rename(columns={c: "분양_" + c for c in rcols if c != "HOUSE_MANAGE_NO"})
for o, name in [("getAptLttotPblancScore", "가점"), ("getAPTSpsplyReqstStus", "특별공급신청현황")]:
    left = olds[o]; n0 = len(left)
    j = left.merge(rg, on="HOUSE_MANAGE_NO", how="left", validate="m:1", indicator=True)
    assert len(j) == n0
    nm = int((j._merge == "left_only").sum()); nmh = left[~left.HOUSE_MANAGE_NO.isin(allhmn)].HOUSE_MANAGE_NO.nunique()
    # PBLANC_NO도 일치하는지 (분양 PBLANC_NO == HMN 임을 이미 확인)
    pb = (j["PBLANC_NO"] != j["HOUSE_MANAGE_NO"]).sum()
    j = j.drop(columns="_merge")
    j.to_csv(HERE / f"data_{DATE}_결합_{name}.csv", index=False, encoding="utf-8-sig")
    sg_blank = int(((j.분양_SIGUNGU == "") & (j.분양_SRC_OP != "")).sum()); sd_blank = int((j.분양_SIDO == "").sum()) - nm
    if DATE == "2026-12-14":  # 이 수집일 스냅샷의 기대값(재생성 전후 비교용)
        assert (n0, sg_blank) == {"가점": (30697, 205), "특별공급신청현황": (12738, 67)}[name], (name, n0, sg_blank)
    assert sd_blank == 0, f"{name}: 시도 빈칸 {sd_blank}행"
    print(f"\n[결합_{name}] 결합 전 {n0}행 -> 후 {len(j)}행, 열 {left.shape[1]}->{j.shape[1]}, 미매칭 행 {nm} ({nm/n0:.2%}), 미매칭 단지 {nmh}/{left.HOUSE_MANAGE_NO.nunique()}, 시도 빈칸 행 {sd_blank}, 시군구 빈칸 행(매칭분) {sg_blank}, 기존 PBLANC_NO!=HMN 행 {pb}")
    print("  매칭분 SRC_OP:", j.분양_SRC_OP.value_counts().to_dict())
