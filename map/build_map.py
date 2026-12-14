r"""청약 인터랙티브 지도 빌드 (단일 index.html 생성).

입력(읽기만 함):
  analysis/stage2/agg_*.csv, data_2026-12-14_단지_종합사본.csv
  boundary/sido_city_boundary.geojson, 이름_매핑표.csv, 미매칭_목록.csv, 출처표시.txt
출력(이 폴더): index.html, 검토용_지역값.csv, 재현대조_로그.txt
실행: python -I build_map.py   (기존 index.html이 있으면 이전본_시각\ 으로 먼저 복사)
"""
import json, math, shutil, hashlib, datetime, re, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
AN = HERE.parent / "analysis" / "stage2"
BD = HERE.parent / "boundary"
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


def R(p):
    return pd.read_csv(p, dtype=str, encoding="utf-8-sig", keep_default_na=False)


def num(s):
    return None if s == "" else float(s)


def rd(x, d):
    return None if x is None else round(x, d)


def flag(s):
    return {"": 0, "표본주의": 1, "표본적음": 2}[s]


# ---------- 이전본 보존 ----------
idx = HERE / "index.html"
if idx.exists():
    stamp = datetime.datetime.fromtimestamp(idx.stat().st_mtime).strftime("%Y%m%d-%H%M%S")
    old = HERE / f"이전본_{stamp}"
    old.mkdir(exist_ok=True)
    for n in ["index.html", "build_map.py", "template.html", "README.md", "검토용_지역값.csv", "재현대조_로그.txt"]:
        if (HERE / n).exists() and not (old / n).exists():
            shutil.copy2(HERE / n, old / n)
    (old / "sha256.txt").write_text(
        "\n".join(f"{hashlib.sha256((old / f.name).read_bytes()).hexdigest()}  {f.name}"
                  for f in sorted(old.iterdir()) if f.name != "sha256.txt"), encoding="utf-8")
    log("이전본 보존:", old.name)

# ---------- 기간 ----------
YEARS = [str(y) for y in range(2020, 2027)]
PER_IDS = ["전기간"] + YEARS + ["2020~2021", "2022~2023", "2024~2026"]
PER_SHORT = ["전기간"] + YEARS + ["2020~21", "2022~23", "2024~26"]
PAIR = {"2020~2021": ["2020", "2021"], "2022~2023": ["2022", "2023"], "2024~2026": ["2024", "2025", "2026"]}

# ---------- 단지 사본: 기간별 분모 ----------
dj = R(AN / "data_2026-12-14_단지_종합사본.csv")
g = dj[dj.has_일반 == "True"].copy()
g["req1"] = g.req1.astype(float)
g["sup"] = g.sup.astype(float)
g["rate1"] = g.rate1.astype(float)


def sel(pid):
    if pid == "전기간":
        return g
    if pid in YEARS:
        return g[g.연도 == pid]
    return g[g.기간3 == pid]


PT = []
for pid in PER_IDS:
    s = sel(pid)
    PT.append(dict(id=pid, n=int(len(s)), nUnk=int((s.지역시 == "지역 확인 안 됨").sum()),
                   req=float(s.req1.sum()), sup=float(s.sup.sum()), d0=s.공고일.min(), d1=s.공고일.max()))
assert PT[0]["n"] == 2531 and PT[0]["req"] == 12697823 and PT[0]["sup"] == 922843, PT[0]
assert sum(PT[i]["n"] for i in range(1, 8)) == 2531
log("기간별 분모(일반 단지, 지역 확인 안 됨 포함):", [(p["id"], p["n"], int(p["req"]), int(p["sup"])) for p in PT])
# 연도 쏠림표와 분모 대조
yy = R(AN / "agg_연도_쏠림지수.csv")
for _, r in yy.iterrows():
    k = PER_IDS.index(r["기간"]) if r["기간"] in PER_IDS else None
    if k is not None:
        assert int(r["단지수"]) == PT[k]["n"] and float(r["접수합"]) == PT[k]["req"] and float(r["공급합"]) == PT[k]["sup"], r["기간"]
log("분모 = agg_연도_쏠림지수.csv(전기간·연도 8행)와 일치")

# ---------- 경계 ----------
gj = json.load(open(BD / "sido_city_boundary.geojson", encoding="utf-8"))
feats = gj["features"]
assert len(feats) == 220
mp = R(BD / "이름_매핑표.csv")
o2b = dict(zip(mp.우리_key, mp.경계_key))
o2b["인천 전체"] = "인천 전체"
GWANGJU = {"12210", "12240", "12270", "12300", "12330"}
GU13 = ["수원시", "성남시", "안양시", "안산시", "고양시", "용인시", "청주시", "천안시", "전주시", "포항시", "창원시", "부천시", "화성시"]
bidx = {f["properties"]["key"]: i for i, f in enumerate(feats)}
assert len(bidx) == 220

# 표시 이름: 우리 key(광주·전남 구분 유지), 없으면 코드 규칙
disp = {}
for _, r in mp.iterrows():
    if r["우리_시도"] != "전남광주통합" and r["경계_key"] not in disp and r["매칭상태"].startswith("매칭"):
        if r["우리_key"] != "인천 (시군구 결측)" and not r["우리_key"].startswith("인천 "):
            disp[r["경계_key"]] = r["우리_key"]
SHORT_SIDO = {"서울특별시": "서울", "부산광역시": "부산", "대구광역시": "대구", "인천광역시": "인천", "대전광역시": "대전",
              "울산광역시": "울산", "세종특별자치시": "세종", "경기도": "경기", "강원특별자치도": "강원", "충청북도": "충북",
              "충청남도": "충남", "전북특별자치도": "전북", "경상북도": "경북", "경상남도": "경남", "제주특별자치도": "제주",
              "전남광주통합특별시": "전남"}
reg = []
for i, f in enumerate(feats):
    p = f["properties"]
    bk = p["key"]
    if bk in disp:
        name = disp[bk]
    elif bk == "인천 전체":
        name = "인천 전체"
    elif p["sido"] == "전남광주통합특별시":
        name = ("광주 " if p["code"] in GWANGJU else "전남 ") + p["city"]
    else:
        name = f'{SHORT_SIDO[p["sido"]]} {p["city"]}'
    kind = 2 if bk == "인천 전체" else (1 if any(name.endswith(" " + c) for c in GU13) else 0)
    reg.append(dict(name=name, sido=name.split(" ")[0], kind=kind, bkey=bk))
assert sum(1 for r in reg if r["kind"] == 1) == 13, [r["name"] for r in reg if r["kind"] == 1]
assert len({r["name"] for r in reg}) == 220

# 투영(등장방형, 위도 37.5 기준) 후 정수 경로(상대 이동)
K = 2000.0
COS = math.cos(math.radians(37.5))
LON0, LAT0 = 126.0, 38.7


def prj(lon, lat):
    return round((lon - LON0) * COS * K), round((LAT0 - lat) * K)


def ring_d(ring):
    pts, last = [], None
    for lon, lat in ring:
        q = prj(lon, lat)
        if q != last:
            pts.append(q)
            last = q
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts.pop()
    if len(pts) < 3:
        return ""
    s = f"M{pts[0][0]} {pts[0][1]}l"
    s += " ".join(f"{b[0]-a[0]} {b[1]-a[1]}" for a, b in zip(pts, pts[1:]))
    return s + "z"


paths = []
allx, ally = [], []
for f in feats:
    geom = f["geometry"]
    polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
    d = ""
    for poly in polys:
        for ring in poly:
            d += ring_d(ring)
            for lon, lat in ring:
                x, y = prj(lon, lat)
                allx.append(x)
                ally.append(y)
    assert d, f["properties"]
    paths.append(d)
DOK = prj(131.8695, 37.2394)  # 독도(경계 자료에는 없음, 위치 표시만)
allx.append(DOK[0])
ally.append(DOK[1])


def vb(lon0, lon1, lat0, lat1):
    x0, y1 = prj(lon0, lat0)
    x1, y0 = prj(lon1, lat1)
    return [x0, y0, x1 - x0, y1 - y0]


pad = 60
views = {"full": [min(allx) - pad, min(ally) - pad, max(allx) - min(allx) + 2 * pad, max(ally) - min(ally) + 2 * pad],
         "metro": vb(126.35, 127.7, 36.9, 38.0), "seoul": vb(126.72, 127.22, 37.40, 37.72)}
log("path 길이 합(B):", sum(len(p) for p in paths), "views:", views)

# ---------- 집계 -> 기록 ----------
def mkrec(row, tot):
    n = int(row["단지수_일반"])
    ns = int(row["단지수_가점유효"])
    rec = {"n": n, "ns": ns, "fg": flag(row["표본적음_일반"]), "fs": flag(row["표본적음_가점"])}
    if n > 0:
        req, sup = float(row["접수건수합_1순위"]), float(row["공급세대합"])
        sh, sp = req / tot["req"], sup / tot["sup"]
        rec.update(sh=rd(sh, 7), sp=rd(sp, 7), ra=rd(sh / sp, 4) if sp > 0 else None,
                   rm=rd(num(row["경쟁률_중앙"]), 4), q1=rd(num(row["경쟁률_q25"]), 4), q3=rd(num(row["경쟁률_q75"]), 4),
                   ur=rd(num(row["미달단지비율"]), 4), nu=int(row["미달단지수"]))
    if ns > 0:
        rec.update(sm=rd(num(row["최저가점_중앙"]), 2), s1=rd(num(row["최저가점_q25"]), 2), s3=rd(num(row["최저가점_q75"]), 2))
    if row["상위10%_산출가능"] == "True":
        rec["cc"] = rd(num(row["상위10%_접수비중_지역내"]), 4)
    if row["괴리_산출가능"] == "True":
        rec["gp"] = rd(num(row["괴리"]), 4)
    return rec


src = {"전기간": R(AN / "agg_지역시_전기간_종합.csv"), "연도": R(AN / "agg_지역시x연도_종합.csv"), "기간3": R(AN / "agg_지역시x기간3_종합.csv")}
data = []
emb_rows = []
unmapped = set()
for k, pid in enumerate(PER_IDS):
    if pid == "전기간":
        df = src["전기간"]
    elif pid in YEARS:
        df = src["연도"][src["연도"].연도 == pid]
    else:
        df = src["기간3"][src["기간3"].기간3 == pid]
    # 기간 합계 대조: 지역 확인 안 됨 행 포함 전체 합 = 분모
    assert float(df.접수건수합_1순위.astype(float).sum()) == PT[k]["req"], pid
    assert float(df.공급세대합.astype(float).sum()) == PT[k]["sup"], pid
    assert int(df.단지수_일반.astype(int).sum()) == PT[k]["n"], pid
    arr = [None] * 220
    for _, row in df.iterrows():
        key = row["지역시"]
        if key == "지역 확인 안 됨":
            continue
        if key not in o2b:
            unmapped.add(key)
            continue
        i = bidx[o2b[key]]
        assert arr[i] is None, (pid, key)
        arr[i] = mkrec(row, PT[k])
        emb_rows.append((reg[i]["name"], PER_SHORT[k], arr[i]))
    data.append(arr)
assert not unmapped, unmapped
log("집계 지역 키 -> 경계 연결: 미연결 0, 칸 중복 0(assert). 전기간 값이 있는 칸:", sum(1 for a in data[0] if a), "/ 220")

# 순열 기준선(전기간, 단지 5개 이상만)
bl = R(AN / "agg_지역시_접수공급비중_순열기준선.csv")
BLM = {"기준선 위": 1, "기준선 아래": -1, "범위 안": 0}
cnt = {1: 0, -1: 0, 0: 0}
for _, r in bl.iterrows():
    if r["지역시"] == "지역 확인 안 됨":
        continue
    i = bidx[o2b[r["지역시"]]]
    rec = data[0][i]
    assert abs(rec["ra"] - float(r["접수/공급_비중비"])) < 1e-3 * max(1, rec["ra"]), (r["지역시"], rec["ra"], r["접수/공급_비중비"])
    assert abs(rec["sh"] - float(r["접수비중"])) < 1e-6
    if int(r["단지수"]) >= 5:
        rec["bl"] = BLM[r["기준선대비"]]
        cnt[rec["bl"]] += 1
log("전기간 비중비·접수비중 = 순열기준선 CSV와 일치(198곳). 기준선 위/아래/범위 안(단지 5개 이상):", cnt[1], cnt[-1], cnt[0])
assert (cnt[1], cnt[-1], cnt[0]) == (17, 22, 90)

# ---------- 시도 ----------
SIDO_ORDER = ["서울", "인천", "경기", "부산", "대구", "광주", "대전", "울산", "세종", "강원", "충북", "충남", "전북", "전남", "경북", "경남", "제주"]
s0 = R(AN / "agg_시도_전기간_종합.csv")
s1 = R(AN / "agg_시도x연도_종합.csv")
sido_data = {}
for k, pid in enumerate(PER_IDS[:8]):
    df = s0 if pid == "전기간" else s1[s1.연도 == pid]
    assert float(df.접수건수합_1순위.astype(float).sum()) == PT[k]["req"], ("시도", pid)
    d = {}
    for _, row in df.iterrows():
        d[row["SIDO"]] = mkrec(row, PT[k])
    sido_data[k] = [d.get(s) for s in SIDO_ORDER]
assert set(s0.SIDO) == set(SIDO_ORDER), set(s0.SIDO) ^ set(SIDO_ORDER)

# ---------- 점수 필터 ----------
sf = R(AN / "agg_점수필터_지역x점수.csv")
CN = "최저당첨가점이_내점수이하인_단지수"
VN = "가점유효_과거단지수"
RC = "과거단지중_최저당첨가점이_내점수이하인_비율"
BASES = [("전기간(2020~2026)", "전기간(2020~2026)"), ("최근(2024~2026)", "최근(2024~2026)")]
score = []
for bid, lab in BASES:
    x = sf[sf.기간 == bid]
    rg, nat = {}, None
    for key, gg in x.groupby("지역시"):
        gg = gg.assign(s=gg.내점수.astype(int)).sort_values("s")
        assert list(gg.s) == list(range(10, 85)), key
        n = int(gg[VN].iloc[0])
        assert (gg[VN].astype(int) == n).all()
        c = [int(v) for v in gg[CN]]
        assert all(abs(ci / n - float(rv)) < 1e-9 for ci, rv in zip(c, gg[RC])), key
        hn = int(gg["가점유효_과거주택형수"].iloc[0])
        hc = [int(v) for v in gg["최저당첨가점이_내점수이하인_주택형수"]]
        assert (gg["가점유효_과거주택형수"].astype(int) == hn).all()
        ent = {"n": n, "f": flag(gg.표본.iloc[0]), "c": c, "hn": hn, "h": hc}
        if key == "전국":
            nat = ent
        else:
            rg[bidx[o2b[key]]] = ent
    score.append(dict(id=bid, label=lab, reg=rg, nat=nat))
    log("점수 필터", bid, "지역", len(rg), "전국 단지", nat["n"])

# ---------- 서울 vs 지방 ----------
sj0 = R(AN / "agg_서울지방_지역군x기간_종합.csv")
sj = []
for k, pid in enumerate(PER_IDS):
    d = sj0[sj0.기간 == pid]
    assert len(d) == 6, pid
    rows = []
    for _, r in d.iterrows():
        rows.append(dict(g=r["지역군"], n=int(r["단지수_일반"]), sh=rd(num(r["접수비중"]), 5), sp=rd(num(r["공급비중"]), 5),
                         ra=rd(num(r["접수/공급_비중비"]), 3), rm=rd(num(r["경쟁률_중앙"]), 3), q1=rd(num(r["경쟁률_q25"]), 3),
                         q3=rd(num(r["경쟁률_q75"]), 3), nu=int(r["미달단지수"]), ur=rd(num(r["미달단지비율"]), 4),
                         cc=rd(num(r["쏠림지수_군내상위10%단지의_접수비중"]), 4) if r["쏠림_산출가능(단지10이상)"] == "True" else None,
                         ct=int(r["쏠림지수_상위단지수"]) if r["쏠림지수_상위단지수"] else None,
                         ns=int(r["단지수_가점유효"]), sm=rd(num(r["최저가점_중앙"]), 2), s1=rd(num(r["최저가점_q25"]), 2),
                         s3=rd(num(r["최저가점_q75"]), 2), lo=r["표본적음_지역군(단지<30)"] == "True"))
    order = ["서울", "수도권(경기·인천)", "지방 광역시", "그 외 지방", "지방(비수도권)", "서울 제외 전부"]
    rows.sort(key=lambda z: order.index(z["g"]))
    sj.append(rows)
for k in range(11):
    seoul_n = sum(rec["n"] for rec, r_ in zip(data[k], reg) if rec and r_["sido"] == "서울")
    assert seoul_n == sj[k][0]["n"], (k, seoul_n, sj[k][0]["n"])
log("서울 vs 지방 표: 서울 일반 단지 수 = 지역 칸(SIDO 서울) 합, 11개 기간 모두 일치")

# 지방(시 단위, 일반 단지 5개 이상) 분포 - 전기간, 분석 CSV에서 재계산
jb0 = R(AN / "agg_서울지방_지방시단위분포.csv")
jb0 = jb0[(jb0.단위 == "시 단위") & jb0.지역군.isin(["지방 광역시", "그 외 지방"]) & (jb0.단지수_일반.astype(int) >= 5)]
jb = {"n": int(len(jb0))}
for key, col in [("rm", "경쟁률_중앙"), ("ra", "접수/공급_비중비")]:
    v = jb0[col].astype(float)
    jb[key] = [round(float(z), 3) for z in [v.min(), v.quantile(.25), v.median(), v.quantile(.75), v.max()]]
assert jb["n"] == 80 and abs(jb["rm"][2] - 1.21) < 0.01, jb
log("지방(비수도권) 시 단위, 일반 단지 5개 이상:", jb)

sens = R(AN / "agg_서울지방_민감도.csv")
v5 = sens[sens.변형.str.startswith("V5")].set_index("지역군")
g3 = dict(n3=int(v5.loc["서울 강남3구", "단지수_일반"]), r3=round(float(v5.loc["서울 강남3구", "접수/공급_비중비"]), 2),
          nr=int(v5.loc["서울", "단지수_일반"]), rr=round(float(v5.loc["서울", "접수/공급_비중비"]), 2))
log("강남3구 분리(전기간):", g3)

# ---------- 유형별(전국) ----------
tp = R(AN / "agg_내유형별_과거경쟁률범위.csv")
tp = tp[tp.단위 == "전국"]
types = {}
for per, lab in [("전기간", "전기간"), ("최근(2024~2026)", "최근")]:
    rows = []
    for t in ["신혼부부", "생애최초", "다자녀", "노부모부양", "신생아", "청년", "기관추천", "이전기관"]:
        r = tp[(tp.유형 == t) & (tp.기간 == per)].iloc[0]
        rows.append(dict(t=t, n=int(r["n"]), md=rd(num(r["중앙"]), 3), q1=rd(num(r["q25"]), 3), q3=rd(num(r["q75"]), 3),
                         mn=rd(num(r["min"]), 3), mx=rd(num(r["max"]), 3), ur=rd(num(r["미달단지비율"]), 4), fg=r["표본"]))
    types[lab] = rows
# 4-D 표(전기간)와 대조
t4 = R(AN / "agg_특별공급_유형별_전기간.csv").set_index("유형")
for r in types["전기간"]:
    assert int(t4.loc[r["t"], "n"]) == r["n"] and abs(float(t4.loc[r["t"], "중앙"]) - r["md"]) < 1e-3
log("유형별 표(전국, 전기간) = agg_특별공급_유형별_전기간.csv와 일치")

# ---------- 숫자(각주용) ----------
ck = R(AN / "agg_보완_가점유효x미달.csv").set_index(["지역군", "구분"])
nums = dict(
    ndoc=PT[0]["n"], nunk=PT[0]["nUnk"], req=int(PT[0]["req"]), sup=int(PT[0]["sup"]),
    gAll=round(float(ck.loc[("전국", "전체"), "가점유효율"]) * 100, 1), gUnder=round(float(ck.loc[("전국", "미달"), "가점유효율"]) * 100, 1),
    nIncheon=data[0][bidx["인천 전체"]]["n"],
)
yc = [(rec, k) for k in range(1, 8) for rec in data[k] if rec and rec["n"] > 0]
nums["yearCells"] = len(yc)
nums["yearLow"] = sum(1 for rec, _ in yc if rec["fg"] == 2)
pc = [(rec, k) for k in range(8, 11) for rec in data[k] if rec and rec["n"] > 0]
nums["p3Cells"] = len(pc)
nums["p3Low"] = sum(1 for rec, _ in pc if rec["fg"] == 2)
nums["low0"] = sum(1 for rec in data[0] if rec and rec["n"] > 0 and rec["fg"] == 2)
nums["n0"] = sum(1 for rec in data[0] if rec and rec["n"] > 0)
log("각주 숫자:", nums)
miss = R(BD / "미매칭_목록.csv")
miss = miss[miss.방향.str.startswith("경계->우리")]
nodata = []
for _, r in miss.iterrows():
    nodata.append(reg[bidx[r["경계_key"]]]["name"])
assert len(nodata) == 20
# 경계 220칸 중 전기간 값이 없는 칸 = 미매칭 20 + (일반 단지 0인 가점·특공만 지역)
none0 = [r["name"] for r, rec in zip(reg, data[0]) if rec is None]
assert sorted(none0) == sorted(nodata), set(none0) ^ set(nodata)
log("값 없는 칸(전기간 집계에 행이 없음) = 경계->우리 미매칭 20곳과 같은 집합")

src_txt = (BD / "출처표시.txt").read_text(encoding="utf-8")

D = dict(periods=[dict(id=p["id"], short=PER_SHORT[i], n=p["n"], nUnk=p["nUnk"], d0=p["d0"], d1=p["d1"]) for i, p in enumerate(PT)],
         reg=[dict(name=r["name"], sido=r["sido"], kind=r["kind"]) for r in reg], paths=paths, views=views, dokdo=list(DOK),
         data=data, sido=dict(names=SIDO_ORDER, data={str(k): v for k, v in sido_data.items()}),
         score=score, sj=sj, jb=jb, g3=g3, types=types, nums=nums)

# ---------- 재현 대조: 단지 사본에서 칸별로 다시 센 값 vs 심은 값 ----------
chk_bad = 0
chk_n = 0
gd = dj.copy()
gd["미달"] = gd.미달_최종 == "True"
for k, pid in enumerate(PER_IDS):
    s = sel(pid)
    s = s[s.지역시 != "지역 확인 안 됨"]
    gk = {key: x for key, x in s.groupby("지역시")}
    sc = dj[(dj.가점유효_01 == "True") & (dj.지역시 != "지역 확인 안 됨")]
    sc = sc[sc.연도.isin(PAIR.get(pid, [pid]) if pid != "전기간" else YEARS)]
    sg = {key: x for key, x in sc.groupby("지역시")}
    for key, x in gk.items():
        i = bidx[o2b[key]]
        rec = data[k][i]
        chk_n += 1
        ok = rec is not None and rec["n"] == len(x)
        ok = ok and abs(rec["sh"] - x.req1.sum() / PT[k]["req"]) < 1e-6 and abs(rec["sp"] - x.sup.sum() / PT[k]["sup"]) < 1e-6
        ok = ok and abs(rec["rm"] - float(np.median(x.rate1))) < 1e-3
        ok = ok and rec["nu"] == int((x.미달_최종 == "True").sum())
        y = sg.get(key)
        if y is not None and len(y):
            v = y.가점01_최저.astype(float)
            ok = ok and rec["ns"] == len(y) and abs(rec["sm"] - float(np.median(v))) < 0.01
        if not ok:
            chk_bad += 1
            log("대조 불일치:", pid, key, rec)
log(f"칸별 재계산 대조(일반 단지 수·접수/공급 비중·경쟁률 중앙값·미달 단지 수·가점 단지 수·최저가점 중앙값): {chk_n}칸 중 불일치 {chk_bad}")
assert chk_bad == 0

# ---------- HTML ----------
tpl = (HERE / "template.html").read_text(encoding="utf-8")


def fmt(x, d=1):
    return f"{x:,.{d}f}"


nd_lis = "·".join(nodata)
sc_e = score[0]["reg"][bidx[o2b["서울 서초구"]]]
notes = f"""
<h3>지도를 읽는 법</h3>
<ul>
<li><b>지역 단위.</b> 시 단위다. 수원·성남·안양·안산·고양·용인·청주·천안·전주·포항·창원·부천·화성은 구를 합쳐 한 칸으로 그렸다. 서울과 광역시는 자치구·군 단위다. 인천은 개편 전후의 구 이름이 섞여 있어 구로 나누지 않고 '인천 전체' 한 칸으로 합쳤다. 그래서 인천 칸은 다른 광역시의 구보다 크게 보이고, 일반 단지가 {nums['nIncheon']}개로 많아 인천 안의 지역 차이는 이 지도에서 보이지 않는다.</li>
<li><b>광주·전남.</b> 경계 자료가 '전남광주통합특별시' 하나로 되어 있어 광주 5개 구와 전남 시·군이 한 시도로 그려진다. 이 지도에서는 이름을 광주·전남으로 나누어 부른다.</li>
<li><b>접수와 경쟁률.</b> 접수는 일반공급 1순위 접수 건수이고 사람 수가 아닐 수 있다. 단지 경쟁률은 1순위 접수 합 ÷ 공급 세대 합이며, 지역 값은 단지 경쟁률의 중앙값이다. 평균은 쓰지 않았다.</li>
<li><b>접수·공급 비중.</b> 그 기간 전국 일반 단지의 접수 합·공급 합 중 지역의 몫이다. 전기간 분모는 접수 {nums['req']:,}건, 공급 {nums['sup']:,}세대(단지 {nums['ndoc']:,}개)다. 시·군·구가 확인되지 않은 단지 {nums['nunk']}개는 분모에는 들어 있고 지도 칸에는 없다.</li>
<li><b>쏠림 지수.</b> 지역 안에서 접수 상위 10% 단지가 차지한 접수 비중이다. 단지가 10개 이상인 지역만 계산하며, 전기간 값이 있는 {nums['n0']}곳 중 {sum(1 for rec in data[0] if rec and 'cc' in rec)}곳이다. 전국 쏠림 지수는 69.1%(상위 254단지)이다.</li>
<li><b>미달.</b> 1·2순위 접수 합이 공급 세대보다 적은 단지를 미달로 센다. 경쟁률 칸의 '(△N)'·'-'는 미달로 보이지만 의미를 확정하지 못했다.</li>
<li><b>순열 기준선.</b> 전기간 접수/공급 비중비를 지역 이름표를 단지 사이에서 무작위로 섞은 값(2.5~97.5%)과 견주었다. 단지 5개 이상 129곳 중 기준선 위 17곳, 아래 22곳, 범위 안 90곳이다. 유의성 검정이 아니다.</li>
<li><b>표본.</b> 일반 단지가 1~2개인 칸은 빗금, 3~4개는 툴팁에 '표본 주의'로 적었다. 연도별 지도는 값이 있는 {nums['yearCells']}칸 중 {nums['yearLow']}칸({nums['yearLow']/nums['yearCells']*100:.0f}%)이 표본 적음이라 대부분 빗금이다. 2020~21·2022~23·2024~26 묶음은 {nums['p3Cells']}칸 중 {nums['p3Low']}칸({nums['p3Low']/nums['p3Cells']*100:.0f}%)이다. 전기간은 {nums['n0']}칸 중 {nums['low0']}칸이다.</li>
<li><b>단지 기준과 주택형 기준.</b> '내 점수 이하인 과거 단지의 비율'에서 단지의 최저 당첨가점은 그 단지 주택형 중 가장 낮은 값이다. 그래서 같은 점수에서 주택형 기준 비율보다 높게 나오는 낙관 쪽 기준이다. 서초구는 70점에서 단지 기준 {sc_e['c'][60]/sc_e['n']*100:.1f}%({sc_e['c'][60]}/{sc_e['n']}), 주택형 기준 {sc_e['h'][60]/sc_e['hn']*100:.1f}%({sc_e['h'][60]}/{sc_e['hn']}), 50점에서 {sc_e['c'][40]/sc_e['n']*100:.1f}% 대 {sc_e['h'][40]/sc_e['hn']*100:.1f}%이다. 지도 칸의 '최저 당첨가점 중앙값'도 단지별 최저(주택형 중 가장 낮은 값)의 중앙값이다. 툴팁에는 두 기준을 함께 적었다.</li>
<li><b>점수.</b> 가점제·해당지역 거주 기준이다. 추첨제 물량은 점수와 무관하다. 최저 당첨가점이 기록된 단지만 들어가며, 일반 단지 중 {nums['gAll']}%만 기록이 있고 미달 단지는 {nums['gUnder']}%뿐이다. 미달이 많은 지역일수록 점수 칸이 비어 있고(회색 점선), 낮은 점수로 붙은 단지가 기록에서 빠져 '내 점수 이하' 비율이 낮게 나올 수 있다. 가점 단지 수가 일반 단지 수보다 많은 지역은 일반 경쟁률 자료에 없는 민간사전청약 가점 단지(전국 33개)가 들어 있을 수 있다. 같은 점수라도 주택형·거주 구분에 따라 최저 당첨가점이 달라서, '내 점수 이하인 과거 단지의 비율'은 기록이 있는 단지 안의 분포일 뿐 당첨 확률이 아니다. 전기간과 최근(2024~2026)의 비율 차이에는 서울 단지 비중 증가와 가점이 기록되는 단지 집합의 변화가 섞여 있어, 전반적으로 어려워졌다는 뜻으로 읽지 않는다.</li>
<li><b>서울과 지방.</b> 서울에 접수가 몰린 것을 수요 집중으로 단정하지 않는다. 분양가·분양가상한제 같은 규제·입지·공급 시기의 차이가 함께 작용했을 수 있고, 이 자료로는 가려내지 못했다. 서울의 군 안 쏠림 지수가 지방보다 낮은 것도 서울이 고르게 퍼졌다는 뜻이 아니다. 전기간 서울에서 강남·서초·송파 {g3['n3']}단지의 비중비는 {g3['r3']}이고 나머지 서울 {g3['nr']}단지는 {g3['rr']}였다.</li>
<li><b>구간과 기준값.</b> 범례의 구간 경계와 내 점수 강조 기준(30%·절반·70%)은 읽기 쉽게 정한 값이며 통계적 근거는 없다.</li>
<li><b>유형별 표.</b> 특별공급 유형별 과거 단지 경쟁률(신청 건수 ÷ 공급 세대)의 분포이다. 개인 예측이나 당첨 확률이 아니고, 점수·가구 조건·소득은 반영하지 않았다. 신청 건수는 사람 수가 아닐 수 있다.</li>
</ul>
<h3>자료 범위와 한계</h3>
<ul>
<li>청약홈 APT 일반공급 경쟁률·당첨가점·특별공급 신청현황(2026-12-14 수집)과 분양정보에서 지역·공고일을 가져왔다. 공고일은 {PT[0]['d0']}~{PT[0]['d1']}이고, 2026년은 11월 말까지라 부분 연도다.</li>
<li>분양정보 APT 2,979단지 중 경쟁률 자료가 있는 {nums['ndoc']:,}단지(85.0%)만 쓴다. 나머지가 빠진 이유와 신혼희망타운 105단지가 빠진 이유는 확인하지 못했다.</li>
<li>2023년 1월(4단지)과 2024년 3월(3단지)은 공고 단지가 눈에 띄게 적다. 원자료의 문제인지 실제 공급이 적었는지 확인하지 못했다.</li>
<li>접수가 극단적으로 큰 단지 3곳(서초 1, 세종 2)은 확인 후보로 두고 빼지 않았다. 빼고 다시 계산해도 서울과 지방 비교의 방향은 바뀌지 않았다.</li>
<li>회색 점선 칸은 값이 없는 칸이다. 경계에는 있으나 공고 자료가 없는 20곳({nd_lis})은 이유를 확인하지 못했다. 그 밖에 해당 기간·지표에서 값이 없는 칸도 같은 모양으로 그렸다.</li>
<li>경계는 2026-10-01 기준이고 모양을 단순화했다. 공고는 2026-12까지 있어 그 사이의 행정구역 개편은 반영되지 않았을 수 있으며 확인하지 못했다. 경계 이름·코드는 공식 행정표준코드와 대조하지 않았다.</li>
<li>독도와 1㎢ 미만의 섬은 경계에서 빠졌다. 독도는 위치만 속이 빈 점(○)으로 표시했다. 영암·해남 사이(약 54.9㎢), 수영·해운대 사이(약 1.9㎢), 영도·중구 사이(약 0.04㎢)는 흰 구멍으로 보인다. 수역인지 원자료의 틈인지 확인하지 못했고 메우지 않았다.</li>
<li>점수 비율과 쏠림·괴리 값은 모두 과거 단지에서 센 값이며, 이후 공고의 결과를 말해 주지 않는다.</li>
</ul>
"""


def linkify(t):
    t = t.replace("&", "&amp;").replace("<", "&lt;")
    return re.sub(r"(https?://[^\s)）,]+)", r'<a href="\1" target="_blank" rel="noopener">\1</a>', t)


lines = [l for l in src_txt.splitlines() if l.strip()]
body = [l.replace("이 지도 경계(sido_city_boundary.geojson)", "이 지도 경계") for l in lines if not (l.startswith("[") and l.endswith("]"))]
assert not any("geojson" in l for l in body)
src_html = "".join(f"<p>{linkify(l)}</p>" for l in body)

blob = json.dumps(D, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
html = tpl.replace("__DATA__", blob).replace("__NOTES__", notes).replace("__SOURCE__", src_html)
html = html.replace("__NDOC__", f"{nums['ndoc']:,}").replace("__D0__", PT[0]["d0"]).replace("__D1__", PT[0]["d1"])
for tok in ["__DATA__", "__NOTES__", "__SOURCE__", "__NDOC__", "__D0__", "__D1__"]:
    assert tok not in html, tok
idx.write_text(html, encoding="utf-8")
log("index.html", idx.stat().st_size, "B (JSON", len(blob), "B)")

# 검토용 CSV
rows = []
for name, per, rec in emb_rows:
    rows.append(dict(지역=name, 기간=per, **{k: v for k, v in rec.items()}))
pd.DataFrame(rows).rename(columns=dict(n="일반단지수", ns="가점유효단지수", fg="표본플래그_일반(0/1주의/2적음)", fs="표본플래그_가점",
                                      sh="접수비중", sp="공급비중", ra="비중비", rm="경쟁률_중앙", q1="경쟁률_q25", q3="경쟁률_q75",
                                      ur="미달단지비율", nu="미달단지수", sm="최저가점_중앙", s1="최저가점_q25", s3="최저가점_q75",
                                      cc="군내쏠림지수", gp="괴리(순위차)", bl="순열기준선(1위/-1아래/0안)")).to_csv(
    HERE / "검토용_지역값.csv", index=False, encoding="utf-8-sig")
(HERE / "재현대조_로그.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
