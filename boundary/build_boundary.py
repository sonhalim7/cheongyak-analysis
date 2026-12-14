"""읍면동 GeoJSON -> 시군구 dissolve -> 일반구 13곳 합쳐 '시 단위' -> 검사 -> mapshaper 단순화.

실행: python build_boundary.py   (필요: shapely, node + mapshaper; 환경변수 MAPSHAPER 로 실행 파일 지정 가능)
원본은 읽기만 한다. 결과: 같은 폴더의 sido_city_boundary.geojson, boundary_check_log.txt, 중간 산출물은 임시 폴더.
"""
import json, os, re, shutil, subprocess, sys, tempfile, collections, math
from shapely.geometry import shape, mapping, Polygon, MultiPolygon
from shapely.ops import unary_union
from shapely.strtree import STRtree
from shapely import set_precision

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "raw", "HangJeongDong_ver20261001.geojson")  # 원본 경계 파일은 저장소에 없음(README 참조)
OUT = os.path.join(HERE, "sido_city_boundary.geojson")
LOG = os.path.join(HERE, "boundary_check_log.txt")
MAX_BYTES = 1_500_000
ISLAND_MIN_KM2 = 1.0          # 이보다 작은 '떨어진 섬'은 제거(도시 전체가 사라지지는 않음, 아래서 검증)
PCTS = [30, 25, 20, 15, 12, 10, 8, 6, 5, 4, 3, 2.5, 2, 1.5, 1]  # 큰 값(정밀) 부터 시도, 1.5MB 이하 첫 값 채택
GU_RE = re.compile(r"^(.+시)(.+구)$")
EXPECT_GU = {"수원시": 4, "성남시": 3, "안양시": 2, "부천시": 3, "안산시": 2, "고양시": 3, "용인시": 3,
             "화성시": 4, "청주시": 4, "천안시": 2, "포항시": 2, "창원시": 5, "전주시": 2}

lines = []
def log(*a):
    s = " ".join(str(x) for x in a); print(s); lines.append(s)

def km2(g):  # 위경도 도형 면적의 대략값(한반도 중심 위도 36도 등각 근사). 비교용이며 정밀 면적 아님
    k = 111.32 * math.cos(math.radians(36)) * 110.57
    return g.area * k

# 1) 읽기 -> 시군구(sgg) dissolve
d = json.load(open(SRC, encoding="utf-8"))
feats = d["features"]
log(f"[읍면동] 행 {len(feats)}, 무효 도형 {sum(not shape(f['geometry']).is_valid for f in feats)}")
by_sgg = collections.defaultdict(list); meta = {}
for f in feats:
    p = f["properties"]
    by_sgg[p["sgg"]].append(shape(f["geometry"]))
    meta[p["sgg"]] = (p["sido"], p["sidonm"], p["sggnm"])
sgg_geom = {k: unary_union(v) for k, v in by_sgg.items()}
log(f"[시군구 단위] {len(sgg_geom)}개 (sgg 5자리 코드 기준), 시도 {len({m[0] for m in meta.values()})}개")

# 2) 일반구 -> 시 단위 (정규식 + 기대 구 개수 assert)
groups = collections.defaultdict(list)   # (시도코드, 시도명, 시이름) -> [sgg]
for sgg, (sc, sn, nm) in sorted(meta.items()):
    m = GU_RE.match(nm)
    groups[(sc, sn, m.group(1) if m else nm)].append(sgg)
merged = {k[2]: len(v) for k, v in groups.items() if len(v) > 1}
assert merged == EXPECT_GU, merged
assert all(len(v) == 1 for k, v in groups.items() if k[2] not in EXPECT_GU)
log(f"[일반구 합침] {len(merged)}개 시, 합쳐진 시군구 {sum(merged.values())}개 -> {len(merged)}개: {merged}")

# 2-1) 인천은 구·군을 모두 합쳐 '인천광역시' 한 칸
INCHEON_N = 11   # 파일의 인천 시군구 수(서해·검단·영종·제물포 포함), 달라지면 assert로 멈춘다
inc = [k for k in groups if k[1] == "인천광역시"]
assert len(inc) == INCHEON_N, len(inc)
inc_sgg = sorted(s for k in inc for s in groups.pop(k))
groups[(inc[0][0], "인천광역시", "인천광역시")] = inc_sgg
log(f"[인천 통합] 시군구 {len(inc_sgg)}개 -> 1개('인천광역시', 코드 28000): {inc_sgg}")

city = []   # dict(sido_cd, sido, city, code, geom, members)
for (sc, sn, nm), sg in groups.items():
    g = unary_union([sgg_geom[s] for s in sg])
    city.append(dict(sido_cd=sc, sido=sn, city=nm, code="28000" if nm == "인천광역시" else (sg[0][:4] + "0" if len(sg) > 1 else sg[0]),
                     members=sg, geom=g))
assert len({(c["sido"], c["city"]) for c in city}) == len(city)
assert len({c["code"] for c in city}) == len(city)
log(f"[시 단위] {len(city)}개 (일반구 합친 뒤, 인천은 1칸, 구 없는 시·군·자치구는 그대로), 시도 {len({c['sido'] for c in city})}개")

# 3) 합친 뒤 검사 (단순화 전, 원본 정밀도)
def check(label, items):
    geoms = [c["geom"] for c in items]
    log(f"--- 검사: {label} ({len(geoms)}개)")
    log(f"무효 {sum(not g.is_valid for g in geoms)}, 빈 도형 {sum(g.is_empty for g in geoms)}")
    tree = STRtree(geoms); ov = []; near = []
    for i, g in enumerate(geoms):
        for j in tree.query(g.buffer(1e-4)):   # 약 10m 이내 이웃
            if j <= i: continue
            h = geoms[j]
            if g.intersects(h):
                a = g.intersection(h).area
                if a > 0: ov.append((items[i]["city"], items[j]["city"], round(km2(g.intersection(h)) * 1e6, 3)))
            else:
                dist = g.distance(h)   # STRtree는 외곽 상자만 비교하므로 실제 거리로 다시 거른다
                if dist <= 1e-4: near.append((items[i]["city"], items[j]["city"], round(dist * 1e5 * 1.11, 2)))
    log(f"겹침(면적>0) 쌍 {len(ov)}; 상위: {sorted(ov, key=lambda x: -x[2])[:5]} (면적 m2)")
    log(f"떨어져 있으나 10m 이내인 이웃 쌍(틈 후보) {len(near)}; 예: {near[:5]}")
    u = unary_union(geoms)
    polys = list(u.geoms) if hasattr(u, "geoms") else [u]
    holes = [Polygon(r) for p in polys for r in p.interiors]
    log(f"전체 합집합의 구멍(이웃 사이 틈/내부 빈 곳) {len(holes)}개; 면적 m2 상위: "
        f"{sorted(round(km2(h) * 1e6) for h in holes)[-5:]}")
    for h in sorted(holes, key=lambda x: -x.area)[:12]:
        nb = sorted({it["city"] for it, gg in zip(items, geoms) if gg.distance(h) < 1e-5})
        log(f"   구멍 {km2(h) * 1e6:,.2f} m2 중심({h.centroid.x:.4f},{h.centroid.y:.4f}) 맞닿은 시: {nb}")
    own = sum(len(p.interiors) for g in geoms for p in (g.geoms if hasattr(g, 'geoms') else [g]))
    log(f"개별 도시 도형 안 구멍 {own}개(합집합 구멍과 같은 것이 포함될 수 있음)")
    return ov, near, holes

ov0, near0, holes0 = check("단순화 전, 시 단위 (읍면동 dissolve 직후)", city)
tot_emd = sum(shape(f["geometry"]).area for f in feats); tot_city = sum(c["geom"].area for c in city)
log(f"면적 보존(읍면동 합 vs 시 단위 합, 각도 단위 면적): 비 {tot_city / tot_emd:.10f}")
# 구 사이 틈: 합친 13개 시에서 구멍이 생겼는지
for c in city:
    g = c["geom"]; n = sum(len(p.interiors) for p in (g.geoms if hasattr(g, 'geoms') else [g]))
    if c["city"] in EXPECT_GU and n: log(f"  {c['city']} 안 구멍 {n}개")

# 4) 중간 GeoJSON(속성만 붙여 전체 정밀도) -> mapshaper 단순화
SIDO_SHORT = {"서울특별시": "서울", "부산광역시": "부산", "대구광역시": "대구", "인천광역시": "인천", "대전광역시": "대전",
              "울산광역시": "울산", "세종특별자치시": "세종", "경기도": "경기", "강원특별자치도": "강원",
              "충청북도": "충북", "충청남도": "충남", "전북특별자치도": "전북", "경상북도": "경북",
              "경상남도": "경남", "제주특별자치도": "제주", "전남광주통합특별시": "전남광주통합"}
assert {c["sido"] for c in city} == set(SIDO_SHORT)
def props(c):
    key = "인천 전체" if c["city"] == "인천광역시" else f"{SIDO_SHORT[c['sido']]} {c['city']}"
    return {"sido": c["sido"], "city": c["city"], "code": c["code"], "key": key}

work = tempfile.mkdtemp(prefix="bnd_")
full = os.path.join(work, "city_full.geojson")
json.dump({"type": "FeatureCollection", "features": [
    {"type": "Feature", "properties": props(c), "geometry": mapping(c["geom"])} for c in city]},
    open(full, "w", encoding="utf-8"), ensure_ascii=False)
log(f"[중간] 전체 정밀도 시 단위 GeoJSON {os.path.getsize(full):,} B (임시 폴더, 산출물 아님)")

ms = os.environ.get("MAPSHAPER") or shutil.which("mapshaper")
cmd0 = [ms] if ms else [shutil.which("npx") or "npx", "--yes", "mapshaper"]
def run(pct, out):
    r = subprocess.run(cmd0 + [full, "-filter-islands", f"min-area={ISLAND_MIN_KM2}km2",
                               "-simplify", f"{pct}%", "weighted", "keep-shapes",
                               "-o", out, "format=geojson", "precision=0.0001"],
                       capture_output=True, text=True, encoding="utf-8", shell=(os.name == "nt"))
    if r.returncode: raise SystemExit(r.stderr)
chosen = None
for pct in PCTS:
    tmp = os.path.join(work, f"s_{pct}.geojson"); run(pct, tmp); sz = os.path.getsize(tmp)
    log(f"[단순화 시도] 유지 {pct}% -> {sz:,} B")
    if sz <= MAX_BYTES: chosen = (pct, tmp, sz); break
assert chosen, "1.5MB 이하가 안 나옴"
pct, tmp, sz = chosen
shutil.copyfile(tmp, OUT)
log(f"[채택] 유지 {pct}%(weighted Visvalingam, keep-shapes, 섬 {ISLAND_MIN_KM2}km2 미만 제거, 좌표 소수 4자리) -> {OUT} {sz:,} B")

# 5) 단순화 결과 검증
res = json.load(open(OUT, encoding="utf-8"))["features"]
log(f"[결과] 도형 {len(res)}개, 시도 {len({f['properties']['sido'] for f in res})}개")
assert len(res) == len(city) and {f['properties']['code'] for f in res} == {c['code'] for c in city}
rc = [dict(city=f["properties"]["city"], geom=shape(f["geometry"])) for f in res]
byname = {(f["properties"]["sido"], f["properties"]["city"]): shape(f["geometry"]) for f in res}
orig = {(c["sido"], c["city"]): c["geom"] for c in city}
ov1, near1, holes1 = check("단순화 후(최종 파일)", rc)
rows = []
for k, o in orig.items():
    s = byname[k]
    if not s.is_valid: s = s.buffer(0)
    rows.append((k[1], km2(o), km2(s), km2(o.symmetric_difference(s))))
ratio = sorted(((r[3] / r[1]), r[0]) for r in rows)
med = ratio[len(ratio) // 2][0]
log(f"형태 왜곡(원본 대비 대칭차 면적/원본 면적, 도시별): 중앙값 {med:.4f}, 최대 {ratio[-1][0]:.4f} ({ratio[-1][1]}), "
    f"상위5 {[(n, round(v, 4)) for v, n in ratio[-5:]]}")
tot_o = sum(r[1] for r in rows); tot_s = sum(r[2] for r in rows)
log(f"전체 면적(근사 km2) 원본 {tot_o:,.1f} -> 최종 {tot_s:,.1f} (섬 제거·단순화 포함, 비 {tot_s / tot_o:.5f})")
nv = lambda g: sum(len(p.exterior.coords) + sum(len(r.coords) for r in p.interiors) for p in (g.geoms if hasattr(g, 'geoms') else [g]))
log(f"꼭짓점 수: 원본(시 단위) {sum(nv(c['geom']) for c in city):,} -> 최종 {sum(nv(shape(f['geometry'])) for f in res):,}")
parts_o = sum(len(g.geoms) if hasattr(g, 'geoms') else 1 for g in orig.values())
parts_s = sum(len(shape(f['geometry']).geoms) if hasattr(shape(f['geometry']), 'geoms') else 1 for f in res)
log(f"조각(폴리곤) 수: 원본 {parts_o} -> 최종 {parts_s}")
for nm in ["제주시", "서귀포시", "울릉군", "옹진군", "신안군", "완도군"]:
    for k in orig:
        if k[1] == nm:
            log(f"  {k[1]}: 조각 {len(orig[k].geoms)} -> {len(byname[k].geoms) if hasattr(byname[k], 'geoms') else 1}, "
                f"면적 {km2(orig[k]):.1f} -> {km2(byname[k]):.1f} km2")
open(LOG, "w", encoding="utf-8").write("\n".join(lines) + "\n")
shutil.rmtree(work, ignore_errors=True)
