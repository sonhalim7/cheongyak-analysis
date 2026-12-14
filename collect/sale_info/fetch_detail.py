"""청약홈 분양정보 조회 서비스 OpenAPI(data.go.kr 15098547) 10개 오퍼레이션 전체 수집 -> 원본 그대로 CSV(UTF-8 BOM).
키는 환경변수 ODCLOUD_SERVICE_KEY에서만 읽고 출력/저장 안 함. 429/5xx/네트워크 오류만 재시도. 사용: python -I fetch_detail.py [perPage]
같은 날짜의 data_*.csv가 있으면 덮어쓴다(알림 출력). 오퍼레이션별 totalCount/받은 행은 fetch_log_<날짜>.txt에 남긴다."""
import os
import csv, datetime, json, sys, time, urllib.parse
from pathlib import Path
import requests

HERE = Path(__file__).resolve().parent
SPEC = HERE / "spec_37000.json"
BASE = "https://api.odcloud.kr/api"
PER_PAGE = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
DATE = datetime.date.today().isoformat()
LOG = HERE / f"fetch_log_{DATE}.txt"
def log(msg):
    print(msg, flush=True)
    with open(LOG, "a", encoding="utf-8") as f: f.write(msg + "\n")

def read_key():
    k = os.environ.get("ODCLOUD_SERVICE_KEY", "").strip()
    if not k:
        sys.exit("[오류] 환경변수 ODCLOUD_SERVICE_KEY가 없거나 비어 있습니다. 발급받은 인증키를 환경변수로 지정해 주세요.")
    return k
KEY = read_key()
def mask(s): return str(s).replace(KEY, "***").replace(urllib.parse.quote(KEY, safe=""), "***")

def get(path, page):
    for attempt in range(6):
        try:
            r = requests.get(BASE + path, params={"serviceKey": KEY, "page": page, "perPage": PER_PAGE}, timeout=60)
            code = r.status_code
            if code == 200:
                try:
                    j = r.json()
                except ValueError:  # 200인데 JSON이 아니면 일시 오류로 보고 재시도
                    err = f"JSON 아님 {mask(r.text[:100])!r}"
                    print(f"  retry {path} p{page}: {err}", flush=True)
                    time.sleep(2 ** attempt)
                    continue
                if not isinstance(j, dict) or "totalCount" not in j:
                    raise RuntimeError(f"{path} p{page}: totalCount 없음 {mask(str(j)[:200])}")
                return j
            if code != 429 and code < 500:
                raise RuntimeError(f"{path} p{page}: HTTP {code} (재시도 안 함) {mask(r.text[:200])!r}")
            err = f"HTTP {code}"
        except requests.RequestException as e:
            err = mask(type(e).__name__ + ": " + str(e))
        print(f"  retry {path} p{page}: {err}", flush=True)
        time.sleep(2 ** attempt)
    raise RuntimeError(f"{path} p{page} failed")

for path in json.load(open(SPEC, encoding="utf-8"))["paths"]:
    op = path.rsplit("/", 1)[1]
    rows, page, total = [], 1, None
    while True:
        j = get(path, page)
        total, data = j["totalCount"], j.get("data", [])
        rows += data
        if len(rows) >= total:
            break
        if not data:  # totalCount 미달인데 빈 페이지: 부분 CSV를 정상처럼 저장하지 않음
            sys.exit(f"[오류] {op} p{page}: data 비었음, 받은 행 {len(rows)} < totalCount {total}. 저장 안 함")
        page += 1
    if len(rows) != total:
        log(f"  [경고] {op}: 받은 행 {len(rows)} != totalCount {total}")
    cols = list(dict.fromkeys(k for r in rows for k in r))
    out = HERE / f"data_{DATE}_{op}.csv"
    if out.exists():
        log(f"  [알림] 기존 파일 덮어씀: {out.name}")
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader(); w.writerows(rows)
    log(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {op} totalCount={total} 받은행={len(rows)} {'일치' if total == len(rows) else '불일치'} 페이지={page} -> {out.name}")
