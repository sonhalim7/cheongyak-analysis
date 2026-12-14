"""청약홈 odcloud API 6개 전체 수집 -> API별 CSV(UTF-8 BOM), 원본 그대로. 키는 환경변수 ODCLOUD_SERVICE_KEY에서만 읽고 출력/저장하지 않는다."""
import os
import csv, datetime, json, sys, time
from pathlib import Path
import requests

HERE = Path(__file__).resolve().parent
BASE = "https://api.odcloud.kr/api/ApplyhomeStatSvc/v1/"
APIS = ["getAPTReqstAreaStat", "getAPTReqstAgeStat", "getAPTPrzwnerAreaStat",
        "getAPTPrzwnerAgeStat", "getAPTCmpetrtAreaStat", "getAPTApsPrzwnerStat"]
PER_PAGE = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
DATE = datetime.date.today().isoformat()  # 같은 날 재실행 시 같은 이름 CSV를 덮어씀

def read_key():
    k = os.environ.get("ODCLOUD_SERVICE_KEY", "").strip()
    if not k:
        sys.exit("[오류] 환경변수 ODCLOUD_SERVICE_KEY가 없거나 비어 있습니다. 발급받은 인증키를 환경변수로 지정해 주세요.")
    return k
KEY = read_key()

def mask(s): return str(s).replace(KEY, "***")

def get(api, page):
    for attempt in range(6):
        try:
            r = requests.get(BASE + api, params={"serviceKey": KEY, "page": page, "perPage": PER_PAGE}, timeout=60)
            code = r.status_code
            if code == 200:
                try:
                    j = r.json()
                except ValueError:
                    raise RuntimeError(f"{api} page {page}: 응답이 JSON이 아닙니다(앞 100자: {mask(r.text[:100])!r})")
                if not isinstance(j, dict) or "totalCount" not in j:
                    raise RuntimeError(f"{api} page {page}: 응답에 totalCount 가 없습니다(앞 200자: {mask(str(j)[:200])})")
                return j
            if code != 429 and code < 500:  # 4xx(429 제외)는 재시도해도 같으므로 즉시 실패
                raise RuntimeError(f"{api} page {page}: HTTP {code} (재시도 안 함) {mask(r.text[:200])!r}")
            err = f"HTTP {code}"
        except requests.RequestException as e:  # 네트워크 오류/타임아웃은 재시도
            err = mask(type(e).__name__ + ": " + str(e))
        print(f"  retry {api} p{page}: {err}", flush=True)
        time.sleep(2 ** attempt)
    raise RuntimeError(f"{api} page {page} failed")

report = []
for api in APIS:
    rows, total, page = [], None, 1
    while True:
        j = get(api, page)
        total = j["totalCount"]
        data = j.get("data", [])
        rows += data
        if not data or len(rows) >= total:
            break
        page += 1
    if len(rows) != total:
        print(f"  [경고] {api}: 받은 행 {len(rows)} != totalCount {total}", flush=True)
    cols = list(dict.fromkeys(k for r in rows for k in r))  # 원본 키 순서, 합집합
    out = HERE / f"data_{DATE}_{api}.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    full = [json.dumps(r, sort_keys=True, ensure_ascii=False) for r in rows]
    report.append((api, total, len(rows), len(full) - len(set(full)), page, out.name))
    print(report[-1], flush=True)
