"""청약홈 경쟁률/특별공급 OpenAPI(15098905) 호출 점검. 키는 환경변수 ODCLOUD_SERVICE_KEY에서만 읽고 출력엔 ***로 마스킹. 사용: python -I probe_cmpet_api.py"""
import os
import sys, requests
from pathlib import Path
def read_key():
    k = os.environ.get("ODCLOUD_SERVICE_KEY", "").strip()
    if not k:
        sys.exit("[오류] 환경변수 ODCLOUD_SERVICE_KEY가 없거나 비어 있습니다. 발급받은 인증키를 환경변수로 지정해 주세요.")
    return k
KEY = read_key()
BASE = "https://api.odcloud.kr/api/ApplyhomeInfoCmpetRtSvc/v1/"
for op in ["getAPTSpsplyReqstStus", "getAPTLttotPblancCmpet", "getCancResplLttotPblancCmpet"]:
    for mode in ("query", "header"):
        kw = {"params": {"page": 1, "perPage": 3, "serviceKey": KEY}} if mode == "query" else \
             {"params": {"page": 1, "perPage": 3}, "headers": {"Authorization": "Infuser " + KEY}}
        r = requests.get(BASE + op, timeout=30, **kw)
        print(op, mode, r.status_code, r.text.replace(KEY, "***")[:300].replace("\n", " "))
