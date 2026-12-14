"""8개 CSV 점검(읽기 전용). python -I analyze_cmpet.py"""
import glob, re, pandas as pd
from pathlib import Path
H = Path(__file__).resolve().parent
RC = H.parents[4] / "한국부동산원_청약홈_APT 잔여세대 경쟁률_20260818.csv"
for enc in ("utf-8-sig", "cp949"):
    try: rem = pd.read_csv(RC, encoding=enc, dtype=str, keep_default_na=False); break
    except UnicodeDecodeError: pass
print("잔여CSV", rem.shape, enc, list(rem.columns))
for f in sorted(glob.glob(str(H / "data_*.csv"))):
    op = Path(f).stem.split("_", 2)[2]
    df = pd.read_csv(f, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    print("\n==", op, df.shape); print(list(df.columns))
    keys = [c for c in ("HOUSE_MANAGE_NO","PBLANC_NO","MODEL_NO","HOUSE_TY","SUBSCRPT_RANK_CODE","RESIDE_SECD","SPSPLY_KND_CODE","REMNDR_HSHLD_PBLANC_TYCD") if c in df]
    print("키", keys, "완전중복", df.duplicated().sum(), "키중복행", df.duplicated(keys, keep=False).sum() if keys else None)
    k2=[c for c in ("HOUSE_MANAGE_NO","PBLANC_NO") if c in df]; print("단지(관리번호+공고)수", df[k2].drop_duplicates().shape[0])
    sent = {}
    for c in df.columns:
        s = df[c]
        d = {"빈칸": int((s.str.strip()=="").sum()), "(△N)": int(s.str.fullmatch(r"\(△[\d,.]+\)").sum()),
             "△기타형식": int((s.str.contains("△") & ~s.str.fullmatch(r"\(△[\d,.]+\)")).sum()),
             "쉼표": int(s.str.contains(",").sum()), "0": int((s.str.strip().isin(["0","0.0","0.00"])).sum()),
             "-": int((s.str.strip()=="-").sum()), "고유": s.nunique()}
        sent[c] = {k:v for k,v in d.items() if v and k!="고유"} | {"고유": d["고유"]}
    for c,v in sent.items(): print("  ", c, v)
    reg = [c for c in df.columns if re.search(r"AREA|SIDO|CTPRVN|SIGUN|RESIDE|REGION|ADDR|CNTRY|DE$|YMD|DT$|DATE|YEAR|MT$", c)]
    print("기간·지역 후보열", reg)
    if "HOUSE_MANAGE_NO" in df:
        a = set(df.HOUSE_MANAGE_NO); b = set(rem.get("주택관리번호", []))
        print("잔여CSV 주택관리번호 고유", len(b), "API 고유", len(a), "교집합", len(a&b), "잔여CSV 중 API에 있는 비율 %.1f%%" % (100*len(a&b)/len(b) if b else 0))
