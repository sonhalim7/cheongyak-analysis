# 청약홈 경쟁률 및 특별공급 신청현황 OpenAPI 전체 수집 (data.go.kr 15098905, 수집일 2026-12-14)

폴더: collect/extra_data/special_supply_api/

## 파일
- data_2026-12-14_<오퍼레이션>.csv 8개: API 응답 JSON의 data 배열을 가공 없이 CSV로 옮김(UTF-8 BOM, 값은 전부 원문 문자열. 숫자 변환·쉼표 제거·센티넬 치환 없음). 열 순서는 API 응답 순서가 아니라 알파벳 순으로 온 그대로.
- fetch_cmpet.py: 수집(키는 환경변수 ODCLOUD_SERVICE_KEY에서만 읽음, 출력·저장 안 함[원문·URL인코딩 형태 모두 마스킹], 429/5xx/네트워크 오류/JSON 파싱 실패 재시도, totalCount 대조, 중간 페이지가 비면 비정상 종료하고 부분 CSV는 저장 안 함). analyze_cmpet.py: 아래 표 재현(읽기 전용).
- 읽을 때: pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)

## 수집·중복·매칭 표
| 오퍼레이션 | totalCount | 받은 행 | 완전중복 | 키 중복 | 단지 수(관리번호+공고번호) | 우리 잔여CSV 주택관리번호 매칭 |
| --- | --- | --- | --- | --- | --- | --- |
| getAPTLttotPblancCmpet (APT 경쟁률) | 56,694 | 56,694 | 0 | 0 (관리번호, 공고, MODEL_NO, HOUSE_TY, 순위, 거주구분) | 2,531 | 0 / 1,422 |
| getUrbtyOfctlLttotPblancCmpet (오피스텔 등) | 2,854 | 2,854 | 0 | 0 (키에 RESIDNT_PRIOR_AT 필요. 없으면 1,452행이 중복처럼 보임) | 639 | 0 |
| getPblPvtRentLttotPblancCmpet (공공지원 민간임대) | 4,184 | 4,184 | 0 | 0 (공급유형코드 포함) | 195 | 0 |
| getCancResplLttotPblancCmpet (취소후재공급) | 470 | 470 | 0 | 0 | 260 | 0 |
| getRemndrLttotPblancCmpet (잔여세대) | 4,448 | 4,448 | 0 | 0 (관리번호, 공고, 주택형, 공고유형코드) | 1,516 | 1,422 / 1,422 (100%) |
| getAptLttotPblancScore (APT 당첨가점) | 30,697 | 30,697 | 0 | 0 | 2,807 | 0 |
| getOPTLttotPblancCmpet (임의공급) | 2,269 | 2,269 | 0 | 0 | 719 | 0 |
| getAPTSpsplyReqstStus (APT 특별공급 신청현황) | 12,738 | 12,738 | 0 | 0 (관리번호, 공고, 주택형) | 2,331 | 0 |

모든 오퍼레이션에서 받은 행 = totalCount. 주택관리번호와 공고번호는 이 데이터에서 값이 1:1로 보임(단지 수 = 고유 주택관리번호 수).

## 잔여세대 CSV 매칭 (한국부동산원_청약홈_APT 잔여세대 경쟁률_20260818.csv, 4,205행 x 7열, cp949, 수정 시각 2026-12-14 09:27로 수집 작업 이전)
- getRemndrLttotPblancCmpet만 해당 CSV와 같은 대상이다. 주택관리번호 고유 1,422개가 전부 API에 있다(100%). (관리번호, 공고번호) 쌍도 1,422/1,422.
- 행 단위(주택관리번호+공고번호+주택형) 병합: CSV 4,205행이 모두 매칭, 병합 후에도 4,205행(다대일 증식 없음).
- API가 더 많다: 4,448행 vs 4,205행(+243행), 단지 1,516 vs 1,422(+94). 우리 CSV는 2026-08-18 기준 파일이고 API는 2026-12-14 수집이라 그 사이 증가분으로 보이나 확인 못 함. 아래 '값 불일치' 2행 때문에 단순 증가분 설명은 불완전하다(같은 키의 값이 갱신된 행이 있음).
- 값 불일치(직접 재계산): 키 4개(주택관리번호, 공고번호, 주택형, 공고유형[사전_사후구분 = REMNDR_HSHLD_PBLANC_TYCD])로 병합하면 4,205행 모두 매칭(validate 1:1, 미매칭 0). 공급세대수는 4,205행 모두 같다. 그러나:
  - 경쟁률이 다른 행 189행. 이 중 187행은 API `1,172.00` vs 루트 `1172.00` 같은 쉼표 서식 차이뿐(쉼표 제거하면 같음).
  - 접수건수가 다른 행 2행(경쟁률 불일치 189행에 포함): 주택관리번호 2026910218의 084.5396A는 루트 접수 0·경쟁률 `(△2)`, API 접수 113·경쟁률 56.50. 084.8949B는 루트 접수 0·`(△1)`, API 접수 35·경쟁률 35.00. 서식 차이가 아니라 실제 값이 다르다.
  - API가 갱신된 스냅샷이므로 루트 CSV와 API 값을 섞어 쓰지 말고 한쪽으로 통일할 것.
- 나머지 7개 오퍼레이션은 잔여세대 CSV와 주택관리번호가 0개 겹침(분양 종류가 달라서로 보이나, 해당 CSV가 일반 APT 경쟁률과도 겹치지 않는 이유는 확인 못 함).

## 센티넬(문자열 그대로 들어 있음)
- 경쟁률 열에 `(△N)` 형식: 미달(공급보다 접수가 적음) 표기로 보이며 N이 무엇인지(부족 세대수로 추정)는 설명문에서 못 확인. 숫자로 바꾸면 NaN 또는 오류.
  - getAPTLttotPblancCmpet CMPET_RATE 17,814행 (56,694행 중 31.4%), Urbty 956, OPT 343, PblPvtRent 493, Remndr 946.
- 쉼표 포함 숫자 문자열(`2,565.00`): Remndr CMPET_RATE 197행, APT 14, Urbty 18, OPT 2, 취소후재공급 NORMAL_CMPET_RATE 101·NWWDS 34·LFE_FRST 12·MNYCH 7 등. 쉼표를 안 지우면 숫자 변환 시 NaN.
- `-` 문자열: APT CMPET_RATE 26,690행(47.1%), 당첨가점 AVRG/LWET/TOP_SCORE 각 15,890행, PblPvtRent CMPET_RATE 2,720행(SPSPLY_KND_HSHLDCO 0과 같은 수), Remndr 19행(SUPLY_HSHLDCO 0과 같은 수), Urbty 23행. 해당 순위·구분에 공급이 없거나 접수가 없는 칸으로 보이나 정의 문서 없음(추정).
- 진짜 빈칸: APT CMPET_RATE 10행만. 나머지 열은 빈칸 없음.
- 0: APT REQ_CNT 21,285행(37.5%), 당첨가점 3열 각 6,126행(0점은 실제 0점인지 해당 없음인지 구분 불가), 특별공급 신청현황 건수 열은 대부분 0(예: CRSPAREA_YGMN_CNT 12,730/12,738). 접수 0과 해당 유형 없음이 같은 0이라 구분 불가.
- 비교: `-`와 `(△N)`과 0과 쉼표 숫자가 한 열에 섞여 있으므로 평균·합계 전에 열별로 분리 처리 필요.

## 기간·지역 열 유무
- 기간(공고일·접수일·년월) 열: 8개 모두 없음.
- 지역(시도·시군구·주소) 열: 8개 모두 없음. 있는 것은 거주구분 열뿐: RESIDE_SECD/RESIDE_SENM(해당지역 / 기타경기 / 기타지역, APT 경쟁률·당첨가점), RESIDNT_PRIOR_AT/SENM(거주자우선 / 기타 / 전체, Urbty), 특별공급 신청현황의 CRSPAREA/CTPRVN/ETC_AREA 접두 열. 이는 청약 신청자의 거주지 구분이지 단지 소재지가 아님.
- 따라서 시도·월로 집계하려면 주택관리번호로 청약 공고 정보(분양정보) API와 매칭해야 하며 이번에 하지 않음.

## 열 설명 (swagger 정의 B_spec.json 및 응답 값 근거)
- 공통: HOUSE_MANAGE_NO 주택관리번호, PBLANC_NO 공고번호, MODEL_NO 모델번호, HOUSE_TY 주택형(예 084.9916A), SUPLY_HSHLDCO 공급세대수, REQ_CNT 접수건수, CMPET_RATE 경쟁률.
- APT 경쟁률: SUBSCRPT_RANK_CODE 순위(고유값 2개), RESIDE_SECD/SENM 거주구분. 일반공급 기준이고 특별공급 유형 구분 없음.
- 당첨가점: AVRG_SCORE 평균, LWET_SCORE 최저, TOP_SCORE 최고 가점.
- 취소후재공급: NORMAL/MNYCH(다자녀)/NWWDS(신혼)/LFE_FRST(생애최초)/OLD_PARNTS_SUPORT(노부모)/INSTT_RECOMEND(기관추천) 별 _HSHLDCO·_REQ_CNT·_CMPET_RATE.
- 특별공급 신청현황: 유형별 _HSHLDCO(공급세대), 지역구분별 _CNT(신청건수), 기관추천 DCSN(결정)·PREPAR(예비), SUBSCRPT_RESULT_NM(전 행이 '청약접수 종료' 1가지). 열 접두 CRSPAREA/CTPRVN/ETC_AREA 의미(해당지역/기타경기/기타지역)는 swagger 설명 기준이고 OPS(노부모 추정)·NWBB_NWBBSHR는 이름만 있고 설명문 확인 못 함.
- 공공지원 민간임대: SPSPLY_KND_CODE/NM 공급유형(4종), SPSPLY_KND_HSHLDCO 유형별 세대수. 잔여세대: REMNDR_HSHLD_PBLANC_TYCD 공고유형코드(01, 02. 우리 CSV 사전_사후구분 01 4,181·02 24와 같은 코드 체계로 보임, API 01 4,424·02 24).

## 한계
- 기술문서(reb.or.kr)는 열어 보지 못해 열·코드 의미는 swagger와 값 패턴 추정이다.
- 수집 시점 스냅샷이며 totalCount 대조만 했다. 서버가 갱신되는 중이면 페이지 간 불일치가 가능하나 키 중복 0건이라 흔적은 없음.
- 오퍼레이션 간 같은 단지 대조(예: 경쟁률 단지와 특별공급 단지 수 2,531 vs 2,331 차이 원인)는 하지 않음.
- 개발계정 트래픽 40,000회 한도 내에서 이번 수집은 약 120회 호출(perPage 1000).
