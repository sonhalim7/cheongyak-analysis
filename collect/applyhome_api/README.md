# 청약홈 청약 신청·당첨자 정보(odcloud) 수집본

- 수집일 2026-12-14, 기본 주소 https://api.odcloud.kr/api/ApplyhomeStatSvc/v1/ , 명세 spec.json(공개 swagger 사본)
- 스크립트: fetch_applyhome.py (인자로 perPage, 기본 1000). 키는 환경변수 ODCLOUD_SERVICE_KEY에서만 읽고 어디에도 저장하지 않음
- CSV는 API 응답 그대로(가공·결측 채움·행 삭제 없음), UTF-8 BOM. 열 순서는 API가 준 순서(알파벳순)
- 모든 값은 문자열로 받은 그대로이니 읽을 때 지역코드/거주구분코드는 문자열로 읽을 것(예: 02, 05 같은 앞자리 0 보존)

## 공통 필드
| 필드 | 설명 |
| --- | --- |
| STAT_DE | 제공연월(YYYYMM) |
| SUBSCRPT_AREA_CODE | 공급지역코드 |
| SUBSCRPT_AREA_CODE_NM | 공급지역명 |

## API별 필드
### getAPTReqstAreaStat (지역별 신청자) / getAPTReqstAgeStat (연령별 신청자, 지역 필드 없음)
| 필드 | 설명 |
| --- | --- |
| AGE_30 | 30대 이하 신청건수 |
| AGE_40 | 40대 신청건수 |
| AGE_50 | 50대 신청건수 |
| AGE_60 | 60대 이상 신청건수 |

### getAPTPrzwnerAreaStat (지역별 당첨자) / getAPTPrzwnerAgeStat (연령별 당첨자, 지역 필드 없음)
| 필드 | 설명 |
| --- | --- |
| AGE_30 | 30대 이하 당첨건수 |
| AGE_40 | 40대 당첨건수 |
| AGE_50 | 50대 당첨건수 |
| AGE_60 | 60대 이상 당첨건수 |

### getAPTCmpetrtAreaStat (지역별 경쟁률)
| 필드 | 설명 |
| --- | --- |
| SPSPLY_HSHLDCO | 특별공급 공급세대수 |
| SPSPLY_REQ_CNT | 특별공급 접수건수 |
| SPSPLY_CMPET_RATE | 특별공급 경쟁률 |
| SUPLY_HSHLDCO | 일반공급 공급세대수 |
| SUPLY_REQ_CNT | 일반공급 접수건수 |
| SUPLY_CMPET_RATE | 일반공급 경쟁률 |

### getAPTApsPrzwnerStat (지역별 가점제 당첨자)
| 필드 | 설명 |
| --- | --- |
| RESIDE_SECD | 거주구분코드 (01: 해당지역, 02: 기타지역, 03: 기타경기) |
| RESIDE_SECD_NM | 거주구분명 |
| AVRG_SCORE | 가점 평균점수 |
| MED_SCORE | 가점 중위점수 |
| TOP_SCORE | 가점 최고점수 |
| LWET_SCORE | 가점 최저점수 |

## 값 해석 주의(데이터를 고치지 않고 표시만 함)
- getAPTCmpetrtAreaStat의 경쟁률 열(SPSPLY_CMPET_RATE, SUPLY_CMPET_RATE)은 숫자가 아닌 문자열이 섞여 있다. 괄호+△ 표기 `(△25)`, `(△113)`, `(△1,524)` 형태가 649칸(특별공급 465, 일반공급 184)이며, 명세에 설명이 없어 의미는 미달 표기로 보이나 확정 못 함(청약홈 확인 필요).
- 쉼표 포함 값은 36칸(34행; 897행 기준)이다. 35칸은 `(△1,524)`처럼 △ 괄호 안 천단위 쉼표이고, 1칸은 괄호 없는 `1,362.13`(세종 202203 일반공급 SUPLY_CMPET_RATE, 접수 98,073/공급 72세대와 맞는 극단값이므로 오류로 단정하지 말고 '확인 후보'로 표시)이다.
- 따라서 읽는 쪽은 괄호, △, 쉼표를 모두 처리해야 한다. 그대로 숫자 변환하면 NaN이 된다.
- 경쟁률 `0.00`은 특별공급 세대수 0과 함께 나오는 경우가 있어 "공급 없음"과 "경쟁 없음"을 구분할 수 없다.
- 지역별 연령 열의 0은 실제 0건으로 보이나 명세에 설명은 없다. 빈칸·`-` 센티넬은 없었다.

## 구조·키 주의
- 지역별 3개 CSV(ReqstArea, PrzwnerArea, CmpetrtArea)는 월×지역 완전 격자가 아니다. 월별 지역 행 수가 3~16개로 들쭉날쭉하다. 행이 없는 것은 0이 아니라 '자료 없음'일 수 있으니 빈 곳을 0으로 채우지 말 것.
- getAPTApsPrzwnerStat의 행 키는 월(STAT_DE)+지역(SUBSCRPT_AREA_CODE)+거주구분(RESIDE_SECD)이다(이 3개 기준 중복 0건, 월+지역만으로는 297건 중복). 월별 행 수는 4~23.
- 코드 열(SUBSCRPT_AREA_CODE, RESIDE_SECD)과 STAT_DE는 문자열로 읽을 것(pandas는 `dtype=str`, 인코딩 `utf-8-sig`).
