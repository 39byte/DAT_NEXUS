# HANDOFF — NEXUS DETOUR (2026-11-16 기준)

새 세션은 이 파일, `docs/DECISIONS.md`, `정기세션/prompts/express_local_v10_prompt.md`·`express_local_v10b_prompt.md`·`express_local_v10c_prompt.md`(v10 작업 지시, 로컬 전용·git 제외)를 읽고 이어간다. 이전 지시(v2~v9)는 같은 폴더에 있고, 확정 설계는 아래 '확정 설계'와 DECISIONS에 요약돼 있다.

## 3단계(3-1 전파·3-2 혼잡도) 최종 상태 (2026-11-16)
- **입력:** 3단계 평가는 실측 입력(올림픽공원역 5·9호선 퇴장 시간대 관측 초과 승차)으로 했다. 행사일은 개발 2023~2024 평일 54·주말 172일, 새 검증 2025-10~12 평일 11·주말 28일(`정기세션/outputs/35_inputs.csv`).
- **3-1 종결(DECISIONS 33·35행):** U2 개찰구 하차 몫은 고침(평일 H2·T1 공통 ρ 0.65 [0.49, 0.79], 주말 H3·T1 역별 ρ −3.70~36.11). U1 날짜 표본·U3 환승 시간·U4 5↔9 기점 귀속은 자료 한계로 닫음, U5 주말 평소 분포는 바꾸지 않음. 3-2로 넘기는 폭은 `정기세션/outputs/34_uncertainty_for_3_2.csv`(가장 큰 폭: U1 5호선 평일 ΔC 90% 반폭 최댓값 18.3%p).
- **영 예측(행사 효과 0) 대비(`35_presentation_numbers.csv`):** 개발 기간은 평일·주말 모두 세 지표에서 최종 조합이 낫다. 새 검증은 평일 시간별 WAPE만 낫고(WAPE 1.31 대 1.54 차이 없음), 주말은 WAPE 2.26 대 2.68·시간별 WAPE가 낫다. 합 비율은 두 요일 모두 차이 없음.
- **3-2(DECISIONS 22~25행, `24_report.md`):** 2025 휴일 조사일 기준 평균 오차는 휴일 평소값 선택에 따라 메인 21.0%p(등급 일치 62%), 공식 휴일 실측 8.0%p(78%), 평소값 없음 8.5%p(73%). 급행이 더 붐비는 방향은 98.8~100% 맞혔고 차이 크기는 과소(관측 +32.8, 예측 +22.7%p).
- **U2 → 3-2 연동(DECISIONS 34행):** 스위치 `U2_CORRECTION`(기본 off), `python 정기세션/scripts/pipeline/34_stage3_link.py`. 켜도 휴일 평균 오차 21.04→21.08%p로 거의 같다. 기본값은 정해지지 않았다.
- **3-2 남은 항목(실행 여부):**
  - F1 휴일 평소 혼잡도 재선택(2023~24 자료, 사전 규칙): 실행되지 않음(`25_stage3_fix.py`와 `outputs/25_report.md` 없음).
  - F2 급행−일반 차이 크기 과소 원인 점검: 실행되지 않음(같은 근거).
  - F3 2026 검증일 추가: 제외, 실행되지 않음.
  - F4 보고: 실행되지 않음.
- 최종 보고서: `정기세션/reports/NEXUS_3단계_보고_20261116.html`.

## 다음 작업
**PR #2(`feat/stage2-prediction-recommendation` → main) 머지 대기. v10 작업(아래)은 아직 커밋하지 않았다.**

**v10-5(`정기세션/prompts/v10e_prompt.md`) 진행 중(2026-11-12):** Q0 통과, Q1 완료(평일 p 시나리오 {0.60, 0.85}, DECISIONS 26행), **Q2 수집은 첫날 규칙대로 멈춤** — 17:14~17:20에 58건 성공 뒤 서버가 다시 연결에 응답하지 않았고(ConnectTimeout), 10분 쉰 뒤 1시간 안에 다시 막혀 멈췄다. 1바퀴 40묶음 중 2묶음 완료, 남은 호출 약 3,400건. 다시 시작: `python 정기세션/scripts/pipeline/20_arrival_shape.py q2`(캐시 이어 받음, 응답 뒤 5초 쉼; 더 느리게 하려면 `collect(..., gap=)`). Q3(`b3top8` → `b3 b4`)·Q4는 수집 뒤.

**v10 9호선 급행/완행 정밀화 완료(2026-11-12, DECISIONS 21~25행).** 요약 `정기세션/outputs/v10_summary.md`, 비교표 `v10_compare.md`.
- 평소 혼잡도: 9호선·5호선 모두 공식 실측(9호선 922명 = 100%, m 가정 폐기, 5호선 분기 중앙값). 주말 9호선 평소값은 조사일 행사 오염 때문에 weekday_scaled.
- p: 조사일 공식 혼잡도로 **0.60** 추정·채택(이전 가정 0.85). 도착 모양: STCIS 시각 = 승차 시각 확인, B3는 축소판(9일 × 2곳)이라 C30 유지(조건부).
- 추천: 15번 6/12 → **3/12**(주말 강남 방면 '다음 완행'만, 조건부), 13번 4/12 → 4/12(쌍이 바뀜). 바꾼 것은 주로 p.
- **남은 일:** (1) STCIS B2 수집 마저 하기 — 성공 130건 뒤 서버가 연결에 응답하지 않아 멈췄다. 캐시를 이어 받으므로 `python 정기세션/scripts/pipeline/20_arrival_shape.py b2`를 다시 실행하고, 끝나면 `b3 b4` → (메인 모양이 C30이 아니면) 15 → 23. 호출 한도는 명세에 없고 확인 필요(stcis.go.kr 문의). (2) p는 휴일 조사일에서만 추정됐다(평일 2023 참고값 0.85) — 평일 p는 확정 불가. (3) 커밋 여부.

**v9 G0~G4 완료(2026-11-08).** 결과는 DECISIONS 18~20행과 `정기세션/outputs/g1_report.md`~`g4_report.md`. 새 스크립트는 `pipeline/16_diagnose_2026.py`·`17_usable_benchmarks.py`·`18_exit_ratio_checks.py`·`19_express_status.py`(run_all 밖, 각각 단독 실행).
- G2 판정: **'쓸만함' 기준 실패**(시간순 검증 CI가 0 포함, 시간순 B2 대비 기술 점수 2.2%, 등급 일치율 B1과 동률 46.2%). G1 주원인 후보: 관객 수 대체·입력 경로, 행사일 초과 수준 상승, 수용 인원을 넘는 관측일(원인 미확인). G3: 추천 12쌍은 이탈 비율 교체에 불변, 0.073 대 0.024는 일 단위 대 퇴장 구간 차이.
- **남은 판단:** (1) G2 실패 뒤 다음 방향, (2) G3 결과로 메인 이탈 추정을 바꿀지(권고: 바꾸지 않음), (3) 2026-10~12 자료를 받을지(받으면 G2 기준을 그대로 적용, 입력 경로를 고칠지는 열기 전에 정해야 함).
- 깨끗한 시험지 조사: 승하차는 서울 열린데이터광장 '서울시 지하철 호선별 역별 시간대별 승하차 인원 정보'(OA-12252, 매월 5일 전월분 갱신). OD는 프로젝트의 `대중교통_월간통계자료_YYYY.MM월` 묶음이고 TOPIS 자료실 표기는 '제공시기 익월 말일'이지만 이 묶음에 그대로 적용되는지는 미확인(사람 확인 필요, topis@seoul.go.kr). 지금 열지 않았다.

아래는 v8까지의 상태다.

**v8 A~F까지 끝났다.**
- 2단계(메인): **(i) 앙상블 GLM+LightGBM+CatBoost + A1(예상 관객 수)**, 평일·주말 따로 재보정. 트리·앙상블은 GLM과 통계적으로 동점이고 두 검증의 최악 손실 비율이 가장 작아 채택 — 실력 차이 증명 아님. 접기 밖 결정계수 0.30.
- **2025·2026 모두 이미 관찰되어 깨끗한 최종 시험 데이터가 없다.** 2026 사전 고정 평가는 8일(확정 불가), 사후 탐색(사전 확인 아님) 61일은 피복률 41.0%로 크게 과소예측.
- v8 결과: A 관객 수 재정의, B S5 메인 규칙 적용(추천 4/12), C 열차 단위 모의실험(추천 6/12, 모두 조건부), D 2026 사후 탐색, E 내부 메모.
- 남은 판단:
  - README 1단계·2단계 수치: 재검증 결과는 향후 반영 예정.
  - 티켓 수 확보 경로(KOPIS 예매상황판 응답 항목·예매처 약관은 미확인).
- 주요 결과: `outputs/stage2_report.md`(A절·모델 설명), `27_report.md`, `28_report.md`, `35_report.md`(B), `15_report.md`(C), `34_report.md`, `36_report.md`(사전 고정), `36b_report.md`(사후 탐색).
- v7 파일은 S1 시작 뒤 개정됐다. 이전 S5(φ 최소)는 개정 전 판 기준이었고 v8 B에서 바로잡았다.

## 실행 환경 (중요)
- 파이프라인은 `requirements-pipeline.txt`(pandas 3.1, pyarrow 26, numpy 2.5, scikit-learn 1.9, lightgbm 4.7, shap 0.54) 환경에서만 산출이 숫자까지 재현된다.
  - anaconda 기본 python(pandas 2.3, pyarrow 19)은 `panel_all.parquet`(arrow 23)을 못 읽어 stage1에서 멈추고, 산출 CSV 16개가 달라진다.
- **프로젝트 루트의 `.venv/`(git 제외)를 쓴다:** `.venv/bin/python 정기세션/scripts/pipeline/run_all.py`. 없으면 `uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements-pipeline.txt`.
  - 예전 세션 임시 폴더(`/private/tmp/...`)의 가상환경은 2026-11-08 자정에 macOS `/tmp` 정리로 `pyvenv.cfg`가 지워져 anaconda 패키지로 돌아갔다. 임시 폴더 환경은 쓰지 않는다.

## 1·2단계 분석 코드와 재검증 파이프라인의 관계
- **1·2단계 분석 코드:** `정기세션/scripts/01~15_*.py`와 보조 스크립트(extract_paper_figures, generate_*). 재검증·예측·추천은 `scripts/pipeline/`에 있다.
  - 이 코드가 만든 `data/processed/calendar.csv`, `events_all.csv`, `panel_all.parquet` 등을 파이프라인이 입력으로 쓴다.
  - 1·2단계 스크립트의 산출(`daily_excess_5plus9.csv`, `hyperparameter_best_params.json`, `kopis_*`)도 `outputs/`에 있다.
- **재검증 파이프라인:** `정기세션/scripts/pipeline/`
  - 16~40번 스크립트를 실행 순서대로 통합했다. 원본 16~40번은 삭제했고, 이력은 `8bd1b82`·`ec7767b`에 있다.
  - 각 `run_*` 함수는 원본 스크립트 코드를 그대로 옮긴 것이고, 바뀐 것은 경로뿐이다(`common/paths.py`).
  - 통합 전후로 산출 CSV 33개가 숫자까지 같다.
- **1단계 재계산:** `pipeline/stage1_recheck.py`가 09번의 함수를 불러와 다시 계산한다(원래 입력 vs v2 입력).
  - 결과는 `outputs/stage1_report.md`에 있다. 평일 저녁 초과 승차 +5,930 → +6,142명, AUC 0.946 → 0.958.
  - README 1단계 수치는 향후 반영 예정이다.

## 실행 순서 (프로젝트 루트에서)
```
.venv/bin/python 정기세션/scripts/pipeline/run_all.py   # 01 → 09 → stage1_recheck → 10 → 22 → 21 → 11 → 12 → 13 → 15
NEXUS_OUT=정기세션/outputs_pipeline .venv/bin/python 정기세션/scripts/pipeline/run_all.py   # 검증용: 빈 폴더로 전부 재현
.venv/bin/python 정기세션/scripts/pipeline/20_arrival_shape.py b3   # (run_all 밖) 15가 OBS 모양·B3 메인 모양을 쓰려면 15 전에(캐시만 읽음)
.venv/bin/python 정기세션/scripts/pipeline/23_v10_compare.py        # (run_all 밖) v9 대비 비교표
```
- **v10 스위치(기본값 = v10 메인):** `NEXUS_LINE9_SOURCE=official|estimate32`, `NEXUS_LINE9_CAP=922|960`, `NEXUS_LINE9_EVENT_CORR=weekday_scaled|observed|none`,
  `NEXUS_LINE9_YEAR=main|2025|2026`, `NEXUS_LINE9_RULE=dep|avg`, `NEXUS_LINE5_SOURCE=official|estimate32`, `NEXUS_LINE5_AGG=median|mean`,
  `NEXUS_P_EXPRESS=survey|숫자`, `NEXUS_SHAPE_MAIN`(15번 메인 도착 모양 강제). v9 재현: `NEXUS_LINE9_SOURCE=estimate32 NEXUS_LINE9_CAP=960 NEXUS_LINE5_SOURCE=estimate32 NEXUS_P_EXPRESS=0.85`
  → 11·13·15 산출이 v9와 숫자까지 같다(15번은 새 열 '기본 최대 링크'·'최대링크' 제외).
- 15번 견고성 조합(v10): 도착 모양 4(U60·C30·C20·OBS) × p 2(0.60·0.65) × 공식 값 연도 3 × 정원 한계 3 × 수요 분위수 2 = 144개(v9는 m 2개로 108개).
| 파일 | 원본 | 내용 | 주요 입력 |
|---|---|---|---|
| 01_data_fix | 37·25b | sub9 쉼표·날짜 오기 수정 → panel_all_v2, 행사 DB 보정 → events_all_v2·퇴장 구간 | 원자료, events_all, events_corrections |
| 02_od_preprocess | 29 | TOPIS OD → data/processed/od/ | data/external/od |
| 03_exit_window | 22b·23b | 통일 기준선, 퇴장 구간, 지연 모델, λ | 패널, 대조군 |
| 04_headways | 24 | 운행 횟수, 공식 혼잡도, ΔL 범위 | 03, 시각표 |
| 05_od_flows | 30 | 동별 OD 행선지·버스 분담 | 01, 02 |
| 06_transfer | 31 | 역별 OD 환승 이탈, 링크 초과 | 01, 02, 04 |
| 07_normal_load | 32 | 9호선 평상시·총 혼잡도 | 04, 06 |
| 08_corridor | 38·39 | 관심 구간, 이탈 비율 안정화 | 04, 06, 07 |
| 09_express_local | 40 | 급행/완행 분리 | 04, 06, 08 |
| stage1_recheck | 09(읽기 전용) | 1단계 대표 수치 | panel_all(·v2), events_all(·v2) |
| 10_stage2_prediction | 26(v6·v7 S1b·v8 A) | 2단계 총량 분위수 모델 선택(후보 9개, 견고한 선택 규칙), 관객 수 세 버전(A0·A1·A2), 모델 설명, 학습 곡선 | panel_all_v2, events_all_v2, 01·03 산출, KOPIS 캐시, ASOS |
| 11_predict_event | 27(v7 S3) | 예측 파이프라인(관심 구간 링크 × 시간 × 급행/완행 증가분 분포, 위험 등급), 접기 밖 평가, 시간대 분배 보정 | 10 산출(stage2_models.joblib 등), 23b, 31·38·40·32, 시각표 |
| 12_boarding_options | 28(v7 S4) | 대체 승차역·승차 가능성(혼잡 한계 150% 가정), 도보 근사 | 패널, 31·32, 11 산출, 시각표, 위키백과 좌표 |
| 13_route_recommendation | 35(v7 S5·v8 B) | 쾌적 등급 + 15분 규칙 추천(메인), φ 일반화 비용(보조), 견고성 | 11 산출, 32, 시각표, 버스 재차(보조) |
| 14_final_holdout_2026 | 36(v7 S7·v8 D) | 2026 최종 확인(NEXUS_S7_OPEN=1, 이미 실행)·사후 탐색(NEXUS_S7_POSTHOC=1 추가, 36b_*, 이미 실행), run_all 밖 | events_2026_holdout, 2026 동별·역별 OD, 원자료 서울 총량 |
| 15_train_level_sim | v8 C | 열차 단위 모의실험(분 단위 대기열, 급행/완행, 도착 모양 3종), 추천·견고성 | 11 산출, 31·32, 시각표 2023·2026판 |
| tools/ | 21·25·34 | KOPIS 재검색, 행사 DB 점검, 가격 캐시 채우기, 2026 행사 목록(kopis_2026_events) (API 호출, run_all에 없음) | `.env` 키 |
| tools/stcis_quarterod.py | v10 B | STCIS 15분 OD 수집기(캐시 `data/external/stcis_quarterod/`, 2026-10-01 이후 날짜 거부, 키는 `.env` STCIS_API_KEY) | `.env` 키 |
| 20_arrival_shape | v10 B | STCIS 시간 기준(b0p·b0pp), 도착 법정동(b1), 날짜·수집(b2), 도착 모양(b3 → 20_arrival_obs.json), p 간접 신호(b4). API를 써서 run_all 밖, 캐시만 있으면 호출 없음 | STCIS 캐시, TOPIS 동 OD, 25b, stage2_event_days |
| 22_p_from_survey | v10-3 P | 조사일 공식 혼잡도로 급행 선택 p 추정(22_p_result.json) | 9호선 공식 혼잡도, 패널, 25b, 31·38·40 |
| 21_line9_official_congestion | v10 A | 9호선·5호선 공식 혼잡도 읽기·방향·구간 대응·조사일 행사 보정(22의 p 사용, 21_event_correction.csv)·32번 비교 | 공식 혼잡도 xlsx·csv, 시각표, 22 산출 |
| 23_v10_compare | v10 D | v9(outputs_legacy/v9_before_v10) 대 v10, 민감도(outputs/v10_sens/) 비교표 | 11·13·15 산출 |

- 파일 하나를 실행 단계 하나로 보고, 파일마다 따로 프로세스를 띄운다. 23b·25b가 `common.propagation.win_sum`을 바꾸기 때문이다.
- 04는 `data/processed/headways_template_blank.csv`(빈 서식)를 복사한 뒤 채운다. 이 파일은 data/ 안에 있어 git에는 없다. 새 환경에서는 data 묶음과 함께 받는다.
- 출력 폴더:
  - `정기세션/outputs/`: 파이프라인 기본 출력과 1·2단계 산출
  - `outputs_legacy/`: 통합 전 산출 보관(16~23번 산출, `37_before` 등). git 제외, 파이프라인은 읽지 않는다.

## 확정 설계 (요약)
- **규칙:**
  - MAPE 금지, 축약 라벨 금지, 결측을 조용히 채우지 않는다.
  - 결론은 확정 / 조건부 / 확정 불가로 나눈다.
  - 2025는 잠긴 최종 테스트, 2026 동 OD는 36번 전까지 열지 않는다.
  - API 키는 `.env`에서만 읽고 화면·파일에 쓰지 않는다.
- **기준선:** 같은 요일(평일 공휴일은 일요일 집단), 비행사일, 공휴일 전날 제외, ±140일 중앙값 × 대조군 k. 주말은 ±365일, 그래도 부족하면 주말 통합 × k로 보완한다. 보완한 날은 전파 메인에서 뺀다.
- **방향 비율:** OD 관측값을 쓴다(9호선 강남 0.97, 5호선 방화 평일 0.76·주말 0.79).
- **환승 이탈:** 역별 OD 행사일 추정을 쓴다(시각표 망, 승차 호선 고정, 환승 3분).
- **혼잡도:** 링크별 실제 통과 열차 수 기준으로 계산한다. 정원은 9호선 922명(공식 정의, v10; 이전 960명), 5호선 1,280명이다. 평소 혼잡도는 두 노선 모두 공식 실측(v10, DECISIONS 21~23행). 급행 선택 p = 0.60(v10, 22행).
- **관심 구간(v5 0절):**
  - 예측·추천은 5·9호선 링크로 한정한다. 이탈은 모든 역의 개찰구 하차와 모든 노선 환승을 반영한다.
  - 증가 +3%p 이상인 링크가 기점부터 이어지는 데까지를 관심 구간으로 본다: 9호선 올림픽공원→당산, 5호선 올림픽공원→청구, 마천 방면 올림픽공원→오금.
  - 5↔9 환승은 올림픽공원 기점(조건부: 망 모형상 최대 29%)과 여의도(1.5~2.5%)를 따로 관리한다.
- **데이터 주의:**
  - sub9 원자료는 천 단위 쉼표가 있어 `thousands=","`로 읽는다. 03-21·06-21 하차 날짜 오기는 `common/raw_panel.fix_sub9_dates`로 보정한다.
  - 예전 `panel_all.parquet`은 이 두 오류와 오금 3호선 합산이 있어 1단계 비교에만 쓴다.

## 핵심 수치
- 3단계 첫 구간 증가분:
  - 9호선 강남 방면: 평일 +28%p, 주말 +32%p (급행 +41~57%p, 완행 +10~15%p)
  - 5호선 방화 방면: +17~28%p
- 9호선 평일 22시 총 혼잡도: 평상시 20~31% → 행사일 41~57%
- 1단계(v2): 평일 초과 +6,142명, AUC 0.958, 위약 +22명, 22시 승차 +3,010명/h, 감쇠 한성백제 0.008·둔촌오륜 0.005
- 27번 예시(메인, 0.8 분위수): 평일 KSPO DOME 콘서트 9호선 첫 링크 23시(24시 몫 합산) 급행 +86%p, 22시 급행 +26%p·완행 +9%p, 5호선 첫 링크 22시 +20%p
- 2단계(v6, 일 총량): 목표값 중앙값 6,312명. CV 0.8 분위수 손실 (a) 859, (b) 771, (c) 759명, 22번 시간대별 회귀 2,144명(MAE 2,845명). 2025 테스트 (c) 769 대 (a) 773명, 피복률 70.8%. 이전 결과(README 270.34명)는 누수로 폐기
