# -*- coding: utf-8 -*-
"""
재검증 파이프라인 전체 실행 (파일 번호 순서 = 실행 순서, 한 파일 = 한 실행 단계, 파일마다 따로 프로세스).
stage1_recheck는 1단계 비교라 09 뒤, 2단계 예측(10)과 끝단 파이프라인(11 = 27번)은 맨 끝에 둔다(10은 01·03, 11은 06~10 산출을 읽는다).
v10: 22(조사일 공식 혼잡도로 p 추정) → 21(9호선·5호선 공식 혼잡도, 조사일 행사 보정은 22의 p 사용)을 11 앞에 둔다.
20(STCIS 도착 모양)은 API를 쓰므로 여기 없다. 15가 OBS 모양·B3 메인 모양을 쓰려면 먼저 20을 실행한다(캐시만 읽으면 호출 없음):
  python 정기세션/scripts/pipeline/20_arrival_shape.py b3

입력: 원자료 data/sub_*.csv·sub9_*.csv, data/external/(시각표·혼잡도·OD·기상), 1·2단계 분석 코드(01~15)가 만든
            data/processed/calendar.csv·events_all.csv·panel_all.parquet(1단계 비교용), 사람이 확인한 events_corrections.csv,
            빈 운행 횟수 서식 data/processed/headways_template_blank.csv. 이전 산출 폴더(outputs/)는 읽지 않는다.
산출: 환경변수 NEXUS_OUT(없으면 정기세션/outputs/). data/processed의 panel_all_v2·events_all_v2·excluded_dates·od/·
      headways_template도 다시 쓴다.
실행 (프로젝트 루트):  python 정기세션/scripts/pipeline/run_all.py
검증용:              NEXUS_OUT=정기세션/outputs_pipeline python 정기세션/scripts/pipeline/run_all.py
"""
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import paths  # noqa: E402

ORDER = ["01_data_fix.py", "02_od_preprocess.py", "03_exit_window.py", "04_headways.py", "05_od_flows.py",
         "06_transfer.py", "07_normal_load.py", "08_corridor.py", "09_express_local.py", "stage1_recheck.py",
         "10_stage2_prediction.py", "22_p_from_survey.py", "21_line9_official_congestion.py", "11_predict_event.py", "12_boarding_options.py", "13_route_recommendation.py", "15_train_level_sim.py"]


def main():
    os.makedirs(paths.FIG, exist_ok=True)
    t0 = time.time()
    for fname in ORDER:
        if fname == "04_headways.py":   # 24번은 빈 서식에서 운행 횟수를 채운다
            shutil.copy2(os.path.join(paths.PROC, "headways_template_blank.csv"), os.path.join(paths.PROC, "headways_template.csv"))
        print(f"\n===== {fname} ({time.time() - t0:.0f}초) =====", flush=True)
        subprocess.run([sys.executable, os.path.join(HERE, fname)], check=True, cwd=os.path.dirname(paths.ROOT))
    print(f"\n완료: {paths.OUT} ({time.time() - t0:.0f}초)")


if __name__ == "__main__":
    main()
