"""
data/call_budget_plan.csv 에 정의된 (stationCode, 요일, 시) 조합을 순서대로
SK Open API PUZZLE "진입 역 기준 칸 혼잡도"(stat/car, 경로 파라미터 방식)로 호출해
- data/baseline_congestion_puzzle.csv 에 결과를 append
- data/api_usage_log.csv 에 호출 로그를 append
한다.

2026-10-04 실제 응답으로 검증 완료 (sk_api.py 참고). baseline_congestion_puzzle.csv가
이미 10개 조합(726행)에 대해 존재하므로, 기본값으로는 아직 없는 조합만 호출한다
(--force 로 전체 재호출, --only 로 특정 조합만 지정).

실행:
    python collect_baseline_stats.py
    python collect_baseline_stats.py --only 936,MON,22 P550,MON,22
"""
import argparse
import csv
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sk_api import get_stat_car

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
PLAN_PATH = os.path.join(DATA, "call_budget_plan.csv")
BASELINE_PATH = os.path.join(DATA, "baseline_congestion_puzzle.csv")
LOG_PATH = os.path.join(DATA, "api_usage_log.csv")

ROUTE_NM = {"936": "9호선", "P550": "5호선"}
STATION_NM_FALLBACK = {"936": "올림픽공원역", "P550": "올림픽공원역"}
BASELINE_COLS = ["호선", "역명", "stationCode", "방향", "요일", "시", "분",
                  "칸1", "칸2", "칸3", "칸4", "칸5", "칸6", "칸7", "칸8", "칸9", "칸10", "칸평균"]


def existing_combos():
    if not os.path.exists(BASELINE_PATH):
        return set()
    with open(BASELINE_PATH, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return {(r["stationCode"], r["요일"], str(int(r["시"]))) for r in rows}


def plan_rows():
    with open(PLAN_PATH, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def append_baseline_rows(rows):
    if not rows:
        return
    write_header = not os.path.exists(BASELINE_PATH)
    with open(BASELINE_PATH, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=BASELINE_COLS)
        if write_header:
            w.writeheader()
        w.writerows(rows)


def append_log(station_code, dow, hh, status, result, n_rows, msg=""):
    write_header = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["요청시각", "stationCode", "요일", "시", "http_status", "결과", "저장행수", "메시지"])
        w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), station_code, dow,
                    f"{int(hh):02d}", status, result, n_rows, msg])


def parse_response_to_rows(station_code, payload):
    """실제 확인된 응답 구조(contents.stat[].data[].congestionCar)를
    baseline_congestion_puzzle.csv 스키마로 변환한다."""
    contents = payload.get("contents", {}) or {}
    route_nm = ROUTE_NM.get(station_code, contents.get("subwayLine", ""))
    station_name = contents.get("stationName", STATION_NM_FALLBACK.get(station_code, ""))
    rows = []
    for route in contents.get("stat", []) or []:
        start_nm = route.get("startStationName", "")
        end_nm = route.get("endStationName", "")
        direction = f"{start_nm} → {end_nm}" if start_nm or end_nm else ""
        for d in route.get("data", []) or []:
            cars = d.get("congestionCar", []) or []
            cars10 = list(cars) + [None] * (10 - len(cars))
            nums = [c for c in cars if c is not None]
            avg = round(sum(nums) / len(nums), 1) if nums else ""
            row = {
                "호선": route_nm, "역명": station_name, "stationCode": station_code,
                "방향": direction, "요일": d.get("dow", ""), "시": d.get("hh", ""),
                "분": d.get("mm", ""), "칸평균": avg,
            }
            for i in range(1, 11):
                v = cars10[i - 1]
                row[f"칸{i}"] = v if v is not None else ""
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="이미 있는 조합도 다시 호출")
    ap.add_argument("--only", nargs="*", help="예: 936,MON,22  (지정 시 이 조합만)")
    args = ap.parse_args()

    done = set() if args.force else existing_combos()
    targets = plan_rows()
    if args.only:
        wanted = {tuple(x.split(",")) for x in args.only}
        wanted = {(a, b, str(int(c))) for a, b, c in wanted}
        targets = [r for r in targets if (r["stationCode"], r["요일"], str(int(r["시"]))) in wanted]

    if not targets:
        print("호출할 대상이 없습니다 (call_budget_plan.csv 확인).")
        return

    for row in targets:
        code, dow, hh = row["stationCode"], row["요일"], row["시"]
        if (code, dow, str(int(hh))) in done:
            print(f"스킵 (이미 있음): {code} {dow} {hh}시")
            continue
        res = get_stat_car(code, dow, hh)
        try:
            payload = res.json()
        except ValueError:
            payload = {}
        if res.status_code == 200:
            new_rows = parse_response_to_rows(code, payload)
            append_baseline_rows(new_rows)
            append_log(code, dow, hh, res.status_code, "성공", len(new_rows))
            print(f"성공: {code} {dow} {hh}시 → {len(new_rows)}행 저장")
        else:
            append_log(code, dow, hh, res.status_code, "실패", 0, str(payload)[:200])
            print(f"실패: {code} {dow} {hh}시 → HTTP {res.status_code}")


if __name__ == "__main__":
    main()
