# -*- coding: utf-8 -*-
"""
STCIS(교통카드 빅데이터 통합정보시스템) Open API '15분단위 OD' 수집기 (v10 B).

- URL: https://stcis.go.kr/openapi/quarterod.json?apikey=…&opratDate=YYYYMMDD&stgEmdCd=출발읍면동10자리&arrEmdCd=도착읍면동10자리
- 키는 프로젝트 루트 .env의 STCIS_API_KEY에서만 읽는다. 화면·로그·파일에 키를 쓰지 않는다(로그 URL의 키는 ***).
- 2026-10-01 이후 날짜는 호출하지 않는다(깨끗한 시험지).
- 응답 JSON은 data/external/stcis_quarterod/{날짜}_{출발}_{도착}.json에 캐시하고, 캐시가 있으면 다시 호출하지 않는다.
- 호출 간격 기본 1초(초당 1회), 오류 시 지수 백오프(최대 5회). 키 오류(INVALID_KEY 등)는 즉시 중단.

사용 (프로젝트 루트):
  python 정기세션/scripts/pipeline/tools/stcis_quarterod.py 20240531 1171011100 1171010100     # 한 건(캐시 우선)
다른 스크립트에서:  from tools.stcis_quarterod import fetch;  fetch("20240531", "1171011100", "1171010100")
"""
import json
import os
import sys
import time

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from common import paths  # noqa: E402

URL = "https://stcis.go.kr/openapi/quarterod.json"
CACHE = os.path.join(paths.DATA, "external", "stcis_quarterod")
CUTOFF = "20261001"
INTERVAL = 1.0
LOG = os.path.join(CACHE, "_calls.log")
_last = [0.0]


class StopError(RuntimeError):
    """키 오류 등 계속하면 안 되는 오류."""


def _key():
    env = os.path.join(os.path.dirname(paths.ROOT), ".env")
    k = os.environ.get("STCIS_API_KEY")
    if not k and os.path.exists(env):
        for line in open(env, encoding="utf-8"):
            if line.strip().startswith("STCIS_API_KEY="):
                k = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not k:
        raise StopError("STCIS_API_KEY가 .env에 없다")
    return k


def cache_path(date, stg, arr):
    return os.path.join(CACHE, f"{date}_{stg}_{arr}.json")


def _log(msg):
    os.makedirs(CACHE, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")


def fetch(date, stg, arr, retries=5, interval=INTERVAL):
    """(응답 dict, 캐시 여부). 캐시가 있으면 읽기만 한다."""
    date, stg, arr = str(date), str(stg), str(arr)
    if date >= CUTOFF:
        raise StopError(f"{date}: 2026-10-01 이후 날짜는 호출하지 않는다")
    p = cache_path(date, stg, arr)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f), True
    key = _key()
    params = {"apikey": key, "opratDate": date, "stgEmdCd": stg, "arrEmdCd": arr}
    shown = f"{URL}?apikey=***&opratDate={date}&stgEmdCd={stg}&arrEmdCd={arr}"
    wait = 2.0
    for k in range(retries):
        dt = time.time() - _last[0]
        if dt < interval:
            time.sleep(interval - dt)
        _last[0] = time.time()
        try:
            r = requests.get(URL, params=params, timeout=30)
            status = r.status_code
            try:
                body = r.json()
            except ValueError:
                body = {"_raw_text": r.text[:2000]}
        except requests.RequestException as e:
            _log(f"{shown} 예외 {type(e).__name__}")
            time.sleep(wait)
            wait *= 2
            continue
        txt = json.dumps(body, ensure_ascii=False)
        _log(f"{shown} HTTP {status} {len(txt)}B")
        if key in txt:            # 응답에 키가 섞여 오면 저장하지 않는다
            txt = txt.replace(key, "***")
            body = json.loads(txt)
        up = txt.upper()
        if "INVALID_KEY" in up or "UNREGISTERED" in up or "SERVICE_KEY" in up:
            raise StopError(f"키 오류 응답: {txt[:300]}")
        if status == 200 and "_raw_text" not in body:
            os.makedirs(CACHE, exist_ok=True)
            with open(p, "w", encoding="utf-8") as f:
                json.dump(body, f, ensure_ascii=False)
            return body, False
        if status in (429, 500, 502, 503, 504) or "LIMIT" in up:
            time.sleep(wait)
            wait *= 2
            continue
        return body, False      # 다른 오류는 저장하지 않고 돌려준다(호출자가 판단)
    raise RuntimeError(f"재시도 {retries}회 실패: {shown}")


def area_codes(sgg):
    """STCIS 지역코드 API(areacode.json, sggCd 5자리) → [{emdCd, emdNm}]. data/external/stcis_quarterod/_area_{sgg}.json에 캐시."""
    p = os.path.join(CACHE, f"_area_{sgg}.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    key = _key()
    dt = time.time() - _last[0]
    if dt < INTERVAL:
        time.sleep(INTERVAL - dt)
    _last[0] = time.time()
    r = requests.get("https://stcis.go.kr/openapi/areacode.json", params={"apikey": key, "sdCd": str(sgg)[:2], "sggCd": str(sgg)}, timeout=30)
    _log(f"https://stcis.go.kr/openapi/areacode.json?apikey=***&sdCd={str(sgg)[:2]}&sggCd={sgg} HTTP {r.status_code}")
    body = r.json()
    txt = json.dumps(body, ensure_ascii=False)
    if key in txt:
        body = json.loads(txt.replace(key, "***"))
    if "INVALID_KEY" in txt.upper():
        raise StopError("키 오류(areacode)")
    os.makedirs(CACHE, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(body, f, ensure_ascii=False)
    return body


def calls_today():
    """_calls.log에서 오늘 quarterod 호출 시도 수(성공·실패 모두)."""
    if not os.path.exists(LOG):
        return 0
    today = time.strftime("%Y-%m-%d")
    return sum(1 for ln in open(LOG, encoding="utf-8") if ln.startswith(today) and "quarterod" in ln)


def collect(bundles, progress_path, gap=5.0, daily_cap=9000, label=""):
    """v10-5 Q2 수집. bundles: [(묶음 이름, [(date, stg, arr), ...])]. 캐시가 있으면 호출하지 않는다.
    시간 초과·연결 실패 → 10초, 30초, 60초 뒤 다시. 3번 연속 실패 → 10분 쉬고 이어 감. 쉰 뒤 1시간 안에 다시 막히면 그날 멈춤.
    하루 시도 수가 daily_cap에 닿으면 멈춤. 진행률은 묶음마다 progress_path(CSV)에 한 줄씩. 반환: (상태, 호출 수, 실패 수)."""
    import csv
    new = not os.path.exists(progress_path)
    f = open(progress_path, "a", encoding="utf-8-sig", newline="")
    w = csv.writer(f)
    if new:
        w.writerow(["시각", "바퀴", "완료 묶음", "전체 묶음", "묶음", "이번 실행 호출", "이번 실행 실패", "오늘 시도 누계", "상태"])
    calls = fails = 0
    last_block = None
    status = "완료"
    for bi, (name, reqs) in enumerate(bundles, 1):
        for (d, stg, arr) in reqs:
            if os.path.exists(cache_path(d, stg, arr)):
                continue
            if calls_today() >= daily_cap:
                status = f"하루 상한 {daily_cap}건 도달"
                break
            ok = False
            for attempt, wait in enumerate([0, 10, 30, 60]):
                if wait:
                    time.sleep(wait)
                try:
                    b, _ = fetch(d, stg, arr, retries=1, interval=0)
                    time.sleep(gap)                       # 응답을 받은 뒤 gap초 쉰다(응답이 느려 시작 기준 간격이면 쉬는 틈이 없음)
                    calls += 1
                    if "result" in b or b.get("status") == "NOT_FOUND":
                        ok = True
                        break
                    fails += 1
                    _log(f"응답 이상 {d} {stg} {arr}: {str(b)[:120]}")
                except StopError:
                    raise
                except RuntimeError:
                    calls += 1
                    fails += 1
            if not ok:                                    # 4번 시도(첫 + 3번 재시도) 모두 실패 = 3번 연속 실패
                now = time.time()
                if last_block is not None and now - last_block < 3600:
                    status = "1시간 안에 다시 막힘 — 그날 수집 멈춤"
                    break
                last_block = now
                _log("3번 연속 실패 — 10분 쉼")
                time.sleep(600)
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), label, bi, len(bundles), name, calls, fails, calls_today(), status if status != "완료" else "진행"])
        f.flush()
        print(f"  [{label} {bi}/{len(bundles)}] {name} 호출 {calls} 실패 {fails}", flush=True)
        if status != "완료":
            break
    f.close()
    return status, calls, fails


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(1)
    b, cached = fetch(*sys.argv[1:])
    print(("캐시: " if cached else "호출: ") + json.dumps(b, ensure_ascii=False)[:3000])
