# -*- coding: utf-8 -*-
"""
KOPIS Open API 도우미. 키는 환경변수 KOPIS_API_KEY에서만 읽는다(코드·로그에 남기지 않음).
요청 간격 2초, 차단(HTTP 400 'Request Blocked') 시 60·120·180초 쉬고 재시도. 예외 메시지에는 키가 든 URL이 섞일 수 있어 예외 종류만 남긴다.
"""
import json
import os
import re
import time
import xml.etree.ElementTree as ET

import requests

BASE = "http://www.kopis.or.kr/openApi/restful/"
MIN_INTERVAL = 2.0   # 1초 간격 연속 조회 시 수십 건 뒤 'Request Blocked'(HTTP 400)가 확인됨
BLOCK_WAIT = 60
_last = [0.0]
DAYS = {"월": 0, "화": 1, "수": 2, "목": 3, "금": 4, "토": 5, "일": 6}


def _key():
    k = os.environ.get("KOPIS_API_KEY", "").strip()
    if not k:
        raise SystemExit("KOPIS_API_KEY 환경변수가 없습니다 (프로젝트 루트 .env를 로드하세요: set -a; . ./.env; set +a)")
    return k


def get(path, **params):
    err = ""
    for attempt in range(4):
        wait = MIN_INTERVAL - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        try:
            r = requests.get(BASE + path, params={"service": _key(), **params}, timeout=30)
            if r.status_code == 200:
                return ET.fromstring(r.content)
            err = f"HTTP {r.status_code}" + (" (요청 차단)" if "Blocked" in r.text else "")
            if "Blocked" in r.text:      # 연속 요청 차단 → 길게 쉬고 재시도
                time.sleep(BLOCK_WAIT * (attempt + 1))
                continue
        except Exception as e:  # noqa: BLE001
            err = type(e).__name__
        time.sleep(2)
    raise RuntimeError(f"KOPIS {path} 실패: {err}")


def detail(mid, cache_path):
    """공연 상세(공연장·요일별 시각·런타임). cache_path(JSON)에 저장해 재호출을 줄인다."""
    try:
        cache = json.load(open(cache_path, encoding="utf-8"))
    except Exception:  # noqa: BLE001
        cache = {}
    if mid not in cache:
        d = get(f"pblprfr/{mid}").find("db")
        cache[mid] = {k: (d.findtext(k) or "").strip() for k in
                      ["prfnm", "fcltynm", "prfpdfrom", "prfpdto", "prfruntime", "dtguidance", "pcseguidance", "genrenm"]}
        json.dump(cache, open(cache_path, "w", encoding="utf-8"), ensure_ascii=False)
    return cache[mid]


def times_for(guid, date, is_holiday):
    """dtguidance('화요일 ~ 금요일(19:30), 토요일(14:00,18:00), HOLIDAY(14:00)')에서 그 날짜의 시작 시각 목록."""
    out, hol = {}, None
    for spec, tms in re.findall(r"([^()]+?)\(([^)]*)\)", guid or ""):
        spec = spec.strip(" ,")
        t = [x.strip() for x in tms.split(",") if re.match(r"^\d{1,2}:\d{2}$", x.strip())]
        if spec.upper().startswith("HOL"):
            hol = t
            continue
        m = re.match(r"^(.)요일\s*~\s*(.)요일$", spec)
        if m and m.group(1) in DAYS and m.group(2) in DAYS:
            for dd in range(DAYS[m.group(1)], DAYS[m.group(2)] + 1):
                out[dd] = t
        elif re.match(r"^(.)요일$", spec) and spec[0] in DAYS:
            out[DAYS[spec[0]]] = t
    if is_holiday and hol:
        return hol
    return out.get(date.weekday())
