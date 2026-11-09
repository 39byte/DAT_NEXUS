# -*- coding: utf-8 -*-
"""
KOPIS 공연 상세(가격 pcseguidance 포함) 캐시 채우기 — 10_stage2_prediction.py의 티켓 가격 피처용 (API 호출, run_all에 없음).

대상: data/external/events_timing_filled.csv의 kopis_id 전부. 이미 data/processed/kopis_detail_cache.json에 있으면 건너뛴다.
키: 환경변수 KOPIS_API_KEY (프로젝트 루트 .env를 로드: set -a; . ./.env; set +a). 요청 간격 2초(common/kopis.py).
실행 (프로젝트 루트):  set -a; . ./.env; set +a; python 정기세션/scripts/pipeline/tools/kopis_price_fetch.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import pandas as pd  # noqa: E402

from common import kopis, paths  # noqa: E402

CACHE = os.path.join(paths.PROC, "kopis_detail_cache.json")


def main():
    t = pd.read_csv(os.path.join(paths.DATA, "external", "events_timing_filled.csv"))
    ids = sorted(set(t["kopis_id"].dropna()))
    try:
        have = set(json.load(open(CACHE, encoding="utf-8")))
    except Exception:  # noqa: BLE001
        have = set()
    todo = [i for i in ids if i not in have]
    print(f"KOPIS ID {len(ids)}개, 캐시 {len(ids) - len(todo)}개, 새로 받을 것 {len(todo)}개 (약 {len(todo) * 2 / 60:.0f}분)")
    fail = []
    for n, mid in enumerate(todo, 1):
        try:
            kopis.detail(mid, CACHE)
        except RuntimeError as e:
            fail.append((mid, str(e)))
        if n % 20 == 0:
            print(f"  {n}/{len(todo)}", flush=True)
    print(f"완료. 실패 {len(fail)}건" + (": " + ", ".join(m for m, _ in fail) if fail else ""))


if __name__ == "__main__":
    main()
