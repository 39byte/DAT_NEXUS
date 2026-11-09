# -*- coding: utf-8 -*-
"""
도구: KOPIS 공연명 재검색(21)

단계: 21 (KOPIS API 호출, 키는 환경변수)
각 run_* 함수는 원본 스크립트 코드를 그대로 옮긴 것이다(경로만 common/paths.py 기준: 산출은 NEXUS_OUT 또는 outputs/).
실행: python 정기세션/scripts/pipeline/tools/kopis_name_search.py [단계 ...]   (단계를 빼면 이 파일의 모든 단계를 차례로)
전체 실행은 run_all.py(파일 번호 순서 = 실행 순서).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from common import paths  # noqa: E402,F401

def run_21():
    """원본: scripts/21_kopis_name_search.py (코드 그대로)"""
    # -*- coding: utf-8 -*-
    """
    21_kopis_name_search.py
    NEXUS DETOUR: 시작 시각이 비어 있는 행사를 KOPIS에서 '공연명 키워드'로 다시 찾는다.

    배경
      events_timing.csv(422건) 중 start_time이 빈 행사 42개(89일)는 기존 수집에서
      '올림픽공원 + 공연장 이름' 조건으로 매칭이 안 된 건들이다. 공연장 이름이 KOPIS에 다르게
      등록됐을 가능성이 있어, 공연장 조건 없이 공연명 키워드 + 기간으로만 다시 검색한다.

    동작
      1. events_timing.csv에서 start_time이 빈 행사를 행사명 단위로 묶는다.
      2. 행사마다 키워드(KEYWORDS) 각각으로 KOPIS 공연목록을 검색한다.
         기간: 행사 첫날 −7일 ~ 마지막 날 (공연기간이 겹치는 공연이 나옴)
      3. 후보마다 상세(시설명, 공연시간 안내 dtguidance, 런타임 prfruntime)를 조회한다.
      4. 결과를 행사 하나 끝날 때마다 바로 CSV에 덧붙여 저장한다 (중간에 실패해도 남음).
      자동으로 events_timing.csv를 고치지 않는다. 후보 CSV를 사람이(또는 Claude가) 검토해 반영한다.

    실행 (프로젝트 루트에서, .env에 KOPIS_API_KEY 필요):
        set -a; source .env; set +a
        python 정기세션/scripts/pipeline/tools/kopis_name_search.py
    산출물: 정기세션/outputs/kopis_name_search_candidates.csv
    """
    import io
    import os
    import sys
    import time
    import xml.etree.ElementTree as ET

    import pandas as pd
    import requests

    pass  # (원본: 표준출력 UTF-8 재설정)

    ROOT = paths.ROOT
    TIMING = os.path.join(ROOT, "data", "external", "events_timing.csv")
    OUT = os.path.join(paths.OUT, "kopis_name_search_candidates.csv")

    COLS = ["event_name", "our_venue", "our_dates", "keyword", "mt20id", "prfnm", "prfpdfrom", "prfpdto",
            "fcltynm", "genrenm", "fcltynm_detail", "prfruntime", "dtguidance", "prfcast"]

    LIST_URL ="http://www.kopis.or.kr/openApi/restful/pblprfr"
    DETAIL_URL = "http://www.kopis.or.kr/openApi/restful/pblprfr/{}"

    # 행사명 → KOPIS 검색 키워드 (공연명 부분일치). KOPIS 대상이 아닌 행사(스포츠·정당 행사 등)는 빈 리스트.
    KEYWORDS = {
        "스트릿 맨 파이터 ON THE STAGE 서울": ["스트릿 맨 파이터", "스맨파"],
        "DPR LIVE 콘서트": ["DPR"],
        "우리은행 WON THE STAGE": ["WON THE STAGE", "원 더 스테이지"],
        "세븐틴 2023 CARAT LAND": ["CARAT LAND", "세븐틴", "SEVENTEEN"],
        "2023 서울마라톤 10km 출발": [],
        "EXO 2023 FANMEETING EXO'CLOCK": ["EXO", "엑소"],
        "서울재즈페스티벌 2023": ["서울재즈", "Seoul Jazz"],
        "제32회 롯데면세점 패밀리 콘서트": ["패밀리 콘서트", "롯데면세점"],
        "Stray Kids 3RD FANMEETING PILOT": ["PILOT", "Stray Kids", "스트레이 키즈"],
        "몬스타엑스 팬콘 몬엑 프렌즈": ["몬스타엑스", "MONSTA X", "MONBEBE"],
        "이채연 콘서트": ["이채연"],
        "원신 2023 여름축제": ["원신"],
        "2023 K-Global Heart Dream Awards": ["Heart Dream", "하트드림"],
        "샘 스미스 Gloria the tour": ["샘 스미스", "Sam Smith", "GLORIA"],
        "그랜드 민트 페스티벌 2023": ["그랜드 민트", "Grand Mint"],
        "조용필과 위대한 탄생 2023 연말투어": ["조용필"],
        "엔하이픈 FATE PLUS 앙콜": ["ENHYPEN", "엔하이픈", "FATE PLUS"],
        "Stray Kids SKZ'S MAGIC SCHOOL": ["MAGIC SCHOOL", "Stray Kids", "스트레이 키즈"],
        "2024 LCK Spring 결승진출전·결승전": ["LCK"],
        "2024 LOVESOME": ["LOVESOME", "러브썸"],
        "서울재즈페스티벌 2024 (돔 스테이지)": ["서울재즈", "Seoul Jazz"],
        "서울재즈페스티벌 2024": ["서울재즈", "Seoul Jazz"],
        "더불어민주당 제1차 정기전국당원대회": [],
        "그랜드 민트 페스티벌 2024 (1주차)": ["그랜드 민트", "Grand Mint"],
        "그랜드 민트 페스티벌 2024 (2주차)": ["그랜드 민트", "Grand Mint"],
        "서울재즈페스티벌 2025": ["서울재즈", "Seoul Jazz"],
        "2025 코리아 메모리얼 뮤직 페스타": ["메모리얼"],
        "MyK FESTA 2025": ["MyK", "마이케이"],
        "박창근 장르 on Shadow": ["박창근"],
        "LiVE is Smile Always~15~ in Seoul": ["LiVE is Smile", "Smile Always", "LiSA"],
        "ITZY 5th Fan Meeting": ["ITZY", "있지"],
        "코다라인 내한공연": ["코다라인", "Kodaline"],
        "쏜애플 콘서트 나의 세기": ["쏜애플", "THORNAPPLE"],
        "live ICON 9: ONEWE X Dragon Pony": ["live ICON", "ONEWE", "원위"],
        "Super Junior Super Show 10": ["SUPER SHOW", "슈퍼주니어", "SUPER JUNIOR"],
        "현역가왕3 페스티벌": ["현역가왕"],
        "박지현 콘서트 쇼맨쉽 시즌2 앵콜": ["박지현", "쇼맨쉽"],
        "전유진 2nd Fan Concert": ["전유진"],
        "아이유 Fan Meet-Up (Bye Summer)": ["아이유", "IU", "Bye Summer"],
        "2025 IFSC 스포츠클라이밍 세계선수권": [],
        "그랜드 민트 페스티벌 2025": ["그랜드 민트", "Grand Mint"],
        "LEE JUN YOUNG ENCORE FANMEETING": ["LEE JUN YOUNG", "이준영"],
    }


    def get(url, params, tries=4):
        """HTTP 400/5xx·타임아웃이면 점점 길게 쉬고 다시 시도. 끝내 실패하면 None."""
        for k in range(tries):
            try:
                r = requests.get(url, params=params, timeout=20)
                if r.status_code == 200:
                    return ET.fromstring(r.content)
                print(f"    HTTP {r.status_code} (시도 {k + 1}/{tries})")
            except Exception as e:  # noqa: BLE001
                print(f"    오류 {e!r} (시도 {k + 1}/{tries})")
            time.sleep(2 * (k + 1))
        return None


    def search(key, kw, stdate, eddate):
        rows = []
        for cpage in range(1, 6):
            root = get(LIST_URL, {"service": key, "stdate": stdate, "eddate": eddate,
                                  "cpage": cpage, "rows": 100, "shprfnm": kw})
            if root is None:
                break
            dbs = root.findall("db")
            for db in dbs:
                rows.append({t: db.findtext(t) for t in
                             ["mt20id", "prfnm", "prfpdfrom", "prfpdto", "fcltynm", "genrenm"]})
            if len(dbs) < 100:
                break
            time.sleep(0.3)
        return rows


    def detail(key, prfid):
        root = get(DETAIL_URL.format(prfid), {"service": key})
        db = None if root is None else root.find("db")
        if db is None:
            return {}
        return {"fcltynm_detail": db.findtext("fcltynm"), "prfruntime": db.findtext("prfruntime"),
                "dtguidance": db.findtext("dtguidance"), "prfcast": db.findtext("prfcast")}


    def main():
        key = os.environ.get("KOPIS_API_KEY", "").strip()
        if not key:
            sys.exit("KOPIS_API_KEY가 없습니다. 프로젝트 루트에서 `set -a; source .env; set +a` 후 실행하세요.")

        t = pd.read_csv(TIMING, encoding="utf-8-sig")
        miss = t[t["start_time"].isna()]
        events = (miss.groupby("event_name")
                      .agg(venue=("venue", "first"), first=("date", "min"), last=("date", "max"),
                           dates=("date", lambda s: ",".join(sorted(s))))
                      .reset_index().sort_values("first"))

        done = set()
        if os.path.exists(OUT):
            done = set(pd.read_csv(OUT, encoding="utf-8-sig")["event_name"].unique())
            print(f"이미 처리한 행사 {len(done)}개는 건너뜀")

        for ev in events.itertuples():
            if ev.event_name in done:
                continue
            kws = KEYWORDS.get(ev.event_name)
            if kws is None:
                print(f"[키워드 없음] {ev.event_name} — KEYWORDS에 추가 필요")
                continue
            stdate = (pd.Timestamp(ev.first) - pd.Timedelta(days=7)).strftime("%Y%m%d")
            eddate = pd.Timestamp(ev.last).strftime("%Y%m%d")
            print(f"\n[{ev.first}] {ev.event_name} ({ev.venue}) 키워드 {kws}")

            found = {}
            for kw in kws:
                for r in search(key, kw, stdate, eddate):
                    found.setdefault(r["mt20id"], dict(r, keyword=kw))
                time.sleep(0.3)

            out_rows = []
            for prfid, r in found.items():
                d = detail(key, prfid)
                time.sleep(0.3)
                out_rows.append({"event_name": ev.event_name, "our_venue": ev.venue, "our_dates": ev.dates,
                                 **r, **d})
                print(f"  후보 {prfid} | {r['prfnm']} | {r['prfpdfrom']}~{r['prfpdto']} | {r['fcltynm']} | "
                      f"{d.get('dtguidance', '')}")
            if not out_rows:
                out_rows = [{"event_name": ev.event_name, "our_venue": ev.venue, "our_dates": ev.dates,
                             "mt20id": "", "prfnm": "(후보 없음)" if kws else "(KOPIS 대상 아님)"}]
                print("  후보 없음" if kws else "  KOPIS 대상 아님 (웹 검색으로 보완)")

            pd.DataFrame(out_rows).reindex(columns=COLS).to_csv(
                OUT, mode="a", index=False, encoding="utf-8-sig", header=not os.path.exists(OUT))

        print(f"\n저장: {OUT}")
    main()


STEPS = {"21": run_21}


if __name__ == "__main__":
    for k in (sys.argv[1:] or list(STEPS)):
        print(f"\n########## tools/kopis_name_search.py : {k} ##########", flush=True)
        STEPS[k]()
