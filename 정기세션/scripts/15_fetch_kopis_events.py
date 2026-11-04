# -*- coding: utf-8 -*-
"""
15_fetch_kopis_events.py
NEXUS DETOUR: KOPIS(공연예술통합전산망) Open API 올림픽공원 전수 수집 및 미해결 12일 규명

1. 2023~2025년 올림픽공원 전수 공연 목록 크롤링 (shprfnmfct=올림픽공원)
2. 공연 상세 정보(출연진, 구체적 시설, 런타임, 시각) 조회
3. 미해결 12일(초과승하차 이상치 발생일) 매칭 및 정체 규명
"""
import sys, io, os, argparse, time, requests
import xml.etree.ElementTree as ET
import pandas as pd
from datetime import datetime
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "outputs")
os.makedirs(OUT, exist_ok=True)

# 미해결 12일 목록
UNRESOLVED_DATES = [
    "2023-03-31", "2023-05-05", "2023-09-17",
    "2024-01-08", "2024-04-19", "2024-05-16", "2024-05-25", "2024-05-26",
    "2025-01-17", "2025-02-07", "2025-03-21", "2025-12-14"
]

KOPIS_LIST_URL = "http://www.kopis.or.kr/openApi/restful/pblprfr"
KOPIS_DETAIL_URL = "http://www.kopis.or.kr/openApi/restful/pblprfr/{}"


def fetch_all_olympic_events(api_key, stdate="20230101", eddate="20251231"):
    """
    올림픽공원에서 2023~2025년 열린 공연 목록 전수 수집
    """
    all_events = []
    cpage = 1
    rows = 100

    print(f"[*] 올림픽공원 공연 목록 전수 수집 시작 ({stdate} ~ {eddate})...")
    while True:
        params = {
            "service": api_key,
            "stdate": stdate,
            "eddate": eddate,
            "cpage": cpage,
            "rows": rows,
            "shprfnmfct": "올림픽공원"
        }
        res = requests.get(KOPIS_LIST_URL, params=params, timeout=20)
        if res.status_code != 200:
            print(f"  [오류] API 호출 실패 (HTTP {res.status_code})")
            break

        root = ET.fromstring(res.content)
        dbs = root.findall("db")
        if not dbs:
            break

        for db in dbs:
            ev = {
                "prfid": db.findtext("mt20id"),
                "prfnm": db.findtext("prfnm"),
                "prfpdfrom": db.findtext("prfpdfrom"),
                "prfpdto": db.findtext("prfpdto"),
                "fcltynm": db.findtext("fcltynm"),
                "genrenm": db.findtext("genrenm"),
                "prfstate": db.findtext("prfstate"),
                "openrun": db.findtext("openrun")
            }
            all_events.append(ev)

        print(f"  - 페이지 {cpage}: {len(dbs)}건 수집 완료 (누적 {len(all_events)}건)")
        if len(dbs) < rows:
            break
        cpage += 1
        time.sleep(0.1)

    df = pd.DataFrame(all_events)
    # 날짜 정규화 (YYYY.MM.DD -> YYYY-MM-DD)
    df["start_date"] = pd.to_datetime(df["prfpdfrom"], format="%Y.%m.%d", errors="coerce")
    df["end_date"] = pd.to_datetime(df["prfpdto"], format="%Y.%m.%d", errors="coerce")
    return df


def fetch_event_detail(api_key, prfid):
    """
    공연 상세 조회 (출연진, 세부 시설명, 시각 등)
    """
    url = KOPIS_DETAIL_URL.format(prfid)
    res = requests.get(url, params={"service": api_key}, timeout=15)
    if res.status_code != 200:
        return {}
    root = ET.fromstring(res.content)
    db = root.find("db")
    if db is None:
        return {}
    return {
        "prfcast": db.findtext("prfcast"),
        "fcltynm_detail": db.findtext("fcltynm"),
        "prfruntime": db.findtext("prfruntime"),
        "dtguidance": db.findtext("dtguidance"),
        "pcseguidance": db.findtext("pcseguidance"),
        "mt13id": db.findtext("mt13id")
    }


def main():
    parser = argparse.ArgumentParser(description="KOPIS 올림픽공원 전수 수집기")
    parser.parse_args()

    # KOPIS 인증키는 코드에 두지 않고 환경변수(또는 .env를 로드한 환경)에서만 읽는다
    api_key = os.environ.get("KOPIS_API_KEY", "").strip()
    if not api_key:
        print("KOPIS_API_KEY 환경변수가 없습니다. 발급받은 KOPIS 인증키를 설정한 뒤 다시 실행하세요.\n"
              "  예) export KOPIS_API_KEY=발급받은_키   (또는 프로젝트 루트 .env에 KOPIS_API_KEY=... 를 넣고 로드)")
        sys.exit(1)
    print("=" * 80)
    print("NEXUS DETOUR: KOPIS 올림픽공원 전수 수집 및 미해결 12일 분석")
    print("=" * 80)

    # 1. 올림픽공원 3개년 전수 수집
    df_events = fetch_all_olympic_events(api_key, "20230101", "20251231")
    print(f"\n[1/3] 올림픽공원 2023~2025년 총 공연 건수: {len(df_events)}건")
    
    out_all_path = os.path.join(OUT, "kopis_events_olympic_2023_2025.csv")
    df_events.to_csv(out_all_path, index=False, encoding="utf-8-sig")
    print(f"  - 저장 완료: {out_all_path}")

    # 2. 미해결 12일 매칭
    print("\n[2/3] 미해결 12일 매칭 분석 중...")
    matched_records = []

    for d_str in UNRESOLVED_DATES:
        dt = pd.to_datetime(d_str)
        # 해당 날짜가 start_date <= dt <= end_date 범위에 포함되는 공연 검색
        sub = df_events[(df_events["start_date"] <= dt) & (dt <= df_events["end_date"])]
        
        if len(sub) == 0:
            matched_records.append({
                "unresolved_date": d_str,
                "found": False,
                "prfid": "",
                "prfnm": "(KOPIS 미등록 - 기업행사/팬미팅/비공식대관 추정)",
                "genrenm": "",
                "period": "",
                "detail_venue": "",
                "cast": "",
                "time_guide": ""
            })
        else:
            for _, row in sub.iterrows():
                # 상세 정보 조회
                detail = fetch_event_detail(api_key, row["prfid"])
                time.sleep(0.05)
                matched_records.append({
                    "unresolved_date": d_str,
                    "found": True,
                    "prfid": row["prfid"],
                    "prfnm": row["prfnm"],
                    "genrenm": row["genrenm"],
                    "period": f"{row['prfpdfrom']} ~ {row['prfpdto']}",
                    "detail_venue": detail.get("fcltynm_detail", row["fcltynm"]),
                    "cast": detail.get("prfcast", ""),
                    "time_guide": detail.get("dtguidance", "")
                })

    df_matched = pd.DataFrame(matched_records)
    out_matched = os.path.join(OUT, "kopis_unresolved_matched.csv")
    df_matched.to_csv(out_matched, index=False, encoding="utf-8-sig")

    print("\n[3/3] 미해결 12일 KOPIS 매칭 결과 요약:")
    print("=" * 80)
    found_count = df_matched[df_matched["found"]]["unresolved_date"].nunique()
    print(f"  - 미해결 12일 중 KOPIS 공연 확인 성공: {found_count}일 / 12일")
    print("-" * 80)
    
    for d_str in UNRESOLVED_DATES:
        sub = df_matched[df_matched["unresolved_date"] == d_str]
        first = sub.iloc[0]
        if first["found"]:
            names = ", ".join(sub["prfnm"].tolist())
            venues = ", ".join(sub["detail_venue"].unique().tolist())
            genres = ", ".join(sub["genrenm"].unique().tolist())
            casts = ", ".join([c for c in sub["cast"].unique() if c])
            print(f"[{d_str}] [해결] {names}")
            print(f"    - 시설: {venues} | 장르: {genres} | 출연: {casts[:40]}")
        else:
            print(f"[{d_str}] [미등록] KOPIS 미수록 (기업/학술 대관 또는 비예술 행사)")
    print("=" * 80)
    print(f"상세 결과 파일: {out_matched}")


if __name__ == "__main__":
    main()
