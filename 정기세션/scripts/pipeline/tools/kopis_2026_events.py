# -*- coding: utf-8 -*-
"""
2026 확인용 행사 목록 (v7 S6) — KOPIS로 2026-01-01~09-30 올림픽공원 공연과 시작 시각·런타임·가격을 모은다(API 호출, run_all에 없음).

- 목록: pblprfr(shprfnmfct=올림픽공원, 100건씩 쪽 넘김) — 15번과 같은 조건.
- 상세: common/kopis.detail(요청 간격 2초, data/processed/kopis_detail_cache.json 캐시).
- 공연일: 공연 기간 안의 날짜 중 dtguidance(요일별 시각)에 그 요일이 있는 날. 시작 시각은 그날의 마지막 회차, 예정 종료 = 시작 + 런타임.
- 스포츠·비공연 행사는 KOPIS에 없으므로 목록에 없다(한계). 장르가 공연이 아닌 것으로 보이면 표시만 한다.
- **2026 OD는 열지 않는다.** 목록만 만든다.
키: 환경변수 KOPIS_API_KEY (set -a; . ./.env; set +a).
실행 (프로젝트 루트):  set -a; . ./.env; set +a; python 정기세션/scripts/pipeline/tools/kopis_2026_events.py
산출: data/processed/events_2026_holdout.csv, outputs/34_report.md
"""
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import kopis, paths  # noqa: E402

T0 = time.time()
STDATE, EDDATE = "20260101", "20260930"
CACHE = os.path.join(paths.PROC, "kopis_detail_cache.json")
VENUE_MAP = [("KSPO", "KSPO DOME"), ("체조경기장", "KSPO DOME"), ("올림픽홀", "올림픽홀"), ("88잔디", "88잔디마당"),
             ("핸드볼", "SK핸드볼경기장"), ("티켓링크 라이브 아레나", "SK핸드볼경기장"), ("우리금융아트홀", "우리금융아트홀"),
             ("평화의 광장", "평화의광장"), ("평화의광장", "평화의광장")]
GENRE_MAP = {"대중음악": "콘서트", "서양음악(클래식)": "콘서트", "한국음악(국악)": "콘서트", "복합": "기타", "뮤지컬": "기타", "연극": "기타",
             "무용(서양/한국무용)": "기타", "대중무용": "기타", "서커스/마술": "기타"}


def fetch_list():
    rows, page = [], 1
    while True:
        root = kopis.get("pblprfr", stdate=STDATE, eddate=EDDATE, cpage=page, rows=100, shprfnmfct="올림픽공원")
        dbs = root.findall("db")
        if not dbs:
            break
        rows += [{t: (d.findtext(t) or "").strip() for t in ["mt20id", "prfnm", "prfpdfrom", "prfpdto", "fcltynm", "genrenm", "prfstate"]} for d in dbs]
        if len(dbs) < 100:
            break
        page += 1
    return pd.DataFrame(rows).drop_duplicates("mt20id")


def venue_of(name):
    for k, v in VENUE_MAP:
        if k in name:
            return v
    return np.nan


def runtime_min(s):
    h = re.search(r"(\d+)\s*시간", s or "")
    m = re.search(r"(\d+)\s*분", s or "")
    tot = (int(h.group(1)) * 60 if h else 0) + (int(m.group(1)) if m else 0)
    return tot if tot > 0 else np.nan


def main():
    c26 = os.path.join(paths.PROC, "calendar_2026.csv")   # holidays 패키지로 만든 2026 달력(출처는 파일 source 열)
    cal = pd.read_csv(c26 if os.path.exists(c26) else os.path.join(paths.PROC, "calendar.csv"), parse_dates=["date"])
    hol = set(cal.loc[cal["is_holiday"].astype(bool), "date"]) if cal["date"].max() >= pd.Timestamp("2026-01-01") else set()
    lst = fetch_list()
    print(f"목록 {len(lst)}건, 상세 조회(캐시 제외 2초 간격) ...", flush=True)
    rows = []
    for _, r in lst.iterrows():
        d = kopis.detail(r["mt20id"], CACHE)
        days = pd.date_range(pd.to_datetime(r["prfpdfrom"], format="%Y.%m.%d"), pd.to_datetime(r["prfpdto"], format="%Y.%m.%d"))
        days = [x for x in days if pd.Timestamp(STDATE) <= x <= pd.Timestamp(EDDATE)]
        play = []
        for x in days:
            tms = kopis.times_for(d.get("dtguidance", ""), x.date(), x in hol)
            if tms:
                play.append((x, tms[-1]))
        rt = runtime_min(d.get("prfruntime"))
        for i, (x, t_) in enumerate(play):
            hh, mm = map(int, t_.split(":"))
            st = hh + mm / 60
            rows.append({"kopis_id": r["mt20id"], "date": x.date(), "event_name": r["prfnm"], "fcltynm": d.get("fcltynm") or r["fcltynm"],
                         "venue": venue_of(d.get("fcltynm") or r["fcltynm"]), "genrenm": r["genrenm"],
                         "event_type": GENRE_MAP.get(r["genrenm"], "기타"), "start_time": t_, "runtime_min": rt,
                         "scheduled_end": st + rt / 60 if pd.notna(rt) else np.nan, "n_days": len(play), "day_index": i + 1,
                         "pcseguidance": d.get("pcseguidance", ""), "dtguidance": d.get("dtguidance", ""),
                         "비공연_표시": "" if r["genrenm"] else "장르 없음(확인 필요)"})
    ev = pd.DataFrame(rows).sort_values(["date", "venue"])
    ev["시간대_표시"] = np.where(ev["start_time"].str[:2].astype(int) < 17, "낮 공연(17시 전 시작)", "")
    ev.to_csv(os.path.join(paths.PROC, "events_2026_holdout.csv"), index=False, encoding="utf-8-sig")
    big = ev[ev["venue"].notna()]
    lines = [f"# 34번 보고서 — 2026 확인용 행사 목록 (v7 S6)\n",
             f"- 실행: `python 정기세션/scripts/pipeline/tools/kopis_2026_events.py` / 걸린 시간 {time.time() - T0:.0f}초 / 수집일 {pd.Timestamp.now().date()}",
             "- **2026 OD는 열지 않았다.** 목록만 만들었다.\n", "## 한 페이지 요약",
             f"- KOPIS 올림픽공원 공연 {len(lst)}건(2026-01-01~09-30 기간과 겹침) → 공연일 {len(ev)}행, {ev['date'].nunique()}일.",
             f"- 행사 DB 공연장(KSPO DOME·올림픽홀·88잔디마당·SK핸드볼경기장·우리금융아트홀·평화의광장)에 해당: {len(big)}행, {big['date'].nunique()}일. "
             "그 밖(뮤즈라이브 등 소공연장)은 venue 결측으로 두고 S7에서 쓰지 않는다.",
             f"- 공연장별 행사일: " + ", ".join(f"{k} {v}일" for k, v in big.groupby("venue")["date"].nunique().items()),
             f"- 예정 종료 시각이 있는 행: {int(big['scheduled_end'].notna().sum())}/{len(big)}, 가격 문구가 있는 행: {int((big['pcseguidance'] != '').sum())}/{len(big)}.",
             "- 한계: 스포츠·비공연 행사(시상식·기업 행사 등 KOPIS 미등록)는 빠져 있다. 웹 보완은 하지 않았다(지시). "
             "2023~2025 행사 DB는 웹 조사로 만들었으므로 2026 목록과 포착 범위가 다르다.",
             "- 판단 필요: 없음. 다음 단계 S7(2026 최종 확인, 한 번만).\n",
             "## 행사일 목록 (DB 공연장)", "| 날짜 | 공연장 | 행사 | 장르 | 시작 | 예정 종료 | 회차 |", "|---|---|---|---|---|---|---|"]
    for _, r in big.iterrows():
        lines.append(f"| {r['date']} | {r['venue']} | {str(r['event_name'])[:30]} | {r['genrenm']} | {r['start_time']} | "
                     f"{'-' if pd.isna(r['scheduled_end']) else f'{int(r['scheduled_end'])}:{int(round(r['scheduled_end'] % 1 * 60)):02d}'} | {r['day_index']}/{r['n_days']} |")
    lines += ["\n## 지시에 없어 정한 부분",
              "- 공연일은 dtguidance에 그 요일(공휴일이면 HOLIDAY) 시각이 있는 날만 셌고, 여러 회차면 마지막 회차를 썼다(23b와 같은 기준).",
              "- 장르 → 행사 유형: 대중음악·클래식·국악 → 콘서트, 나머지 → 기타. 페스티벌·팬미팅은 KOPIS 장르로 구분되지 않아 콘서트로 들어간다(한계).",
              "- calendar.csv에 2026년이 없으면 공휴일을 반영하지 못한다(HOLIDAY 시각 미적용)." if not hol else "- 공휴일은 data/processed/calendar_2026.csv(python holidays 패키지, 노동절·제헌절 포함)를 썼다."]
    with open(os.path.join(paths.OUT, "34_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    main()
