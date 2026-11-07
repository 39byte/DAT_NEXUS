# -*- coding: utf-8 -*-
"""
도구: 행사 DB 점검(25)

단계: 25 (KOPIS API 호출, 키는 환경변수)
각 run_* 함수는 원본 스크립트 코드를 그대로 옮긴 것이다(경로만 common/paths.py 기준: 산출은 NEXUS_OUT 또는 outputs/).
실행: python 정기세션/scripts/pipeline/tools/event_db_check.py [단계 ...]   (단계를 빼면 이 파일의 모든 단계를 차례로)
전체 실행은 run_all.py(파일 번호 순서 = 실행 순서).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from common import paths  # noqa: E402,F401

def run_25():
    """원본: scripts/25_event_db_check.py (코드 그대로)"""
    # -*- coding: utf-8 -*-
    """
    25_event_db_check.py — 행사 DB 누락·날짜 오류 점검 (사람 확인 전 단계, [정지] 지점)

    1. 비행사일 중 올림픽공원(5+9) 저녁(18시~24시 버킷) 총 초과 승차가 같은 비교 집단(요일, 평일 공휴일은 일요일) 비행사일 분포의
       99 백분위를 넘는 날 (기존 '미해결 12일' 포함 여부 표시)
    2. 23b 날짜 오류 후보 7일과 각 인접일(±2일)
    3. 각 날짜의 KOPIS 올림픽공원 공연 후보 (outputs/kopis_events_olympic_2023_2025.csv + 상세 조회로 공연장·그 요일 공연 시각 확인)
    4. 판정 후보: 누락 행사 / 날짜 오류 / 원인 불명 (규칙은 보고서에 명시). 사람 확인 결과는 data/processed/events_corrections.csv로 받는다.

    기준선: 메인(통일 × k, 분석용 ±140일), 패널은 9호선 자정 이후를 24시로 고친 원자료 패널(23b).
    실행 (프로젝트 루트, .env 로드 후):  set -a; . ./.env; set +a; python 정기세션/scripts/pipeline/tools/event_db_check.py
    """
    import os
    import sys
    import time
    import warnings

    import numpy as np
    import pandas as pd

    T0 = time.time()
    ROOT = paths.ROOT
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from common import kopis  # noqa: E402
    from common.baselines import holiday_eves  # noqa: E402
    from common.control import control_series  # noqa: E402
    from common import propagation as cprop  # noqa: E402

    OUT, PROC = cprop.OUT, cprop.PROC
    EVENING = [18, 19, 20, 21, 22, 23, 24]
    PCTL = 99
    UNRESOLVED = ["2023-03-31", "2023-05-05", "2023-09-17", "2024-01-08", "2024-04-19", "2024-05-16", "2024-05-25", "2024-05-26",
                  "2025-01-17", "2025-02-07", "2025-03-21", "2025-12-14"]   # 15번 스크립트의 '미해결 12일'
    DATE_ERR = ["2023-12-08", "2023-12-22", "2024-04-21", "2024-09-14", "2025-06-06", "2025-06-20", "2025-09-25"]   # 23b
    MAJOR_HALLS = ("KSPO", "체조", "88잔디", "잔디마당")
    DOW = "월화수목금토일"
    GENERIC = {"콘서트", "concert", "앙콜", "앵콜", "encore", "파이널", "final", "서울", "seoul", "in", "live", "라이브", "tour", "투어",
               "world", "월드", "the", "fan", "팬", "festival", "페스티벌", "전국투어", "2023", "2024", "2025", "단독", "공연"}


    def tokens(name):
        import re as _re
        out = []
        for t in _re.split(r"[\s\[\]\(\):,\-–—·/&]+", str(name).lower()):
            t = _re.sub(r"[^0-9a-z가-힣]", "", t)
            if len(t) >= 2 and t not in GENERIC:
                out.append(t)
        return out


    def same_event(db_names, kopis_name):
        hay = "".join(tokens(kopis_name))
        return any(t in hay for n in db_names for t in tokens(n))
    CACHE = os.path.join(PROC, "kopis_detail_cache.json")


    def main():
        warnings.filterwarnings("ignore")
        _, _, cal, ev, event_dates, _ = cprop.load_all()
        panel, _ = cprop.build_panel(True)
        ctrl, _, _ = control_series(cprop.RAW, kind="하차")
        ctrl = ctrl[[h for h in cprop.HOURS if h in ctrl.columns]]
        sub = panel[(panel["역번호"] == "5+9") & (panel["kind"] == "승차")]
        print("[기준선] 5+9 메인 기준선...")
        ex_u, base_u, method = cprop.unified_excess(sub, cal, event_dates, ctrl)
        ex = cprop.unified_k_excess(cprop.wides_of(sub), base_u, method, cal, event_dates, ctrl)[("5+9", "승차")]
        eve = ex[EVENING].sum(axis=1, min_count=len(EVENING))
        c = cal.set_index("date")
        key = c["dow"].astype(int).copy()
        key[(c["is_holiday"].astype(bool)) & (key < 5)] = 6
        hol_eve = holiday_eves(cal).reindex(c.index).fillna(False)
        evs = set(event_dates)
        non = eve[~eve.index.isin(evs) & ~hol_eve.reindex(eve.index).to_numpy()].dropna()
        grp = key.reindex(non.index)
        thr = non.groupby(grp).quantile(PCTL / 100)
        pct = {d: (non[grp == key[d]] < v).mean() * 100 for d, v in eve.dropna().items()}

        # ---- 대상 날짜
        high = [d for d, v in non.items() if v > thr[key[d]]]
        rows = {}
        for d in high:
            rows[d] = {"구분": "고초과 비행사일(99백분위 초과)"}
        for d in pd.to_datetime(UNRESOLVED):
            rows.setdefault(d, {"구분": "미해결 12일"})
            rows[d]["미해결12일"] = True
        for d0 in pd.to_datetime(DATE_ERR):
            for k_ in range(-2, 3):
                d = d0 + pd.Timedelta(days=k_)
                tag = f"날짜오류 후보 {d0.date()}" + ("" if k_ == 0 else f" 인접 {k_:+d}일")
                rows.setdefault(d, {"구분": tag})
                if "날짜오류" not in rows[d]["구분"]:
                    rows[d]["구분"] += f"; {tag}"

        # ---- KOPIS 후보
        kl = pd.read_csv(os.path.join(OUT, "kopis_events_olympic_2023_2025.csv"), parse_dates=["start_date", "end_date"])
        names_by_date = ev.groupby("date").apply(lambda g: " / ".join(f"{a}({b})" for a, b in zip(g["event_name"], g["venue"])))
        out = []
        high_set = set(high)
        db_names_by_date = ev.groupby("date")["event_name"].apply(list)
        print(f"[KOPIS] {len(rows)}개 날짜 후보 상세 조회...")
        for d, info in sorted(rows.items()):
            cand = kl[(kl["start_date"] <= d) & (kl["end_date"] >= d)]
            kc, own_any_day = [], []
            db_names = db_names_by_date.get(d, [])
            near = kl[(kl["end_date"] >= d - pd.Timedelta(days=30)) & (kl["start_date"] <= d + pd.Timedelta(days=30))]
            for mid, pnm in zip(near["prfid"], near["prfnm"]):   # 같은 행사가 ±30일 안에 KOPIS에 있는지 (다른 해 동명 행사 제외)
                if db_names and same_event(db_names, pnm):
                    own_any_day.append(mid)
            for mid in cand["prfid"]:
                dt_ = kopis.detail(mid, CACHE)
                t = kopis.times_for(dt_["dtguidance"], d, bool(c["is_holiday"].get(d, False)))
                if t is None and dt_["dtguidance"]:
                    continue  # 공연 기간에는 들지만 그 요일에는 공연이 없음
                hall = dt_["fcltynm"].replace("올림픽공원", "").strip(" ()")
                hrs = [int(x[:2]) for x in t] if t else []
                kc.append({"name": dt_["prfnm"], "hall": hall, "time": "|".join(t) if t else "시각 미상",
                           "major": any(h in dt_["fcltynm"] for h in MAJOR_HALLS), "evening": bool(hrs) and max(hrs) >= 17,
                           "own": bool(db_names) and same_event(db_names, dt_["prfnm"]), "hrs": hrs})
            adj = []
            for k_ in [-2, -1, 1, 2]:
                dd = d + pd.Timedelta(days=k_)
                if dd in evs:
                    adj.append(f"{k_:+d}일: {names_by_date.get(dd, '')[:50]}")
            is_ev = d in evs
            v = eve.get(d, np.nan)
            p = pct.get(d, np.nan)
            # 판정 규칙 (보고서 '판정 규칙' 절과 같음)
            nb = {k_: eve.get(d + pd.Timedelta(days=k_), np.nan) for k_ in [-1, 1]}
            ev_kc = [x for x in kc if x["evening"]]
            own = [x for x in kc if x["own"]]
            primary_err = "날짜오류 후보" in info["구분"].split(";")[0] and "인접" not in info["구분"].split(";")[0]
            if not is_ev and d in high_set and any(x["major"] for x in ev_kc):
                verdict, why = "누락 행사", "행사 DB에 없는 날 + 저녁 초과 99백분위 초과 + 그 요일 17시 이후 대형 공연장(KSPO DOME·88잔디마당) KOPIS 공연"
            elif not is_ev and d in high_set and ev_kc:
                verdict, why = "누락 행사(중소형 공연장)", "저녁 초과 99백분위 초과 + 그 요일 17시 이후 중소형 공연장 KOPIS 공연"
            elif not is_ev and d in high_set:
                verdict, why = "원인 불명", "저녁 초과 99백분위 초과지만 그 요일 17시 이후 KOPIS 공연 없음 (낮 공연만 있거나 비KOPIS 행사·외부 요인)"
            elif primary_err and own and all(h < 16 for x in own for h in x["hrs"]) and any(x["hrs"] for x in own):
                verdict, why = "날짜 정상(낮 공연)", "KOPIS상 그 날 공연하지만 시작이 16시 전이라 퇴장이 저녁(18~24시) 범위 밖"
            elif primary_err and own and any(h >= 23 for x in own for h in x["hrs"]):
                verdict, why = "날짜 정상(심야 공연)", "KOPIS상 그 날 23시 이후 시작 → 퇴장이 관측 범위(24시 버킷) 밖"
            elif primary_err and own:
                verdict, why = "날짜 정상(KOPIS 일치), 저녁 초과 작음", "KOPIS상 그 날 저녁 공연이 있음. 초과가 작은 원인은 불명"
            elif primary_err and own_any_day:
                verdict, why = "날짜 오류 의심(그 날 공연 없음)", "같은 행사가 ±30일 안에 KOPIS에 있으나 그 날짜·요일에는 공연이 없음 → 공연 없는 날이 DB에 포함됐을 가능성"
            elif primary_err:
                verdict, why = "확인 필요(KOPIS 미등록)", "KOPIS에 같은 행사가 없음(스포츠·페스티벌·기업 행사 등). 인접일 초과와 함께 확인 필요"
            else:
                verdict, why = "-", "참고 행(인접일 등)"
            out.append({"날짜": d.date(), "요일": DOW[d.weekday()], "요일유형": c.loc[d, "daytype"], "구분": info["구분"],
                        "행사DB_행사일": is_ev, "행사DB_행사": names_by_date.get(d, ""), "미해결12일": bool(info.get("미해결12일", False)),
                        "저녁초과_18_24시": v, "같은요일_비행사일_백분위": p, "기준선방법": method.get(d),
                        "전날_저녁초과": nb[-1], "다음날_저녁초과": nb[1], "인접_행사(±2일)": "; ".join(adj),
                        "KOPIS후보": "; ".join(f"{x['name'][:30]}[{x['hall']}, {x['time']}]" for x in kc),
                        "KOPIS_대형공연장": any(x["major"] for x in kc), "99백분위초과": d in high_set, "판정후보": verdict, "판정근거": why})
        df = pd.DataFrame(out)
        df.to_csv(os.path.join(OUT, "25_event_db_check.csv"), index=False, encoding="utf-8-sig")

        # 사람 확인용 초안 (공식 파일은 사람이 만든다)
        def pick(kstr):
            """초안 행사명: 대형 공연장 → 17시 이후 → 첫 후보 순."""
            items = [x.strip() for x in str(kstr).split("; ") if x.strip()]
            def ok(x, f):
                return f(x)
            for f in (lambda x: any(h in x for h in MAJOR_HALLS),
                      lambda x: any(int(t[:2]) >= 17 for t in x.split(", ")[-1].rstrip("]").split("|") if t[:2].isdigit())):
                hit = [x for x in items if ok(x, f)]
                if hit:
                    items = hit
                    break
            x = items[0] if items else ""
            i = x.rfind("[")   # 공연명 안에도 '[서울]' 같은 대괄호가 있어 마지막 대괄호(공연장, 시각)를 기준으로 나눔
            return (x[:i].strip(), x[i + 1:].split(",")[0]) if i >= 0 else (x, "")
        draft = df[df["판정후보"].str.startswith(("누락", "날짜 오류"))].copy()
        draft_rows = [{"date": r["날짜"], "action": "add" if r["판정후보"].startswith("누락") else "move(또는 삭제 — 스키마에 삭제 없음, 확인 필요)",
                       "event_name": pick(r["KOPIS후보"])[0] if r["판정후보"].startswith("누락") else r["행사DB_행사"],
                       "venue": pick(r["KOPIS후보"])[1] if r["판정후보"].startswith("누락") else "", "source": "25번 자동 판정 후보 — 사람 확인 필요"} for _, r in draft.iterrows()]
        pd.DataFrame(draft_rows, columns=["date", "action", "event_name", "venue", "source"]).to_csv(
            os.path.join(PROC, "events_corrections_draft.csv"), index=False, encoding="utf-8-sig")

        # ---- 보고서
        vc = df["판정후보"].value_counts()
        unres = df[df["미해결12일"]]
        lines = [f"# 25번 보고서 — 행사 DB 누락·날짜 오류 점검 [정지: 사람 확인 대기]\n",
                 f"- 실행: `set -a; . ./.env; set +a; python 정기세션/scripts/pipeline/tools/event_db_check.py` / 걸린 시간 {time.time() - T0:.0f}초",
                 "- 기준선: 메인(통일 × k, 분석용 ±140일), 9호선 자정 이후 24시 반영 패널\n",
                 "## 한 페이지 요약",
                 f"- 비행사일 중 저녁 초과가 같은 비교 집단 99 백분위를 넘는 날: **{len(high)}일** (구성상 각 집단의 약 1%).",
                 f"- 판정 후보: " + ", ".join(f"{k} {v}" for k, v in vc.items() if k != "-") + f" (나머지 {int(vc.get('-', 0))}행은 인접일 참고 행).",
                 f"- 기존 '미해결 12일' 중 99 백분위 초과: {int((unres['같은요일_비행사일_백분위'] > PCTL).sum())}/12일, 이미 행사 DB에 있는 날 "
                 f"{int(unres['행사DB_행사일'].sum())}일.",
                 "- **판단 필요:** 아래 표의 '누락 행사'·'날짜 오류' 후보를 확인해 `data/processed/events_corrections.csv`(date, action: add/move/none, "
                 "event_name, venue, source)를 만들어 주세요. 자동 판정으로 만든 초안은 `events_corrections_draft.csv`에 있습니다.\n",
                 "## 판정 규칙",
                 "- 누락 행사: 행사 DB에 없는 날 + 저녁 초과가 같은 비교 집단 99 백분위 임계값 초과 + 그 날짜·요일에 17시 이후 시작하는 KOPIS 올림픽공원 공연(대형/중소형 구분).",
                 "- 원인 불명: 99 백분위 초과인데 그 요일 17시 이후 KOPIS 공연이 없음(낮 공연만 있거나 KOPIS 미등록·외부 요인).",
                 "- 23b 날짜 오류 후보일: 행사 DB 행사명이 그 날 KOPIS 공연과 일치하면 시작 시각으로 '날짜 정상(낮/심야/저녁)'을, 같은 행사가 KOPIS에 "
                 "있는데 그 날 공연이 없으면 '날짜 오류 의심', KOPIS에 없으면 '확인 필요(KOPIS 미등록)'으로 둔다.",
                 "- KOPIS 후보는 공연 기간 안에 들고 dtguidance상 그 요일에 공연이 있는 것만(요일 정보가 없으면 '시각 미상'으로 포함).\n",
                 "## 점검 대상 (판정 후보가 있는 행)",
                 "| 날짜 | 요일 | 구분 | 행사 DB | 저녁 초과 | 백분위 | 전날/다음날 초과 | KOPIS 후보 | 판정 후보 |",
                 "|---|---|---|---|---|---|---|---|---|"]
        for _, r in df[df["판정후보"] != "-"].iterrows():
            lines.append(f"| {r['날짜']} | {r['요일']} | {r['구분'][:28]} | {(r['행사DB_행사'] or '-')[:30]} | {r['저녁초과_18_24시']:,.0f} | "
                         f"{r['같은요일_비행사일_백분위']:.1f} | {r['전날_저녁초과']:,.0f} / {r['다음날_저녁초과']:,.0f} | {(r['KOPIS후보'] or '-')[:60]} | "
                         f"{r['판정후보']} |")
        lines += ["\n전체 행(인접일 참고 행 포함)은 outputs/25_event_db_check.csv.",
                  "\n## 남은 한계",
                  "- 99 백분위 기준은 집단마다 약 1%를 자동으로 뽑으므로, 뽑힌 날이 모두 행사 누락이라는 뜻은 아니다.",
                  "- KOPIS에 등록되지 않는 행사(기업 행사·스포츠·정당 행사 등)는 '원인 불명'으로 남는다.",
                  "- 주말 비행사일은 표본이 적어 99 백분위가 불안정하다."]
        with open(os.path.join(OUT, "25_report.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(df[df["판정후보"] != "-"][["날짜", "요일", "구분", "행사DB_행사일", "저녁초과_18_24시", "같은요일_비행사일_백분위", "KOPIS후보", "판정후보"]]
              .to_string(index=False, max_colwidth=40))
        print(f"\n저장: outputs/25_event_db_check.csv, 25_report.md, data/processed/events_corrections_draft.csv ({time.time() - T0:.0f}초)")
    main()


STEPS = {"25": run_25}


if __name__ == "__main__":
    for k in (sys.argv[1:] or list(STEPS)):
        print(f"\n########## tools/event_db_check.py : {k} ##########", flush=True)
        STEPS[k]()
