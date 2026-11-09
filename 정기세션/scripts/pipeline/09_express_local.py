# -*- coding: utf-8 -*-
"""
09 9호선 급행/완행 분리 혼잡도(40)

단계: 40 (입력: 04·06·08 산출)
각 run_* 함수는 원본 스크립트 코드를 그대로 옮긴 것이다(경로만 common/paths.py 기준: 산출은 NEXUS_OUT 또는 outputs/).
실행: python 정기세션/scripts/pipeline/09_express_local.py [단계 ...]   (단계를 빼면 이 파일의 모든 단계를 차례로)
전체 실행은 run_all.py(파일 번호 순서 = 실행 순서).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths  # noqa: E402,F401

def run_40():
    """원본: scripts/40_express_local_split.py (코드 그대로)"""
    # -*- coding: utf-8 -*-
    """
    40_express_local_split.py — 9호선 강남 방면 급행/완행 분리 혼잡도 증가분 (v5 40번)

    1. 행사일 초과 인원을 9호선에서 내리는 역(개찰구 하차 또는 다른 노선 환승)으로 나눈다.
       - 완행 전용 정차역에서 내리는 인원 → 완행
       - 급행 정차역에서 내리는 인원 → 급행 선택 비율 p (0.7 / 0.85 / 1.0 시나리오, 가정), 나머지는 완행
       - 급행 정차역은 2026-09-01판 시각표 기준. 완행 전용역 승객이 급행을 탔다가 갈아타는 경우는 무시(가정).
       - 역별 이탈 비율: 관심 구간 안은 39번 채택 추정, 밖은 31번 행사일 추정(2023~2024 9일).
    2. 링크 a→b 의 초과 = ΔB_피크 × (b 이후에서 내리는 비율 합). 급행·완행 증가분 = 각 초과 / (그 시간 종류별 열차 수 × 960명).
       시간당 급행·완행 열차 수는 2023판 올림픽공원 출발(24번과 같은 집계), 관심 구간 안에서 같다고 본다.
       평상시 급행/완행 부하 비율은 근거가 없어 같다고 두고(혼잡도 같음) 한계로 적는다.
    3. 소요 시간: 2023판 평일·토요일 시각표, 올림픽공원 21~23시 출발 열차의 도착역까지 시간 중앙값(종류별).
    실행 (프로젝트 루트):  python 정기세션/scripts/pipeline/09_express_local.py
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
    from common.network import load_timetable  # noqa: E402

    OUT = paths.OUT
    EXT = os.path.join(ROOT, "data", "external", "timetable")
    TT23 = os.path.join(EXT, "서울교통공사_서울 도시철도 열차운행시각표_20230119.csv")
    TT26 = os.path.join(EXT, "서울교통공사_서울 도시철도 열차운행시각표_20260901.csv")
    ROUTE = "9호선 강남 방면(→언주)"
    P_SCEN = [0.7, 0.85, 1.0]
    P_MAIN = 0.85
    CAP = 960
    DAYCODE = {"평일": "DAY", "주말": "SAT"}
    KEY_DEST = ["종합운동장", "선정릉", "신논현", "고속터미널", "노량진", "여의도"]


    def main():
        warnings.filterwarnings("ignore")
        lines = []
        say = lambda s="": (print(s), lines.append(s))
        t23 = load_timetable(TT23)
        t26 = load_timetable(TT26, enc="cp949")
        t23_9, t26_9 = t23[t23["호선"] == "9"], t26[t26["호선"] == "9"]
        exp_stops = set(t26_9[t26_9["급행여부"] == "1"]["역명"])
        fl = pd.read_csv(os.path.join(OUT, "31_station_flows_by_day.csv"), parse_dates=["date"])
        fl = fl[(fl["경로"] == ROUTE) & (fl["용도"] == "구조")]
        ad = pd.read_csv(os.path.join(OUT, "39_adopted_exits.csv"))
        ad = ad[ad["경로"] == ROUTE]
        cor = pd.read_csv(os.path.join(OUT, "38_study_corridor.csv"))
        cor = cor[(cor["경로"] == ROUTE)]
        l24 = pd.read_csv(os.path.join(OUT, "24_link_congestion.csv"))
        l24 = l24[(l24["방향비율_출처"] == "15번 가정") & (l24["경로"] == ROUTE)].drop_duplicates("요일")
        dB = l24.set_index("요일")["ΔB_피크(명/시)"].to_dict()
        peak = l24.set_index("요일")["피크시간"].astype(int).to_dict()

        rows, trow, tt_rows = [], [], []
        for wk in ["평일", "주말"]:
            x = fl[fl["요일유형"] == wk]
            E = x.drop_duplicates("date")["기점노선_초과E"].sum()
            ex = (x.groupby(["순서", "역"])[["개찰구_하차", "환승_이탈"]].sum().sum(axis=1) / E).reset_index(name="r").sort_values("순서")
            a_ = ad[ad["요일유형"] == wk].set_index("역")["채택_비율"]
            ex["r"] = [a_.get(s, r) for s, r in zip(ex["역"], ex["r"])]
            ex["급행역"] = ex["역"].isin(exp_stops)
            # 열차 수 (2023판, 올림픽공원 출발 DOWN, 피크 시간)
            h = peak[wk]
            o = t23_9[(t23_9["주중주말"] == DAYCODE[wk]) & (t23_9["역명"] == "올림픽공원") & (t23_9["방향"] == "DOWN")]
            o = o[(o["t"] // 3600).astype(int) == h]
            n_exp, n_loc = int((o["급행여부"] == "1").sum()), int((o["급행여부"] == "0").sum())
            trow.append({"요일유형": wk, "피크시간": h, "급행": n_exp, "완행": n_loc})
            c_in = cor[(cor["요일유형"] == wk)].sort_values("순서")
            for _, link in c_in.iterrows():
                beyond = ex[ex["순서"] >= link["순서"]]
                r_exp_st = beyond[beyond["급행역"]]["r"].sum()
                r_loc_st = beyond[~beyond["급행역"]]["r"].sum()
                for p in P_SCEN:
                    fe, fl_ = p * r_exp_st, r_loc_st + (1 - p) * r_exp_st
                    rows.append({"요일유형": wk, "피크시간": h, "p": p, "순서": int(link["순서"]), "링크": link["링크"],
                                 "관심구간": bool(link["관심구간_포함"]), "남은비율_전체": fe + fl_, "급행_비율": fe, "완행_비율": fl_,
                                 "급행열차": n_exp, "완행열차": n_loc,
                                 "ΔC_급행(%p)": dB[wk] * fe / (n_exp * CAP) * 100 if n_exp else np.nan,
                                 "ΔC_완행(%p)": dB[wk] * fl_ / (n_loc * CAP) * 100 if n_loc else np.nan,
                                 "ΔC_평균(%p)": dB[wk] * (fe + fl_) / ((n_exp + n_loc) * CAP) * 100})
            # 소요 시간
            for typ, flag in [("급행", "1"), ("완행", "0")]:
                tr = t23_9[(t23_9["주중주말"] == DAYCODE[wk]) & (t23_9["방향"] == "DOWN") & (t23_9["급행여부"] == flag)]
                dep = tr[(tr["역명"] == "올림픽공원") & tr["dep"].notna()].set_index("열차코드")["dep"]
                dep = dep[((dep // 3600) >= 21) & ((dep // 3600) <= 23)]
                for dst in KEY_DEST:
                    arr = tr[tr["역명"] == dst].drop_duplicates("열차코드").set_index("열차코드")["arr"].fillna(
                        tr[tr["역명"] == dst].drop_duplicates("열차코드").set_index("열차코드")["dep"])
                    d_ = (arr.reindex(dep.index) - dep).dropna()
                    d_ = d_[d_ > 0]
                    tt_rows.append({"요일유형": wk, "종류": typ, "도착역": dst, "소요시간_중앙값(분)": d_.median() / 60 if len(d_) else np.nan,
                                    "열차수": len(d_)})
        r = pd.DataFrame(rows)
        r["급행−완행(%p)"] = r["ΔC_급행(%p)"] - r["ΔC_완행(%p)"]
        r.to_csv(os.path.join(OUT, "40_express_local.csv"), index=False, encoding="utf-8-sig")
        tm = pd.DataFrame(tt_rows).pivot_table(index=["요일유형", "도착역"], columns="종류", values="소요시간_중앙값(분)").reset_index()
        tm["완행_추가(분)"] = tm["완행"] - tm["급행"]
        tm.to_csv(os.path.join(OUT, "40_travel_time.csv"), index=False, encoding="utf-8-sig")
        trn = pd.DataFrame(trow)

        m = r[(r["p"] == P_MAIN) & r["관심구간"]]
        say("## 한 페이지 요약")
        for wk in ["평일", "주말"]:
            x = m[m["요일유형"] == wk]
            mx = x.loc[x["ΔC_급행(%p)"].idxmax()]
            say(f"- **{wk} {int(mx['피크시간'])}시 9호선 강남 방면(p={P_MAIN}):** 관심 구간 최대 증가분 급행 {mx['ΔC_급행(%p)']:+.0f}%p / 완행 "
                f"{mx['ΔC_완행(%p)']:+.0f}%p ({mx['링크']}; 열차 급행 {int(mx['급행열차'])}·완행 {int(mx['완행열차'])}대/시). "
                f"p 0.7~1.0 범위 급행 {r[(r['요일유형'] == wk) & (r['링크'] == mx['링크'])]['ΔC_급행(%p)'].min():+.0f}~"
                f"{r[(r['요일유형'] == wk) & (r['링크'] == mx['링크'])]['ΔC_급행(%p)'].max():+.0f}%p.")
        say(f"- 급행 정차역(2026판): {', '.join(sorted(exp_stops))}")
        w = tm[tm["요일유형"] == "평일"].set_index("도착역")
        first = m[(m["요일유형"] == "평일")].iloc[0]
        say("- 추천 문구 후보(평일 22시, 첫 링크 기준): " + "; ".join(
            f"\"{d}까지 완행 이용 시 혼잡 {first['급행−완행(%p)']:.0f}%p 낮음, 소요 시간 +{w.loc[d, '완행_추가(분)']:.0f}분\""
            for d in ["신논현", "고속터미널", "여의도"] if d in w.index and pd.notna(w.loc[d, "완행_추가(분)"])))
        say("- 판단 필요: 없음. 평상시 급행/완행 부하가 같다는 가정은 근거가 없어 한계로 둔다(급행이 평소에도 더 붐비면 차이는 더 커진다).")
        say("\n## 1. 관심 구간 링크별 급행·완행 증가분 (p = 0.85 메인)")
        say("| 요일 | 링크 | 남은 비율 | 급행 몫 | 완행 몫 | 급행 (%p) | 완행 (%p) | 평균 (%p) | 급행−완행 |")
        say("|---|---|---|---|---|---|---|---|---|")
        for _, x in m.iterrows():
            say(f"| {x['요일유형']} {int(x['피크시간'])}시 | {x['링크']} | {x['남은비율_전체']:.2f} | {x['급행_비율']:.2f} | {x['완행_비율']:.2f} | "
                f"{x['ΔC_급행(%p)']:+.1f} | {x['ΔC_완행(%p)']:+.1f} | {x['ΔC_평균(%p)']:+.1f} | {x['급행−완행(%p)']:+.1f} |")
        say("\n## 2. 급행 선택 비율 p 시나리오 (관심 구간 첫 링크)")
        say("| 요일 | p | 급행 (%p) | 완행 (%p) |")
        say("|---|---|---|---|")
        for _, x in r[r["관심구간"] & (r["순서"] == 1)].iterrows():
            say(f"| {x['요일유형']} | {x['p']} | {x['ΔC_급행(%p)']:+.1f} | {x['ΔC_완행(%p)']:+.1f} |")
        say("\n## 3. 소요 시간 (올림픽공원 21~23시 출발, 2023판 시각표 중앙값)")
        say("| 요일 | 도착역 | 급행 (분) | 완행 (분) | 완행 추가 (분) |")
        say("|---|---|---|---|---|")
        for _, x in tm.iterrows():
            say(f"| {x['요일유형']} | {x['도착역']} | {x['급행']:.0f} | {x['완행']:.0f} | +{x['완행_추가(분)']:.0f} |")
        say("\n## 4. 가정과 한계")
        say("- 시간당 열차 수(올림픽공원 출발, 2023판): " + ", ".join(f"{t_['요일유형']} {t_['피크시간']}시 급행 {t_['급행']}·완행 {t_['완행']}" for _, t_ in trn.iterrows()))
        say("- 급행 정차역에서 내리는 인원의 급행 선택 비율 p는 관측값이 없어 시나리오다. 완행 전용역 승객은 모두 완행으로 본다.")
        say("- 피크 시간 안에서 급행·완행 운행 간격이 고르다고 보고, 행사 인파가 열차 종류별로 몰리는 시점 차이는 무시했다.")
        head = (f"# 40번 보고서 — 9호선 급행/완행 분리 혼잡도\n\n- 실행: `python 정기세션/scripts/pipeline/09_express_local.py` / 걸린 시간 {time.time() - T0:.0f}초\n"
                "- 산출: 40_express_local.csv, 40_travel_time.csv\n")
        with open(os.path.join(OUT, "40_report.md"), "w", encoding="utf-8") as f:
            f.write(head + "\n" + "\n".join(lines) + "\n")
    main()


STEPS = {"40": run_40}


if __name__ == "__main__":
    for k in (sys.argv[1:] or list(STEPS)):
        print(f"\n########## 09_express_local.py : {k} ##########", flush=True)
        STEPS[k]()
