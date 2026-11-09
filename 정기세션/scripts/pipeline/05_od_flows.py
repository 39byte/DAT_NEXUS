# -*- coding: utf-8 -*-
"""
05 동별 OD로 본 행사 인파 총량·행선지·수단(30)

단계: 30 (입력: 01의 25b 산출)
각 run_* 함수는 원본 스크립트 코드를 그대로 옮긴 것이다(경로만 common/paths.py 기준: 산출은 NEXUS_OUT 또는 outputs/).
실행: python 정기세션/scripts/pipeline/05_od_flows.py [단계 ...]   (단계를 빼면 이 파일의 모든 단계를 차례로)
전체 실행은 run_all.py(파일 번호 순서 = 실행 순서).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths  # noqa: E402,F401

def run_30():
    """원본: scripts/30_dong_od_event_flows.py (코드 그대로)"""
    # -*- coding: utf-8 -*-
    """
    30_dong_od_event_flows.py — 동별 OD(매일)로 본 행사 인파의 총량·행선지·수단 (2023~2025, 2026은 열지 않음)

    기준선: 확정 설계와 같은 규칙을 일별 OD에 적용 (같은 요일·평일 공휴일은 일요일 집단·공휴일 전날 제외·±140일 중앙값,
    주말은 부족 시 ±365일 → 대조군 보완) × k. k = 서울 전체 동별 수단OD 일별 총량 / 그 기준선(같은 규칙).
    행사일 = events_all_v2.csv, 기준선·플라시보에서 빼는 날 = 행사일 ∪ excluded_dates.csv.

    검증: 오륜동+방이2동 출발 일별 지하철 초과 vs 올림픽공원(5+9) 일별 초과 승차(승하차 패널, 메인 기준선).
          동 기준에는 한성백제·몽촌토성 등 같은 동의 다른 역 이용자와 버스 이용자도 들어 있다.
    2단계 연결 판단 규칙(결과 보기 전 고정): 두 일별 초과의 피어슨 상관 ≥ 0.8이면 보조 목표값으로 사용 가능.

    실행 (프로젝트 루트):  python 정기세션/scripts/pipeline/05_od_flows.py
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
    from common.baselines import METHOD_DOW, unified_baseline  # noqa: E402
    from common.control import control_series  # noqa: E402
    from common.od import daily_excess  # noqa: E402
    from common import propagation as cprop  # noqa: E402

    PROC, OUT = cprop.PROC, cprop.OUT
    ODD = os.path.join(PROC, "od")
    TARGET = {"오륜동", "방이2동"}
    SEOUL_GU = ["종로구", "중구", "용산구", "성동구", "광진구", "동대문구", "중랑구", "성북구", "강북구", "도봉구", "노원구", "은평구", "서대문구",
                "마포구", "양천구", "강서구", "구로구", "금천구", "영등포구", "동작구", "관악구", "서초구", "강남구", "송파구", "강동구"]
    SEOUL_JUNG_DONG = {"소공동", "회현동", "명동", "필동", "장충동", "광희동", "을지로동", "신당동", "다산동", "약수동", "청구동", "신당5동",
                       "동화동", "황학동", "중림동"}
    AUX_R = 0.8


    def main():
        warnings.filterwarnings("ignore")
        lines = []
        say = lambda s="": (print(s), lines.append(s))
        cal = pd.read_csv(os.path.join(PROC, "calendar.csv"), parse_dates=["date"])
        ev = pd.read_csv(os.path.join(PROC, "events_all_v2.csv"), parse_dates=["date"])
        excl = pd.to_datetime(pd.read_csv(os.path.join(PROC, "excluded_dates.csv"))["date"])
        ev_dates = pd.DatetimeIndex(sorted(set(ev["date"])))
        base_events = pd.DatetimeIndex(sorted(set(ev_dates) | set(excl)))
        dm = pd.read_parquet(os.path.join(ODD, "dong_mode_od.parquet"))
        tot = pd.read_parquet(os.path.join(ODD, "seoul_od_daily_total.parquet")).set_index("date")
        o = dm[(dm["출발_구"] == "송파구") & dm["출발_동"].isin(TARGET)].copy()

        def dest(r):
            g, dg = r["도착_구"], r["도착_동"]
            if g == "중구":
                return "중구" if dg in SEOUL_JUNG_DONG else "기타(서울 밖)"
            return g if g in SEOUL_GU else "기타(서울 밖)"
        o["도착"] = [dest(r) for _, r in o[["도착_구", "도착_동"]].iterrows()]
        mode = o.groupby("date")[["총_승객수", "지하철_승객수", "버스_승객수"]].sum()
        destm = o.pivot_table(index="date", columns="도착", values="총_승객수", aggfunc="sum").fillna(0)
        print("[기준선] 일별 OD 초과...")
        exm, meth, k = daily_excess(mode, cal, base_events, tot["총_승객수"])
        exd, _, _ = daily_excess(destm, cal, base_events, tot["총_승객수"])

        # 승하차 패널: 올림픽공원(5+9) 일별·퇴장 구간 초과 승차 (메인 기준선)
        panel, _ = cprop.build_panel(True)
        ctrl, _, _ = control_series(cprop.RAW, kind="하차")
        ctrl = ctrl[[h for h in cprop.HOURS if h in ctrl.columns]]
        sub = panel[(panel["역번호"] == "5+9") & (panel["kind"] == "승차")]
        ex_u, base_u, method = cprop.unified_excess(sub, cal, base_events, ctrl)
        ex59 = cprop.unified_k_excess(cprop.wides_of(sub), base_u, method, cal, base_events, ctrl)[("5+9", "승차")]
        ewin = pd.read_csv(os.path.join(OUT, "25b_exit_windows_v3.csv"), parse_dates=["date"])
        win = {r["date"]: (int(r["exit_start_hour"]), int(r["exit_end_hour"])) for _, r in ewin[ewin["signal"].astype(bool)].iterrows()}
        p_even = ex59[[h for h in range(17, 25) if h in ex59.columns]].sum(axis=1, min_count=1)
        p_win = pd.Series({d: ex59.loc[d, list(range(w[0], w[1] + 1))].sum() for d, w in win.items() if d in ex59.index})

        c = cal.set_index("date")
        key = c["dow"].astype(int).copy(); key[(c["is_holiday"].astype(bool)) & (key < 5)] = 6
        evd = [d for d in ev_dates if d in exm.index and d.year <= 2025]
        prim = ev.sort_values("capacity", ascending=False).groupby("date").first()
        t = pd.DataFrame({"date": evd})
        t["주중주말"] = np.where(t["date"].map(key) >= 5, "주말", "평일")
        t["공연장"] = t["date"].map(prim["venue"])
        t["기준선방법"] = t["date"].map(meth)
        for col in ["총_승객수", "지하철_승객수", "버스_승객수"]:
            t[f"OD_초과_{col.split('_')[0]}"] = t["date"].map(exm[col])
        t["패널_17_24시_초과승차"] = t["date"].map(p_even)
        t["패널_퇴장구간_초과승차"] = t["date"].map(p_win)
        t.to_csv(os.path.join(OUT, "30_event_od_excess.csv"), index=False, encoding="utf-8-sig")

        main_t = t[t["기준선방법"] == METHOD_DOW]
        pos = main_t[main_t["OD_초과_총"] > 0]
        bus_share = pos["OD_초과_버스"].sum() / pos["OD_초과_총"].sum()
        bus_by = pos.groupby("주중주말").apply(lambda g: g["OD_초과_버스"].sum() / g["OD_초과_총"].sum(), include_groups=False)
        bus_v = pos.groupby("공연장").apply(lambda g: pd.Series({"행사일": len(g), "버스분담률": g["OD_초과_버스"].sum() / g["OD_초과_총"].sum()}),
                                           include_groups=False)
        # 도착지 분포 (행사일 초과, 양수만 합산)
        de = exd.reindex(main_t["date"])
        dshare = {}
        for wk in ["평일", "주말", "전체"]:
            dd = de.loc[main_t["date"][(main_t["주중주말"] == wk) | (wk == "전체")].to_numpy()]
            s = dd.clip(lower=0).sum()
            dshare[wk] = (s / s.sum()).sort_values(ascending=False)
        ds = pd.DataFrame(dshare).fillna(0)
        ds.to_csv(os.path.join(OUT, "30_destination_share.csv"), encoding="utf-8-sig")
        # 검증: OD 지하철 초과 vs 패널 초과
        v = main_t.dropna(subset=["OD_초과_지하철", "패널_17_24시_초과승차"])
        r_even = v["OD_초과_지하철"].corr(v["패널_17_24시_초과승차"])
        vw = main_t.dropna(subset=["OD_초과_지하철", "패널_퇴장구간_초과승차"])
        r_win = vw["OD_초과_지하철"].corr(vw["패널_퇴장구간_초과승차"])
        ratio = (v["패널_17_24시_초과승차"] / v["OD_초과_지하철"]).replace([np.inf, -np.inf], np.nan)
        aux_ok = r_even >= AUX_R
        rs = {wk: g["OD_초과_지하철"].corr(g["패널_17_24시_초과승차"]) for wk, g in v.groupby("주중주말")}

        say("## 한 페이지 요약")
        say(f"- 행사 인파(오륜동+방이2동 출발 일별 초과 통행, 요일별 기준선 행사일 {len(main_t)}일)의 **버스 분담률 {bus_share:.0%}** "
            f"(평일 {bus_by.get('평일', np.nan):.0%}, 주말 {bus_by.get('주말', np.nan):.0%}).")
        say("- 도착지 상위(전체, 서울 밖은 '기타'): " + ", ".join(f"{g} {v_:.0%}" for g, v_ in ds["전체"].sort_values(ascending=False).head(6).items()))
        say(f"- 검증: 일별 OD 지하철 초과 vs 올림픽공원(5+9) 17~24시 초과 승차 상관 r = {r_even:.2f} (평일 {rs.get('평일', np.nan):.2f}, 주말 "
            f"{rs.get('주말', np.nan):.2f}), 퇴장 구간 초과와 r = {r_win:.2f}. 패널/OD 비율 중앙값 {ratio.median():.2f} "
            f"[IQR {ratio.quantile(.25):.2f}~{ratio.quantile(.75):.2f}].")
        say(f"- 2단계 연결(규칙: r ≥ {AUX_R}): **{'동 OD 일별 초과를 26번 보조 목표·검증값으로 사용' if aux_ok else '보조 목표로 쓰지 않음(검증 참고값만)'}**. "
            "2026년 동 OD는 열지 않았다(최종 홀드아웃).")
        say("- 판단 필요: 없음.\n")
        say("## 상세")
        say("| 구분 | 행사일 | OD 총 초과 중앙값 | 지하철 | 버스 | 패널 17~24시 초과 승차 | 패널 퇴장 구간 |")
        say("|---|---|---|---|---|---|---|")
        for wk, g in main_t.groupby("주중주말"):
            say(f"| {wk} | {len(g)} | {g['OD_초과_총'].median():,.0f} | {g['OD_초과_지하철'].median():,.0f} | {g['OD_초과_버스'].median():,.0f} | "
                f"{g['패널_17_24시_초과승차'].median():,.0f} | {g['패널_퇴장구간_초과승차'].median():,.0f} |")
        say("\n- 공연장별 버스 분담률(행사일 ≥ 5): " + ", ".join(f"{i} {r['버스분담률']:.0%}(n={int(r['행사일'])})"
                                                    for i, r in bus_v[bus_v["행사일"] >= 5].sort_values("행사일", ascending=False).iterrows()))
        say("- 도착지 상위 평일: " + ", ".join(f"{g} {v_:.0%}" for g, v_ in ds["평일"].sort_values(ascending=False).head(6).items()) + " / 주말: "
            + ", ".join(f"{g} {v_:.0%}" for g, v_ in ds["주말"].sort_values(ascending=False).head(6).items()))
        say(f"- k(서울 동별 OD 총량 보정계수) 행사일 중앙값 {k.reindex(main_t['date']).median():.4f}, 비행사일 {k[~k.index.isin(base_events)].median():.4f}")
        say(f"- 기준선 보완 방식 행사일(창 확대·대조군 k) {len(t) - len(main_t)}일은 요약 통계에서 뺐다(30_event_od_excess.csv에는 표시해 남김).")
        say("\n## 해석상 주의")
        say("- 동 OD는 일 단위다. 행사 전 유입(낮)과 귀가 유출이 같은 날 섞인다(출발 동 기준이므로 주로 귀가 유출).")
        say("- 오륜동+방이2동 출발에는 올림픽공원역 외 한성백제·몽촌토성 등 다른 역과 버스 이용이 모두 포함된다.")
        say("- 버스 분담률은 일 초과 통행 기준이다. 퇴장 시간대만의 분담률은 아니다.")
        say("- 도착 '구'에 시도 구분이 없어 서울 25개 구 외(동명이 서울 중구가 아닌 '중구', 인천 '서구' 등)는 '기타(서울 밖)'로 묶었다.")
        pd.DataFrame({"주중주말": list(bus_by.index) + ["전체"], "버스분담률": list(bus_by.values) + [bus_share]}).to_csv(
            os.path.join(OUT, "30_bus_share.csv"), index=False, encoding="utf-8-sig")
        head = (f"# 30번 보고서 — 동별 OD로 본 행사 인파의 총량·행선지·수단\n\n- 실행: `python 정기세션/scripts/pipeline/05_od_flows.py` / "
                f"걸린 시간 {time.time() - T0:.0f}초\n- 기준선: 확정 설계 규칙을 일별 OD에 적용, k = 서울 동별 수단OD 일 총량 기준\n")
        with open(os.path.join(OUT, "30_report.md"), "w", encoding="utf-8") as f:
            f.write(head + "\n" + "\n".join(lines) + "\n")
    main()


STEPS = {"30": run_30}


if __name__ == "__main__":
    for k in (sys.argv[1:] or list(STEPS)):
        print(f"\n########## 05_od_flows.py : {k} ##########", flush=True)
        STEPS[k]()
