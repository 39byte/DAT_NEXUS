# -*- coding: utf-8 -*-
"""
07 9호선 평상시 링크 부하와 행사일 총 혼잡도(32)

단계: 32 (입력: 04·06 산출)
각 run_* 함수는 원본 스크립트 코드를 그대로 옮긴 것이다(경로만 common/paths.py 기준: 산출은 NEXUS_OUT 또는 outputs/).
실행: python 정기세션/scripts/pipeline/07_normal_load.py [단계 ...]   (단계를 빼면 이 파일의 모든 단계를 차례로)
전체 실행은 run_all.py(파일 번호 순서 = 실행 순서).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths  # noqa: E402,F401

def run_32():
    """원본: scripts/32_line9_normal_load.py (코드 그대로)"""
    # -*- coding: utf-8 -*-
    """
    32_line9_normal_load.py — 9호선 평상시 링크 부하와 행사일 총 혼잡도 (5호선 공식 통계로 방법 오차 확인)

    1. 평상시 일 OD:
       - 평일 = 2023~2024 비행사 말일(평일, 공휴일 전날 제외) 평균
       - 주말 = 비행사 주말 말일이 추석 연휴 하루(2023-09-30)뿐이라, 2023~2024 주말 행사일 6일의 OD에서
         올림픽공원(5·9) 출발 OD만 기준선(31번과 같은 B × 하차역 분포)으로 바꾼 평균(가정). 2023-09-30 하나만 쓴 값은 민감도.
    2. 모든 OD를 시각표 20230119판 망에 최단 시간 경로로 배정(31번과 같은 망, 승차역 제한 없음) → 링크 일 통과 인원.
    3. 시간대 비율(근사): 후보 (a) 패널 9호선 6개 역·5호선 7개 역, (b) 서울 전역 대조군 승차, (c) 노선 전체 역 승차 중
       5호선 공식 혼잡도 검증 MAE가 가장 작은 것을 채택(37번 사전 규칙). 링크 시간 부하 ≈ 일 부하 × 비율.
       채택 후보도 5호선 추정/공식 비율 중앙값이 0.8 미만이면 그 비율로 나눈 '보정 추정'을 병기.
    4. 혼잡도(%) = 시간 부하 / (그 시간 링크 통과 열차 수 × 1편성 정원) × 100. 정원: 9호선 6칸 × 160 = 960명, 5호선 8칸 × 160 = 1,280명(가정).
    5. 5호선에 같은 방법을 적용해 공식 혼잡도(서울교통공사, 2023-12~2025-11 분기 평균)와 비교 → 오차를 9호선 불확실성으로 쓴다.
    6. 행사일 총 혼잡도 = 평상시 + ΔC (31번 OD 기반 ΔL ~ 24번 현실적 상한).

    실행 (프로젝트 루트):  python 정기세션/scripts/pipeline/07_normal_load.py
    """
    import glob
    import os
    import sys
    import time
    import warnings
    from collections import defaultdict

    import numpy as np
    import pandas as pd

    T0 = time.time()
    ROOT = paths.ROOT
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from common.baselines import group_keys, holiday_eves  # noqa: E402
    from common.congestion import cong_at, load_congestion  # noqa: E402
    from common.network import Network, OD_LINE_TO_TT, load_timetable, norm_name  # noqa: E402
    from common.control import control_series  # noqa: E402
    from common.raw_panel import STATIONS_9, STATIONS_18, load_line9, load_line18  # noqa: E402

    PROC = os.path.join(ROOT, "data", "processed")
    ODD = os.path.join(PROC, "od")
    OUT = paths.OUT
    EXT = os.path.join(ROOT, "data", "external")
    RAW = os.path.join(ROOT, "data")
    TT23 = os.path.join(EXT, "timetable", "서울교통공사_서울 도시철도 열차운행시각표_20230119.csv")
    CAP = {"9": 6 * 160, "5": 8 * 160}
    DAYCODE = {"평일": "DAY", "주말": "SAT"}
    PEAK = {"평일": 22, "주말": 20}   # 24번 퇴장 피크 시간
    HOURS = [20, 21, 22, 23]
    ORIGIN_NAME = "올림픽공원(한국체대)"
    WEEKEND_EV = ["2023-04-30", "2023-12-31", "2024-03-31", "2024-06-30", "2024-08-31", "2024-11-30"]
    CHUSEOK_SAT = pd.Timestamp("2023-09-30")
    # 24번 구간 링크 (31번과 같음)
    LINKS9 = {"9호선 강남 방면(→언주)": [("석촌", "석촌고분"), ("종합운동장", "봉은사"), ("언주", "신논현")],
              "9호선 반대 방면(→중앙보훈병원)": [("둔촌오륜", "중앙보훈병원")]}
    SEG9 = {"9호선 강남 방면(→언주)": ["한성백제~석촌(3역)", "석촌고분~종합운동장(3역)", "봉은사~언주(4역)"],
            "9호선 반대 방면(→중앙보훈병원)": ["둔촌오륜~중앙보훈병원(2역)"]}


    def train_counts(tt, net, daycode, lines=("5", "9")):
        """링크(완행 인접)별 시간대 통과 열차 수와 링크 방향(UP/DOWN). 건너뛰기 행(토요일 9호선 급행)은 사이 링크로 펼쳐 센다."""
        x = tt[(tt["주중주말"] == daycode) & tt["호선"].isin(lines) & tt["t"].notna()].sort_values(["호선", "열차코드", "방향", "t"])
        cnt, dirs = defaultdict(int), {}
        for (line, code, d), g in x.groupby(["호선", "열차코드", "방향"], sort=False):
            st, t_ = g["역명"].to_numpy(), g["t"].to_numpy()
            for i in range(len(st) - 1):
                if st[i] == st[i + 1] or not (0 < t_[i + 1] - t_[i] <= 1200):
                    continue
                h = int(t_[i] // 3600)
                h = 24 if h == 0 else h
                for e in net.expand((line, st[i]), (line, st[i + 1])):
                    cnt[(e, h)] += 1
                    dirs[e] = d
        return cnt, dirs


    def main():
        warnings.filterwarnings("ignore")
        lines = []
        say = lambda s="": (print(s), lines.append(s))
        cal = pd.read_csv(os.path.join(PROC, "calendar.csv"), parse_dates=["date"])
        ev = pd.read_csv(os.path.join(PROC, "events_all_v2.csv"), parse_dates=["date"])
        excl = pd.to_datetime(pd.read_csv(os.path.join(PROC, "excluded_dates.csv"))["date"])
        base_events = set(ev["date"]) | set(excl)
        key, eve = group_keys(cal), holiday_eves(cal)
        od = pd.read_parquet(os.path.join(ODD, "station_od_monthend_all.parquet"))
        od = od[od["date"] <= "2024-12-31"]
        days = sorted(od["date"].unique())
        refs_wd = [d for d in days if d not in base_events and not bool(eve.get(d, False)) and key.get(d, 0) < 5]
        pair = ["승차_호선", "승차_역", "하차_호선", "하차_역"]

        # ---------- 1. 평상시 일 OD
        wd = od[od["date"].isin(refs_wd)].groupby(pair)["총_승객수"].sum() / len(refs_wd)
        ex31 = pd.read_csv(os.path.join(OUT, "31_event_day_od_excess.csv"), parse_dates=["date"])
        o_all = od[od["승차_역"] == ORIGIN_NAME]
        refs_all = [d for d in days if d not in base_events and not bool(eve.get(d, False))]
        we_parts = []
        for d in pd.to_datetime(WEEKEND_EV):
            x = od[od["date"] == d].groupby(pair)["총_승객수"].sum()
            x = x[x.index.get_level_values("승차_역") != ORIGIN_NAME]
            for L in ["5호선", "9호선"]:
                pr = o_all[(o_all["승차_호선"] == L) & o_all["date"].isin(refs_all)].groupby(pair)["총_승객수"].sum()
                B = float(ex31[(ex31["date"] == d) & (ex31["기점노선"] == L)]["기준선_B×r"].iloc[0])
                x = pd.concat([x, pr / pr.sum() * B])
            we_parts.append(x.groupby(level=list(range(4))).sum())
        we = pd.concat(we_parts, axis=1).fillna(0).mean(axis=1)
        we.index.names = pair
        chu = od[od["date"] == CHUSEOK_SAT].groupby(pair)["총_승객수"].sum()
        say_od = {"평일": wd.sum(), "주말": we.sum(), "추석 토요일(민감도)": chu.sum()}

        # ---------- 2. 배정
        tt = load_timetable(TT23)
        nets = {g: Network(tt, DAYCODE[g]) for g in DAYCODE}

        def assign_all(odm, net):
            links = defaultdict(float)
            unassigned = 0.0
            df = odm.rename("n").reset_index()
            df = df[df["n"] != 0]
            for (ol, on), g in df.groupby(["승차_호선", "승차_역"], sort=False):
                tl, nm = OD_LINE_TO_TT.get(ol), norm_name(on)
                src = (tl, nm) if (tl, nm) in net.idx else (net.by_name[nm][0] if net.by_name.get(nm) else None)
                if src is None:
                    unassigned += g["n"].sum(); continue
                sp = net.shortest(src)
                dem = defaultdict(float)
                for dl, dn, v in zip(g["하차_호선"], g["하차_역"], g["n"]):
                    node = net.dest_node(dl, dn, sp[0])
                    if node is None:
                        unassigned += v; continue
                    if node != src:
                        dem[node] += v
                lk, _, _, unr = net.assign(src, dem, sp)
                unassigned += unr
                for e, v in lk.items():
                    if e[0][0] in ("5", "9"):
                        links[e] += v
            return links, unassigned

        print("[배정] 평일...")
        L_wd, u_wd = assign_all(wd, nets["평일"])
        print("[배정] 주말...")
        L_we, u_we = assign_all(we, nets["주말"])
        L_chu, u_chu = assign_all(chu, nets["주말"])

        # ---------- 3. 시간대 비율 후보 (37번: 5호선 검증 MAE가 가장 작은 후보 채택, 사전 규칙)
        def is_ref(d):
            return d <= pd.Timestamp("2024-12-31") and d not in base_events and not bool(eve.get(d, False))

        def shares_from(w):
            """w: (역, date) × hour 승차. 시간 0(결측 의심) 있는 역·날 제외 후 요일유형별 시간 비중."""
            w = w[(w[list(range(6, 24))] > 0).all(axis=1)]
            wk = np.where(w.index.get_level_values("date").map(lambda d: key.get(d, 0)) >= 5, "주말", "평일")
            out = {}
            for g in ["평일", "주말"]:
                ww = w[wk == g]
                tot = ww.sum(axis=1).sum()
                for h in HOURS:
                    out[(g, h)] = float(ww[h].sum() / tot)
            return out

        panel = pd.read_parquet(os.path.join(PROC, "panel_all_v2.parquet"))
        panel = panel[(panel["kind"] == "승차") & panel["date"].map(is_ref)]
        pv = lambda df: df.pivot_table(index=["station", "date"], columns="hour", values="n", aggfunc="sum").fillna(0)
        cands = {}
        cands["(a) 패널 9호선 6개 역 / 5호선 7개 역"] = {
            "9": shares_from(pv(panel[panel["station"].isin(list(STATIONS_9))])),
            "5": shares_from(pv(panel[panel["station"].isin([k for k, v in STATIONS_18.items() if v[0] == "5호선"])]))}
        ctrl, _, _ = control_series(RAW, kind="승차")
        ctrl = ctrl[ctrl.index.map(is_ref)]
        cw = ctrl.assign(station="대조군").set_index("station", append=True).swaplevel().rename_axis(["station", "date"])
        sc = shares_from(cw)
        cands["(b) 서울 전역(1·2·3·4·6·7호선 비환승역) 승차"] = {"9": sc, "5": sc}
        raw9 = pd.read_csv(sorted(glob.glob(os.path.join(RAW, "sub9_*.csv")))[0], encoding="cp949", thousands=",")
        all9 = load_line9(RAW, {n: n for n in raw9["역사명"].unique()})
        all9 = all9[(all9["kind"] == "승차") & all9["date"].map(is_ref)]
        st5 = set()
        for f_ in sorted(glob.glob(os.path.join(RAW, "sub_*.csv"))):
            d_ = pd.read_csv(f_, encoding="cp949", usecols=lambda c: c in ("호선", "역명"))
            st5 |= set(d_.loc[d_["호선"] == "5호선", "역명"])
        all5 = load_line18(RAW, {f"{n}#5": ("5호선", n) for n in st5})
        all5 = all5[(all5["kind"] == "승차") & all5["date"].map(is_ref)]
        cands["(c) 노선 전체 역 승차(9호선 원자료 전 역, 5호선 전 역)"] = {"9": shares_from(pv(all9)), "5": shares_from(pv(all5))}

        tcnt = {g: train_counts(tt, nets[g], DAYCODE[g]) for g in DAYCODE}
        cong, _ = load_congestion(EXT, pd.Timestamp("2025-12-31"))
        lab = {"UP": "상선", "DOWN": "하선"}   # 24번: 상선 = 마천 출발 = 방화 방면 = 시각표 UP
        code_of = cong.drop_duplicates("출발역").assign(nm=lambda d: d["출발역"].map(norm_name)).set_index("nm")["역번호"].to_dict()
        off_cache = {}

        def official(code, updn, g, h):
            k_ = (code, updn, g, h)
            if k_ not in off_cache:
                off_cache[k_] = (cong_at(cong, code, updn, "평일", h) if g == "평일" else
                                 np.nanmean([cong_at(cong, code, updn, d_, h) for d_ in ["토요일", "일요일"]]))
            return off_cache[k_]

        def evaluate(share):
            rows = []
            for g, Lm in [("평일", L_wd), ("주말", L_we)]:
                cnt, dirs = tcnt[g]
                for e, v in Lm.items():
                    ln = e[0][0]
                    for h in HOURS:
                        n_tr = cnt.get((e, h), 0)
                        load_h = v * share[ln][(g, h)]
                        rows.append({"요일유형": g, "호선": ln, "출발역": e[0][1], "도착역": e[1][1], "방향": dirs.get(e, ""), "시간": h,
                                     "일_통과인원": v, "시간대비율": share[ln][(g, h)], "시간_부하(명)": load_h, "통과열차": n_tr,
                                     "평상시_혼잡도(%)": load_h / (n_tr * CAP[ln]) * 100 if n_tr else np.nan})
            nl_ = pd.DataFrame(rows)
            v5 = nl_[nl_["호선"] == "5"].copy()
            v5["공식_혼잡도(%)"] = [official(code_of[r["출발역"]], lab[r["방향"]], r["요일유형"], r["시간"])
                                 if r["출발역"] in code_of and r["방향"] in lab else np.nan for _, r in v5.iterrows()]
            v5["차이(%p)"] = v5["평상시_혼잡도(%)"] - v5["공식_혼잡도(%)"]
            v5["비율(추정/공식)"] = v5["평상시_혼잡도(%)"] / v5["공식_혼잡도(%)"]
            v5c_ = v5.dropna(subset=["공식_혼잡도(%)", "평상시_혼잡도(%)"])
            v5c_ = v5c_[v5c_["공식_혼잡도(%)"] >= 5]   # 0에 가까운 값(종점 부근)은 비율이 불안정해 제외
            err_ = {}
            for g in ["평일", "주말"]:
                x = v5c_[(v5c_["요일유형"] == g) & (v5c_["시간"] == PEAK[g])]
                err_[g] = {"n": len(x), "MAE(%p)": x["차이(%p)"].abs().mean(), "차이_중앙값(%p)": x["차이(%p)"].median(),
                           "비율_중앙값": x["비율(추정/공식)"].median(), "비율_하위10": x["비율(추정/공식)"].quantile(.1),
                           "비율_상위90": x["비율(추정/공식)"].quantile(.9), "상관": x["평상시_혼잡도(%)"].corr(x["공식_혼잡도(%)"])}
            return nl_, v5c_, err_

        evals = {c: evaluate(sh) for c, sh in cands.items()}
        cand_tab = pd.DataFrame([{"후보": c, "요일유형": g, **{k: v for k, v in ev_[2][g].items()},
                                  "9호선_비율": cands[c]["9"][(g, PEAK[g])], "5호선_비율": cands[c]["5"][(g, PEAK[g])]}
                                 for c, ev_ in evals.items() for g in ["평일", "주말"]])
        cand_tab.to_csv(os.path.join(OUT, "32_hour_share_candidates.csv"), index=False, encoding="utf-8-sig")
        chosen = cand_tab.groupby("후보", sort=False)["MAE(%p)"].mean().idxmin()
        nl, v5c, err = evals[chosen]
        share = cands[chosen]
        corr_needed = {g: err[g]["비율_중앙값"] < 0.8 for g in err}
        v5c.to_csv(os.path.join(OUT, "32_line5_validation.csv"), index=False, encoding="utf-8-sig")
        chu_rows = {e: v for e, v in L_chu.items()}
        # 올림픽공원 인근(24번 5호선 구간 링크)
        near = v5c[v5c["출발역"].isin(["강동", "군자", "왕십리", "동대문역사문화공원", "올림픽공원", "둔촌동", "천호"])]

        # ---------- 6. 9호선 행사일 총 혼잡도
        od31 = pd.read_csv(os.path.join(OUT, "31_link_excess_od.csv"))
        tot_rows = []
        for g in ["평일", "주말"]:
            h = PEAK[g]
            e_ = err[g]
            for rname, lks in LINKS9.items():
                for i, (a, b) in enumerate(lks):
                    r = nl[(nl["요일유형"] == g) & (nl["호선"] == "9") & (nl["출발역"] == a) & (nl["도착역"] == b) & (nl["시간"] == h)]
                    if r.empty:
                        continue
                    r = r.iloc[0]
                    c31 = od31[(od31["요일유형"] == g) & (od31["경로"] == rname) & (od31["구간번호"] == i + 1)].iloc[0]
                    cap = r["통과열차"] * CAP["9"]
                    dc_od, dc_hi = c31["ΔL_OD(명/시)"] / cap * 100, c31["ΔL_현실적상한(명/시)"] / cap * 100
                    c0 = r["평상시_혼잡도(%)"]
                    c0_chu = chu_rows.get((("9", a), ("9", b)), np.nan) * share["9"][(g, h)] / cap * 100 if g == "주말" else np.nan
                    tot_rows.append({"요일유형": g, "피크시간": h, "경로": rname, "구간": SEG9[rname][i], "링크": f"{a}→{b}",
                                     "일_통과인원(평상시)": r["일_통과인원"], "시간대비율(근사)": r["시간대비율"], "통과열차": r["통과열차"],
                                     "평상시_혼잡도(%)": c0, "평상시_불확실성_하(%)": c0 / e_["비율_상위90"],
                                     "평상시_불확실성_상(%)": c0 / e_["비율_하위10"], "평상시_추석토요일_민감도(%)": c0_chu,
                                     "평상시_보정추정(%)": c0 / e_["비율_중앙값"] if corr_needed[g] else np.nan,
                                     "ΔC_OD(%p)": dc_od, "ΔC_현실적상한(%p)": dc_hi,
                                     "행사일_총혼잡도_OD(%)": c0 + dc_od, "행사일_총혼잡도_현실적상한(%)": c0 + dc_hi})
        tc = pd.DataFrame(tot_rows)
        tc.to_csv(os.path.join(OUT, "32_line9_total_congestion.csv"), index=False, encoding="utf-8-sig")
        nl.to_csv(os.path.join(OUT, "32_normal_link_load.csv"), index=False, encoding="utf-8-sig")

        # ---------- 보고서
        say("## 한 페이지 요약")
        for g in ["평일", "주말"]:
            x = tc[(tc["요일유형"] == g) & (tc["경로"] == "9호선 강남 방면(→언주)")]
            say(f"- **{g} {PEAK[g]}시 9호선 강남 방면:** 평상시 혼잡도 " + ", ".join(
                f"{r['링크']} {r['평상시_혼잡도(%)']:.0f}%" for _, r in x.iterrows()) + " → 행사일 총 혼잡도 " + ", ".join(
                f"{r['행사일_총혼잡도_OD(%)']:.0f}~{r['행사일_총혼잡도_현실적상한(%)']:.0f}%" for _, r in x.iterrows()) + " (OD 기반 ~ 현실적 상한, 근사).")
        say(f"- 5호선 검증({PEAK['평일']}시 평일·{PEAK['주말']}시 주말, 공식 5% 이상 링크): 평일 MAE {err['평일']['MAE(%p)']:.1f}%p, "
            f"추정/공식 비율 중앙값 {err['평일']['비율_중앙값']:.2f} [10~90% {err['평일']['비율_하위10']:.2f}~{err['평일']['비율_상위90']:.2f}], "
            f"상관 {err['평일']['상관']:.2f} / 주말 MAE {err['주말']['MAE(%p)']:.1f}%p, 비율 {err['주말']['비율_중앙값']:.2f} "
            f"[{err['주말']['비율_하위10']:.2f}~{err['주말']['비율_상위90']:.2f}], 상관 {err['주말']['상관']:.2f}.")
        say(f"- 시간대 비율은 후보 3개 중 5호선 MAE가 가장 작은 **{chosen}**을 채택했다(37번 사전 규칙, 32_hour_share_candidates.csv).")
        say("- 5호선 추정/공식 비율의 10~90% 범위를 9호선 평상시 혼잡도의 불확실성으로 붙였다"
            + ("; 비율 중앙값이 0.8 미만이라 '보정 추정'(÷ 비율 중앙값)을 병기했다." if any(corr_needed.values()) else "."))
        say("- 판단 필요: 주말 평상시 OD는 행사일 OD에서 올림픽공원 출발분만 기준선으로 바꾼 값이다(비행사 주말 말일 없음). 다른 역의 행사 영향은 남아 있다.")

        say("\n## 1. 평상시 일 OD와 배정")
        say(f"- 평일 참조 말일 {len(refs_wd)}일 (2023~2024): {', '.join(str(pd.Timestamp(d).date()) for d in refs_wd)}")
        say("- 일 OD 합계: " + ", ".join(f"{k} {v:,.0f}명" for k, v in say_od.items()) + f". 망 밖(배정 불가) 평일 {u_wd:,.0f}명, 주말 {u_we:,.0f}명.")
        say("\n## 2. 시간대 비율 후보와 5호선 검증 (사전 규칙: 평일·주말 MAE 평균이 가장 작은 후보 채택)")
        say("| 후보 | 요일·시간 | 9호선 비율 | 5호선 비율 | 5호선 MAE (%p) | 추정/공식 비율 중앙값 [10~90%] | 상관 |")
        say("|---|---|---|---|---|---|---|")
        for _, r in cand_tab.iterrows():
            say(f"| {r['후보']}{' **(채택)**' if r['후보'] == chosen else ''} | {r['요일유형']} {PEAK[r['요일유형']]}시 | {r['9호선_비율']:.3f} | "
                f"{r['5호선_비율']:.3f} | {r['MAE(%p)']:.1f} | {r['비율_중앙값']:.2f} [{r['비율_하위10']:.2f}~{r['비율_상위90']:.2f}] | {r['상관']:.2f} |")
        say("- 채택 후보의 시간대 비율: " + "; ".join(f"{ln}호선 {g} " + ", ".join(f"{h}시 {share[ln][(g, h)]:.3f}" for h in HOURS)
                                             for ln in ["9", "5"] for g in ["평일", "주말"]))
        if any(corr_needed.values()):
            say("- 채택 후보도 5호선 비율 중앙값이 0.8 미만(" + ", ".join(f"{g} {err[g]['비율_중앙값']:.2f}" for g in err if corr_needed[g])
                + ") → 9호선 평상시 값을 5호선 비율로 나눈 '보정 추정'을 병기한다. **가정: 5호선에서 본 과소추정 비율이 9호선에도 그대로 옮겨진다.**")
        say("\n## 3. 9호선 행사일 총 혼잡도 (피크 시간)")
        say("| 요일 | 경로 | 구간(링크) | 평상시 일 통과 | 열차/시 | 평상시 [불확실성] | 평상시 보정 추정 | ΔC OD ~ 현실적 상한 | 행사일 총 혼잡도 | 행사일 총 혼잡도(보정 추정) |")
        say("|---|---|---|---|---|---|---|---|---|---|")
        for _, r in tc.iterrows():
            say(f"| {r['요일유형']} {r['피크시간']}시 | {r['경로']} | {r['구간']} ({r['링크']}) | {r['일_통과인원(평상시)']:,.0f} | {r['통과열차']} | "
                f"{r['평상시_혼잡도(%)']:.0f}% [{r['평상시_불확실성_하(%)']:.0f}~{r['평상시_불확실성_상(%)']:.0f}] | "
                f"{_pct(r['평상시_보정추정(%)'])} | +{r['ΔC_OD(%p)']:.0f} ~ +{r['ΔC_현실적상한(%p)']:.0f}%p | "
                f"{r['행사일_총혼잡도_OD(%)']:.0f}~{r['행사일_총혼잡도_현실적상한(%)']:.0f}% | "
                f"{_rng(r['평상시_보정추정(%)'] + r['ΔC_OD(%p)'], r['평상시_보정추정(%)'] + r['ΔC_현실적상한(%p)'])} |")
        xs = tc[tc["요일유형"] == "주말"]
        if len(xs):
            say("- 주말 평상시를 추석 토요일(2023-09-30) 하루로 바꾸면: " + ", ".join(
                f"{r['링크']} {r['평상시_추석토요일_민감도(%)']:.0f}%" for _, r in xs.iterrows()))
        say("\n## 4. 5호선 검증 (같은 방법 vs 공식 혼잡도)")
        say("| 요일·시간 | 링크 수 | MAE (%p) | 차이 중앙값 (%p) | 추정/공식 비율 중앙값 [10~90%] | 상관 |")
        say("|---|---|---|---|---|---|")
        for g in ["평일", "주말"]:
            e_ = err[g]
            say(f"| {g} {PEAK[g]}시 | {e_['n']} | {e_['MAE(%p)']:.1f} | {e_['차이_중앙값(%p)']:+.1f} | {e_['비율_중앙값']:.2f} "
                f"[{e_['비율_하위10']:.2f}~{e_['비율_상위90']:.2f}] | {e_['상관']:.2f} |")
        nn = near[near["시간"] == near["요일유형"].map(PEAK)]
        say("- 올림픽공원 인근·24번 구간 링크: " + "; ".join(
            f"{r['요일유형']} {r['출발역']}→{r['도착역']} 추정 {r['평상시_혼잡도(%)']:.0f}% / 공식 {r['공식_혼잡도(%)']:.0f}%"
            for _, r in nn.sort_values(["요일유형", "출발역"]).iterrows()))
        say("\n## 5. 결론")
        x = tc[(tc["요일유형"] == "평일") & (tc["경로"] == "9호선 강남 방면(→언주)")]
        say(f"- **확정:** 평상시 일 OD를 배정한 9호선 링크 통과 인원과 시각표 운행 횟수로 평상시 혼잡도를 냈다(평일 22시 "
            f"{x['링크'].iloc[0]} {x['평상시_혼잡도(%)'].iloc[0]:.0f}%).")
        say(f"- **조건부:** 시간대 비율을 {chosen}으로 근사했다. 같은 방법의 5호선 오차(비율 10~90% "
            f"{err['평일']['비율_하위10']:.2f}~{err['평일']['비율_상위90']:.2f})를 불확실성으로 붙였다.")
        say("- **확정 불가:** 9호선 공식 혼잡도가 없어 9호선 값 자체는 직접 검증할 수 없다. 주말 평상시는 비행사 주말 말일이 없어 가정에 의존한다.")
        say("\n## 6. 가정")
        say("- 정원 9호선 960명(6칸), 5호선 1,280명(8칸), 1칸 160명. 통과 열차 수는 2023판 시각표(평일 DAY, 주말 SAT), 출발 시각 기준 시간대.")
        say("- 경로 배정은 31번 망(환승 3분, 대기 무시). 승차역에서의 환승도 허용(개찰구 호선이 탄 노선과 다를 수 있음).")
        say("- 2025년 OD는 쓰지 않았다(잠긴 최종 테스트).")
        head = (f"# 32번 보고서 — 9호선 평상시 링크 부하와 행사일 총 혼잡도\n\n- 실행: `python 정기세션/scripts/pipeline/07_normal_load.py` / "
                f"걸린 시간 {time.time() - T0:.0f}초\n- 산출: 32_line9_total_congestion.csv, 32_normal_link_load.csv, 32_line5_validation.csv\n")
        with open(os.path.join(OUT, "32_report.md"), "w", encoding="utf-8") as f:
            f.write(head + "\n" + "\n".join(lines) + "\n")


    def _pct(v):
        return "-" if pd.isna(v) else f"{v:.0f}%"


    def _rng(a, b):
        return "-" if pd.isna(a) else f"{a:.0f}~{b:.0f}%"
    main()


STEPS = {"32": run_32}


if __name__ == "__main__":
    for k in (sys.argv[1:] or list(STEPS)):
        print(f"\n########## 07_normal_load.py : {k} ##########", flush=True)
        STEPS[k]()
