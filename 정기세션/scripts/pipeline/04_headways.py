# -*- coding: utf-8 -*-
"""
04 운행 횟수·공식 혼잡도·ΔL 범위(24)

단계: 24 (입력: 03 산출)
각 run_* 함수는 원본 스크립트 코드를 그대로 옮긴 것이다(경로만 common/paths.py 기준: 산출은 NEXUS_OUT 또는 outputs/).
실행: python 정기세션/scripts/pipeline/04_headways.py [단계 ...]   (단계를 빼면 이 파일의 모든 단계를 차례로)
전체 실행은 run_all.py(파일 번호 순서 = 실행 순서).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths  # noqa: E402,F401

def run_24():
    """원본: scripts/24_congestion_level.py (코드 그대로)"""
    # -*- coding: utf-8 -*-
    """
    24_congestion_level.py — Phase C 준비: 시간당 운행 횟수, 공식 혼잡도 비교, 행사일 링크 혼잡도(%) 범위

    1. 시각표 20230119판으로 올림픽공원·하류 역의 노선·방향·급행별 시간당 운행 횟수 → data/processed/headways_template.csv 채움
       - 20260901판과 차이 나는 칸 표시, 2023판 5·9호선 일·공휴일 자료 없음 → 토요일판으로 대체 표시
       - 9호선 급행 정차역은 20260901판 기준 (2023판은 무정차역에도 통과 행이 급행으로 들어 있음 → 링크 통과 열차 수 세기에는 오히려 적합)
    2. 공식 혼잡도(5호선, 상하선)로 평상시 22시 방향 비율·평상시 혼잡도 → 15번의 0.85 가정과 비교
    3. 행사일 링크 혼잡도 = 평상시 혼잡도 + ΔL / (시간당 운행 횟수 × 편성 칸수 × 160명)   [가정: 1칸 160명, 9호선 6칸, 5호선 8칸]
    4. ΔL 범위 (λ 보정 적용):
       - ΔL(개찰구 반영) = ΔB_피크 × (s − R/λ)   ← 개찰구 하차만 빼므로 실제 차내 초과 인원의 '현실적 상한'
       - ΔL(하차 없음)   = ΔB_피크 × s           ← 하류에서 아무도 내리지 않는다고 본 '최대 상한'
       실제 값은 ΔL(개찰구 반영) 이하이며, 하한은 환승 이탈(OD)을 알아야 정할 수 있다. OD가 오면 범위를 좁힌다.
    5. 쾌적도 비효용 φ(C)는 추정하지 않고 선행연구 정리 표만 남긴다.

    입력: 23b 산출물(메인 기준선 = 통일 × k, 9호선 24시 라벨 수정 후)
    실행 (프로젝트 루트에서):  python 정기세션/scripts/pipeline/04_headways.py
    """
    import glob
    import os
    import sys
    import time
    import warnings

    import numpy as np
    import pandas as pd

    T0 = time.time()
    ROOT = paths.ROOT
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from common.control import control_series  # noqa: E402
    from common.congestion import cong_at, load_congestion  # noqa: E402
    from common import propagation as cprop  # noqa: E402

    RAW, PROC, OUT, EXT = cprop.RAW, cprop.PROC, cprop.OUT, cprop.EXT
    ROUTES, ORIGIN = cprop.ROUTES, cprop.ORIGIN

    CAP_PER_CAR = 160
    CARS = {"9호선": 6, "5호선": 8}
    S_ASSUMED = 0.85
    TT23 = os.path.join(EXT, "timetable", "서울교통공사_서울 도시철도 열차운행시각표_20230119.csv")
    TT26 = os.path.join(EXT, "timetable", "서울교통공사_서울 도시철도 열차운행시각표_20260901.csv")
    HOURS = [21, 22, 23]
    PERIOD_END = pd.Timestamp("2025-12-31")
    # 경로별 '진행 방향' (시각표 방향 코드). 하남 지선은 강동까지 본선 방향(UP), 강동 이후 하남 방향(DOWN).
    DIR = {"9호선 강남 방면(→언주)": "DOWN", "9호선 반대 방면(→중앙보훈병원)": "UP", "5호선 방화 방면 본선(→방화)": "UP",
           "5호선 마천 방면(→마천)": "DOWN"}
    HANAM_BRANCH = {2550, 2551, 2552, 2553, 2554, 2562, 2563, 2564, 2565, 2566}


    def route_dir(rname, code):
        if rname.startswith("5호선 하남"):
            return "DOWN" if code in HANAM_BRANCH else "UP"
        return DIR[rname]


    # =============================================================
    # 1. 시각표
    # =============================================================
    def load_tt(path, enc):
        t = pd.read_csv(path, encoding=enc, dtype=str)
        t.columns = [c.replace("﻿", "").strip() for c in t.columns]
        for c_ in t.columns:
            t[c_] = t[c_].astype(str).str.strip().replace({"nan": np.nan})
        t = t[t["호선"].isin(["5", "9"])].copy()
        tm = t["열차출발시간"].fillna(t["열차도착시간"])
        t["hour"] = tm.str[:2].astype(float).astype("Int64")
        t.loc[t["hour"] == 0, "hour"] = 24
        t["역사코드"] = t["역사코드"].astype(int)
        return t


    def counts(t, daycode):
        x = t[t["주중주말"] == daycode]
        return x.groupby(["역사코드", "방향", "급행여부", "hour"]).size()


    def tph(cnt, code, direction, hour, express=None):
        try:
            s = cnt.xs((code, direction), level=("역사코드", "방향"))
        except KeyError:
            return 0
        if express is not None:
            s = s[s.index.get_level_values("급행여부") == express]
        return int(s[s.index.get_level_values("hour") == hour].sum())


    # =============================================================
    # 2. 공식 혼잡도 (5호선)
    # =============================================================


    def main():
        lines = []
        say = lambda s="": (print(s), lines.append(s))
        warnings.filterwarnings("ignore")
        names = cprop.build_panel(True)[1]
        segs = cprop.segment_codes(names)

        # ---------- 1. 운행 횟수
        t23 = load_tt(TT23, "utf-8-sig")
        t26 = load_tt(TT26, "cp949")
        c23 = {"평일": counts(t23, "DAY"), "주말·공휴일": counts(t23, "SAT")}
        c26 = {"평일": counts(t26, "DAY"), "주말·공휴일": counts(t26, "SAT"), "일·공휴일(2026 END)": counts(t26, "END")}
        stops26 = set(t26[(t26["호선"] == "9") & (t26["급행여부"] == "1")]["역사명"])
        say("## 1. 시간당 운행 횟수 (시각표 20230119판, 올림픽공원 출발)")
        say(f"- 2023판 요일 코드: 5·9호선 DAY/SAT만 있음 → **주말·공휴일은 토요일판으로 대체**. 2026판은 DAY/SAT/END.")
        say("- 9호선 급행 정차역(20260901판 기준): " + ", ".join(sorted(s for s in stops26 if s in {names[c].replace('(9)', '') for c in ROUTES['9호선 강남 방면(→언주)'][1] + ROUTES['9호선 반대 방면(→중앙보훈병원)'][1]})))
        say("| 노선 | 방면 | 요일유형 | 시간 | 2023 전체(급행/완행) | 2026 전체(급행/완행) | 차이 |")
        say("|---|---|---|---|---|---|---|")
        tmpl_path = os.path.join(PROC, "headways_template.csv")
        tmpl = pd.read_csv(tmpl_path, encoding="utf-8-sig", dtype=str)
        filled_before = tmpl["시간당_운행횟수"].notna() & (tmpl["시간당_운행횟수"].str.strip() != "")
        diff_cells = 0
        for i, r in tmpl.iterrows():
            rname, dt_, h = r["방면"], r["요일유형"], int(r["시간대"])
            line = ROUTES[rname][0]
            o = ORIGIN[line]
            d_ = route_dir(rname, o)
            a = tph(c23[dt_], o, d_, h); ae = tph(c23[dt_], o, d_, h, "1")
            b = tph(c26[dt_], o, d_, h); be = tph(c26[dt_], o, d_, h, "1")
            diff = a != b
            diff_cells += int(diff)
            src = (f"서울교통공사 열차운행시각표 20230119판, 올림픽공원({o}) 출발 {d_} 방향 {h}시대 출발 열차 수"
                   + (f"(급행 {ae}·완행 {a - ae})" if line == "9호선" else "")
                   + ("; 주말·공휴일=토요일판 대체" if dt_ != "평일" else "")
                   + (f"; 20260901판 {b}대(차이)" if diff else "; 20260901판 동일")
                   + ("; 강동까지 본선 방향 열차, 강동에서 하남행 환승" if rname.startswith("5호선 하남") else "")
                   + f"; 편성 {CARS[line]}칸은 가정")
            if not filled_before[i]:
                tmpl.loc[i, ["시간당_운행횟수", "편성_칸수", "출처"]] = [str(a), str(CARS[line]), src]
            say(f"| {line} | {rname} | {dt_} | {h} | {a}" + (f" ({ae}/{a - ae})" if line == "9호선" else "") + f" | {b}"
                + (f" ({be}/{b - be})" if line == "9호선" else "") + f" | {'**다름**' if diff else ''} |")
        tmpl.to_csv(tmpl_path, index=False, encoding="utf-8-sig")
        say(f"- headways_template.csv 채움 ({int((~filled_before).sum())}칸, 기존에 사람이 채운 칸 {int(filled_before.sum())}개는 그대로). "
            f"2026판과 다른 칸 {diff_cells}개.")

        # 역별 운행 횟수 (링크 용량용)
        st_rows = []
        for rname, (line, codes) in ROUTES.items():
            for code in codes:
                d_ = route_dir(rname, code)
                for dt_ in ["평일", "주말·공휴일"]:
                    for h in [20, 21, 22, 23, 24]:
                        st_rows.append({"경로": rname, "역번호": code, "역": names[code], "방향": d_, "요일유형": dt_, "시간": h,
                                        "2023_통과열차수": tph(c23[dt_], code, d_, h), "2026_정차열차수": tph(c26[dt_], code, d_, h)})
        hw = pd.DataFrame(st_rows)
        hw.to_csv(os.path.join(OUT, "24_headways_by_station.csv"), index=False, encoding="utf-8-sig")
        term = t23[(t23["역사코드"].isin([2550, 2561, 4126])) & (t23["주중주말"] == "DAY")].groupby(["역사명", "방향"])["도착역"].agg(
            lambda s: s.value_counts().index[0])
        say("- 방향 코드 확인 (2023판 평일, 역·방향별 최다 종착역): " + ", ".join(f"{a} {b}→{v}" for (a, b), v in term.items()))
        say("- 링크 용량에는 2023판 '통과 열차 수'(9호선 급행이 무정차역을 지나는 통과 행 포함)를 쓴다. 2026판은 정차 열차만 있어 무정차역에서 "
            "급행이 빠지므로 직접 비교하지 않는다(24_headways_by_station.csv).")

        # ---------- 2. 공식 혼잡도
        cong, slots = load_congestion(EXT, PERIOD_END)
        m_up = cong[(cong["역번호"] == 2561)].groupby("상하구분")[[k for k in slots if k.startswith("7시")]].mean().mean(axis=1)
        up_label = m_up.idxmax()   # 종점 마천에서 값이 있는 쪽 = 마천 출발 = 방화 방면
        dn_label = [u for u in cong["상하구분"].unique() if u != up_label][0]
        lab = {"UP": up_label, "DOWN": dn_label}
        say(f"\n## 2. 공식 혼잡도 (서울교통공사, 5호선, {cong['분기'].nunique()}개 분기 평균: {min(cong['분기'])}~{max(cong['분기'])})")
        say(f"- 상하선 판정: 종점 마천(2561) 07시대 평균 혼잡도 {m_up.round(1).to_dict()} → '{up_label}' = 마천 출발 = 방화 방면(시각표 UP)")
        rows = []
        for dt_, cdt, ttk in [("평일", "평일", "평일"), ("토요일", "토요일", "주말·공휴일"), ("일요일", "일요일", "주말·공휴일")]:
            cu, cd = cong_at(cong, 2556, up_label, cdt, 22), cong_at(cong, 2556, dn_label, cdt, 22)
            nu, nd = tph(c23[ttk], 2556, "UP", 22), tph(c23[ttk], 2556, "DOWN", 22)
            fu, fd = cu / 100 * nu * CARS["5호선"] * CAP_PER_CAR, cd / 100 * nd * CARS["5호선"] * CAP_PER_CAR
            rows.append({"요일구분": dt_, "방화방면_혼잡도(%)": cu, "마천방면_혼잡도(%)": cd, "방화방면_열차": nu, "마천방면_열차": nd,
                         "방화방면_통과인원(명/시)": fu, "마천방면_통과인원(명/시)": fd, "방화방면_비율": fu / (fu + fd)})
        dirr = pd.DataFrame(rows)
        say("| 요일 | 방화 방면 혼잡도 | 마천 방면 혼잡도 | 열차(방화/마천) | 통과 인원(방화/마천, 명/시) | 방화 방면 비율 | 15번 가정 |")
        say("|---|---|---|---|---|---|---|")
        for _, r in dirr.iterrows():
            say(f"| {r['요일구분']} | {r['방화방면_혼잡도(%)']:.1f}% | {r['마천방면_혼잡도(%)']:.1f}% | {r['방화방면_열차']}/{r['마천방면_열차']} | "
                f"{r['방화방면_통과인원(명/시)']:,.0f}/{r['마천방면_통과인원(명/시)']:,.0f} | {r['방화방면_비율']:.2f} | {S_ASSUMED} |")
        say("- 주의: 공식 혼잡도는 역을 '지나는' 열차의 차내 인원이라, 올림픽공원에서 '탄' 사람의 방향 비율과 같지 않다. 평상시 값이며 행사 인파의 "
            "방향 비율은 아니다.")
        s_off = {"평일": float(dirr.loc[0, "방화방면_비율"]), "주말": float(dirr.loc[1:2, "방화방면_비율"].mean())}

        # ---------- 3·4. ΔL 범위와 링크 혼잡도
        prop = pd.read_csv(os.path.join(OUT, "23b_propagation.csv"), encoding="utf-8-sig")
        lam = pd.read_csv(os.path.join(OUT, "23b_lambda.csv"), encoding="utf-8-sig")
        ew = pd.read_csv(os.path.join(OUT, "23b_exit_windows_v2.csv"), encoding="utf-8-sig", parse_dates=["date"])
        # 기점 피크 시간 ΔB (메인 기준선, 9호선 24시 라벨 수정 후) — 기점 두 역만 다시 계산
        print("[ΔB] 기점 피크 시간 초과 승차 계산...")
        panel, _ = cprop.build_panel(True)
        _, _, cal, ev, event_dates, _ = cprop.load_all()
        ctrl, _, _ = control_series(RAW, kind="하차")
        ctrl = ctrl[[h for h in cprop.HOURS if h in ctrl.columns]]
        sub = panel[panel["역번호"].isin([ORIGIN["9호선"], ORIGIN["5호선"]]) & (panel["kind"] == "승차")]
        ex_u, base_u, method = cprop.unified_excess(sub, cal, event_dates, ctrl)
        ex_uk = cprop.unified_k_excess(cprop.wides_of(sub), base_u, method, cal, event_dates, ctrl)
        c_ = cal.set_index("date")
        key = c_["dow"].astype(int).copy(); key[(c_["is_holiday"].astype(bool)) & (key < 5)] = 6
        sig = ew[ew["signal"].astype(bool)].copy()
        sig["주중주말"] = np.where(sig["date"].map(key) >= 5, "주말", "평일")
        sig["meth"] = sig["date"].map(method)
        sig = sig[~sig["meth"].isin(cprop.EXCL_METHODS) | (sig["주중주말"] == "평일")]
        for line in ["9호선", "5호선"]:
            e = ex_uk[(ORIGIN[line], "승차")]
            sig[f"ΔB_피크_{line}"] = [e.loc[d, int(h)] if d in e.index and int(h) in e.columns else np.nan for d, h in zip(sig["date"], sig["exit_peak_hour"])]
        say("\n## 3. 행사일 링크 혼잡도 범위 (λ 보정 적용)")
        say(f"- 가정: 1칸 정원 {CAP_PER_CAR}명, 9호선 {CARS['9호선']}칸, 5호선 {CARS['5호선']}칸. 운행 횟수는 2023판 통과 열차 수(피크 시간대).")
        say("- **범위의 의미:** 개찰구 하차율 R은 환승 이탈을 빼고 센 '하한'이므로, R을 뺀 ΔL(개찰구 반영)은 실제 차내 초과 인원의 "
            "**현실적 상한**이다. ΔL(하차 없음)은 하류에서 아무도 내리지 않는다고 본 **최대 상한**이다. 실제 값은 ΔL(개찰구 반영) 이하이며, "
            "진짜 하한은 환승 이탈을 알아야(OD) 정할 수 있다. **OD가 오면 이 범위를 좁힌다.**")
        say("- ΔB_피크 = 행사일별 퇴장 피크 시간대의 기점 초과 승차(해당 노선, 명/시)의 중앙값. R은 23b 메인(통일×k, 행사별 퇴장 구간)의 경로 "
            "누적 R을 λ로 나눈 값(λ ≥ 0.95면 그대로). s = 그 방면으로 간 비율(15번 가정 0.85, 5호선은 공식 혼잡도 비율도 병기).")
        rows = []
        for wk, plab, chday in [("평일", "평일 메인 퇴장 구간", "평일"), ("주말", "주말 메인 퇴장 구간", "주말·공휴일")]:
            sg = sig[sig["주중주말"] == wk]
            hpk = int(sg["exit_peak_hour"].median())
            for rname, (line, codes) in ROUTES.items():
                g = prop[(prop["분석"] == plab) & (prop["경로"] == rname)]
                if g.empty:
                    continue
                lam_v = lam[(lam["분석"] == plab) & (lam["노선"] == line)]["λ"].iloc[0]
                dB = float(sg[f"ΔB_피크_{line}"].median())
                opp = ("반대" in rname) or ("마천" in rname)
                s_list = [("15번 가정", (1 - S_ASSUMED) if opp else S_ASSUMED)]
                if line == "5호선":
                    so = s_off["평일" if wk == "평일" else "주말"]
                    s_list.append(("공식 혼잡도 비율", (1 - so) if opp else so))
                for slab, s_ in s_list:
                    prev = 0.0
                    terminals = {2511, 2561, 2566, 4138}   # 노선 종착역: 출발 열차가 없어 출발 기준 혼잡도·열차 수가 0
                    codes_r = ROUTES[rname][1]
                    for i, seg in enumerate(segs[rname]):
                        end_code = seg[-1]
                        link_code = codes_r[codes_r.index(end_code) - 1] if end_code in terminals else end_code
                        R = float(g.iloc[i]["누적R"])
                        Rl = max(0.0, R / lam_v if lam_v < cprop.LAMBDA_OK else R)   # 하차는 음수일 수 없음
                        seg_codes = [cc for cc in seg if cc not in terminals] or [link_code]
                        if line == "9호선":   # 9호선은 구간 직전 역도 포함 (같은 방향, 급행 통과 행 누락 보정)
                            seg_codes = [codes_r[codes_r.index(seg[0]) - 1]] + seg_codes
                        seg_n = hw[(hw["경로"] == rname) & (hw["역번호"].isin(seg_codes)) & (hw["요일유형"] == chday) & (hw["시간"] == hpk)]
                        # 구간 안에서 중간 종착 열차가 없으므로 구간 통과 열차 수 = 구간 역 중 최댓값
                        # (2023판 토요일에는 9호선 급행 무정차역 일부(삼성중앙·언주)에 통과 행이 빠져 있어 그 역만 세면 과소 집계됨)
                        n_tr = int(seg_n["2023_통과열차수"].max()) if len(seg_n) else 0
                        n_end = int(seg_n[seg_n["역번호"] == link_code]["2023_통과열차수"].sum())
                        cap = n_tr * CARS[line] * CAP_PER_CAR
                        L_hi, L_gate = dB * s_, max(0.0, dB * (s_ - Rl))
                        c0 = np.nan
                        if line == "5호선":
                            dirc = route_dir(rname, link_code)
                            if wk == "평일":
                                c0 = cong_at(cong, link_code, lab[dirc], "평일", hpk)
                            else:
                                c0 = np.nanmean([cong_at(cong, link_code, lab[dirc], d, hpk) for d in ["토요일", "일요일"]])
                        rows.append({"요일": wk, "피크시간": hpk, "경로": rname, "구간": cprop.seg_label(names, seg), "구간끝역": names[end_code],
                                     "용량·평상시혼잡도_기준역": names[link_code] + (" (종착역 직전 출발 링크)" if link_code != end_code else ""),
                                     "방향비율_출처": slab, "s": s_, "ΔB_피크(명/시)": dB, "λ": lam_v, "누적R": R, "누적R/λ": Rl,
                                     "ΔL_개찰구반영(명/시)": L_gate, "ΔL_하차없음(명/시)": L_hi, "시간당_통과열차": n_tr, "시간당_용량(명)": cap,
                                     "ΔC_개찰구반영(%p)": L_gate / cap * 100 if cap else np.nan,
                                     "ΔC_하차없음(%p)": L_hi / cap * 100 if cap else np.nan, "평상시_혼잡도(%)": c0,
                                     "행사일_혼잡도_현실적상한(%)": c0 + L_gate / cap * 100 if cap else np.nan,
                                     "행사일_혼잡도_최대상한(%)": c0 + L_hi / cap * 100 if cap else np.nan,
                                     "R/λ>s로_0처리": (s_ - Rl) < 0, "R_음수_0처리": R < 0,
                                     "기준역_통과열차(보정 전)": n_end, "통과열차_보정": n_end != n_tr})
        ll = pd.DataFrame(rows)
        ll.to_csv(os.path.join(OUT, "24_link_congestion.csv"), index=False, encoding="utf-8-sig")
        for wk in ["평일", "주말"]:
            x = ll[(ll["요일"] == wk) & (ll["방향비율_출처"] == "15번 가정")]
            say(f"\n### {wk} (퇴장 피크 {int(x['피크시간'].iloc[0])}시대, 방향 비율 15번 가정)")
            say("| 경로 | 구간 | ΔB_피크 | R/λ | ΔL 현실적 상한 ~ 최대 상한 (명/시) | 열차/시 | ΔC (%p) | 평상시 혼잡도 | 행사일 혼잡도 범위 |")
            say("|---|---|---|---|---|---|---|---|---|")
            for _, r in x.iterrows():
                c0 = "자료 없음(9호선)" if pd.isna(r["평상시_혼잡도(%)"]) else f"{r['평상시_혼잡도(%)']:.0f}%"
                rng = "-" if pd.isna(r["평상시_혼잡도(%)"]) else f"{r['행사일_혼잡도_현실적상한(%)']:.0f}~{r['행사일_혼잡도_최대상한(%)']:.0f}%"
                say(f"| {r['경로']} | {r['구간']} | {r['ΔB_피크(명/시)']:,.0f} | {r['누적R/λ']:.3f} | {r['ΔL_개찰구반영(명/시)']:,.0f} ~ "
                    f"{r['ΔL_하차없음(명/시)']:,.0f} | {r['시간당_통과열차']} | +{r['ΔC_개찰구반영(%p)']:.0f} ~ +{r['ΔC_하차없음(%p)']:.0f} | {c0} | {rng} |")
        so = ll[(ll["방향비율_출처"] == "공식 혼잡도 비율")]
        if len(so):
            say("\n- 5호선 방향 비율을 공식 혼잡도 비율로 바꾸면 (경로 첫 구간): " + "; ".join(
                f"{r['요일']} {r['경로'].split(' ')[1]} s={r['s']:.2f} → ΔC +{r['ΔC_개찰구반영(%p)']:.0f}~+{r['ΔC_하차없음(%p)']:.0f}%p"
                for _, r in so.groupby(["요일", "경로"], sort=False).head(1).iterrows()))

        # ---------- 5. φ(C) 선행연구 정리 (값은 원문 확인 전 기재하지 않음)
        say("\n## 4. 쾌적도 비효용 φ(C) — 선행연구 정리 (추정하지 않음)")
        say("| 구분 | 내용 | 수치 상태 |")
        say("|---|---|---|")
        say("| 서울교통공사 혼잡도 정의 | 정원 대비 승차 인원(%), 좌석만 모두 찼을 때 34% (공공데이터포털 15071311 설명) | 확인됨 |")
        say("| 현재 프로젝트 함수 (15번) | C ≤ 34%: (C/34)^0.7, C > 34%: 1 + 2.5·((C−34)/66)^1.8 | 프로젝트 자체 설정, 문헌 근거 미확인 |")
        say("| 혼잡 시간가치 배수 메타분석 (Wardman & Whelan, 2011, Transport Reviews) | 부하율·착석/입석별 시간 가중치 | 원문 확인 후 기재 |")
        say("| 대중교통 혼잡 비용 리뷰 (Li & Hensher, 2011, Transport Policy) | 혼잡 단계별 승객 비효용 | 원문 확인 후 기재 |")
        say("| 혼잡의 통행 시간 비효용 (Tirachini, Hensher & Rose, 2013, Transportation Research A) | 차내 밀도와 비효용 관계 | 원문 확인 후 기재 |")
        say("- 문헌 수치는 원문을 확인하기 전에는 적지 않았다(잘못된 수치가 보고서에 들어가는 것을 막기 위함).")

        say("\n## 5. 결론")
        x = ll[(ll["요일"] == "평일") & (ll["방향비율_출처"] == "15번 가정") & (ll["경로"] == "9호선 강남 방면(→언주)")]
        if len(x):
            f, l_ = x.iloc[0], x.iloc[-1]
            say(f"- **확정:** 올림픽공원 출발 시간당 운행 횟수는 2023판 시각표로 셌다(평일 22시 9호선 강남 방면 {f['시간당_통과열차']}대). "
                f"행사 피크 시간 9호선 강남 방면 첫 구간의 초과 부하는 시간당 {f['ΔL_개찰구반영(명/시)']:,.0f}~{f['ΔL_하차없음(명/시)']:,.0f}명, "
                f"열차 정원 대비 +{f['ΔC_개찰구반영(%p)']:.0f}~+{f['ΔC_하차없음(%p)']:.0f}%p다(방향 비율 0.85 가정).")
            say(f"- **조건부:** 언주까지 가도 개찰구 하차로 줄어드는 몫이 작아(R/λ {l_['누적R/λ']:.3f}) 현실적 상한이 거의 그대로 유지된다. "
                "실제 값은 환승 이탈(석촌·종합운동장·선정릉 등)만큼 더 낮다.")
        say("- **확정 불가:** 9호선 평상시 혼잡도는 공식 통계(1~8호선)에 없어 행사일 '총' 혼잡도(%)는 5호선만 냈다. 하한은 OD 전까지 정할 수 없다. "
            "방향 비율 s(행사 인파)는 관측값이 없어 가정이다.")
        say("\n## 6. 남은 한계")
        say("- 시각표는 2023-01-19판 하나로 3년을 대표했다. 2026판과 다른 칸은 1절 표에 표시했다.")
        say("- 편성 칸수(9호선 6칸, 5호선 8칸)와 1칸 160명은 가정이다.")
        say("- ΔB_피크는 행사일별 피크 시간 값의 중앙값이고, R은 퇴장 구간 전체 합으로 추정한 비율을 피크 시간에 그대로 적용했다.")
        say("- ΔL(하차 없음)은 하류 역의 초과 승차(행사장 근처 다른 역에서 탄 인파)를 더하지 않았다.")
        say("- 5호선 방화·하남은 강동에서 갈라지는데, 행사 인파를 두 지선에 나눌 근거가 없어 각 경로에 같은 ΔB를 줬다(각각 상한).")
        say("\n## 7. 지시와 다르게 / 지시에 없어 정한 부분")
        say("- 지시의 '하한 = 개찰구 하차 반영, 상한 = 하차 없음'은 뜻을 바로잡아 '현실적 상한 / 최대 상한'으로 표기했다. 개찰구 하차율 R이 "
            "환승 이탈을 빼고 센 하한이라, 그것을 뺀 ΔL은 실제 값보다 크거나 같기 때문이다. 계산식은 지시와 같다.")
        say("- λ 보정은 개찰구 하차 비율(R)에 적용했다(R/λ). ΔB 자체의 평균은 측정오차로 편향되지 않으므로 보정하지 않았다.")
        say("- 링크 혼잡도에는 방향 비율 s가 필요해 15번 가정(0.85)을 메인으로 쓰고, 5호선은 공식 혼잡도 비율을 병기했다.")
        say("- 주말 평상시 혼잡도는 공식 통계 토요일·일요일 평균, 주말 운행 횟수는 2023판 토요일판이다.")
        say("- 노선 종착역(방화·마천·하남검단산·중앙보훈병원)에서 끝나는 구간은 출발 열차가 없어, 용량과 평상시 혼잡도를 종착역 직전 역의 출발 링크로 잡았다.")
        say("- 누적 R이 음수인 구간(노이즈)은 하차 0으로 보고 R/λ를 0으로 잘랐다(24_link_congestion.csv의 R_음수_0처리).")
        say("- 구간 용량의 시간당 열차 수는 구간 안 역들의 2023판 통과 열차 수 중 최댓값이다. 2023판 토요일 시각표는 9호선 급행 무정차역 "
            "삼성중앙·언주에 급행 통과 행이 빠져 있어(평일판에는 있음) 그 역만 세면 절반으로 과소 집계되기 때문이다(통과열차_보정 열).")
        head = (f"# 24번 보고서 — Phase C 준비: 운행 횟수, 공식 혼잡도, 행사일 링크 혼잡도 범위\n\n"
                f"- 실행: `python 정기세션/scripts/pipeline/04_headways.py`\n- 걸린 시간: {time.time() - T0:.0f}초\n"
                f"- {cprop.MAIN_DEF}\n")
        with open(os.path.join(OUT, "24_report.md"), "w", encoding="utf-8") as f:
            f.write(head + "\n" + "\n".join(lines) + "\n")
        print(f"\n저장: outputs/24_report.md, 24_link_congestion.csv, 24_headways_by_station.csv, data/processed/headways_template.csv "
              f"({time.time() - T0:.0f}초)")
    main()


STEPS = {"24": run_24}


if __name__ == "__main__":
    for k in (sys.argv[1:] or list(STEPS)):
        print(f"\n########## 04_headways.py : {k} ##########", flush=True)
        STEPS[k]()
