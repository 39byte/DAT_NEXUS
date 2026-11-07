# -*- coding: utf-8 -*-
"""
08 관심 구간(38)과 이탈 비율 안정화(39)

단계: 38, 39 (입력: 04·06·07 산출)
각 run_* 함수는 원본 스크립트 코드를 그대로 옮긴 것이다(경로만 common/paths.py 기준: 산출은 NEXUS_OUT 또는 outputs/).
실행: python 정기세션/scripts/pipeline/08_corridor.py [단계 ...]   (단계를 빼면 이 파일의 모든 단계를 차례로)
전체 실행은 run_all.py(파일 번호 순서 = 실행 순서).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths  # noqa: E402,F401

def run_38():
    """원본: scripts/38_study_corridor.py (코드 그대로)"""
    # -*- coding: utf-8 -*-
    """
    38_study_corridor.py — 관심 구간 확정과 구간 안 이탈 구조 (v5 0절·38번)

    1. 관심 구간: 31번 경로를 9호선 개화, 5호선 방화까지 확장. 링크별 행사일 혼잡도 증가분(OD 메인)
       ΔC = ΔB_피크(24번, 평일 22시·주말 퇴장 피크) × f_링크 / (그 시간 링크 통과 열차 × 1편성 정원) × 100.
       f_링크 = 링크 초과 / 기점 노선 일 초과 (2023~2024 구조 추정 9일 합산, CI는 행사일 재추출).
       규칙(0절): 평일 또는 주말 ΔC ≥ +3%p 인 링크가 기점부터 이어지는 데까지가 관심 구간.
       9호선 반대 방면·5호선 하남·마천 방면은 최대 ΔC를 확인해 제외 여부만 적는다.
    2. 구간 안 역별 이탈(기점 노선 초과 대비): 개찰구 하차, 노선별 환승 이탈. 5↔9 환승(여의도)은 별도 행.
    3. 올림픽공원 5↔9 기점 귀속: 승차 개찰구 호선과 최단 경로상 실제 탑승 노선이 다른 비율(망 모형 기준)을
       행사일 초과 OD와 비행사 말일 OD로 나눠 내고, 패널 5/9호선 ΔB 배분의 오차 크기를 낸다.

    입력: 31_station_flows_by_day.csv, 31_event_excess_od_pairs.csv, 24_link_congestion.csv, 32_normal_link_load.csv,
          station_od_monthend_all.parquet, 시각표 20230119판
    실행 (프로젝트 루트):  python 정기세션/scripts/pipeline/08_corridor.py
    """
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
    from common.network import Network, load_timetable  # noqa: E402

    PROC = os.path.join(ROOT, "data", "processed")
    OUT = paths.OUT
    TT23 = os.path.join(ROOT, "data", "external", "timetable", "서울교통공사_서울 도시철도 열차운행시각표_20230119.csv")
    CAP = {"9": 6 * 160, "5": 8 * 160}
    THRESH = 3.0
    N_BOOT, SEED = 1000, 42
    ORIGIN_NAME = "올림픽공원(한국체대)"
    MAIN = {"9호선 강남 방면(→언주)": "9", "5호선 방화 방면 본선(→방화)": "5"}
    SIDE = {"9호선 반대 방면(→중앙보훈병원)": "9", "5호선 하남 방면 지선(→하남검단산)": "5", "5호선 마천 방면(→마천)": "5"}
    LINE_NAME = {"9": "9호선", "5": "5호선"}
    DAYCODE = {"평일": "DAY", "주말": "SAT"}


    def boot_ratio(df, num, den, rng):
        dates = df["date"].unique()
        by = {d: (df.loc[df["date"] == d, num].sum(), df.loc[df["date"] == d, den].sum()) for d in dates}
        bs = []
        for _ in range(N_BOOT):
            pick = rng.choice(dates, size=len(dates), replace=True)
            n_, d_ = sum(by[p][0] for p in pick), sum(by[p][1] for p in pick)
            bs.append(n_ / d_ if d_ else np.nan)
        return np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)


    def main():
        warnings.filterwarnings("ignore")
        lines = []
        say = lambda s="": (print(s), lines.append(s))
        rng = np.random.default_rng(SEED)
        fl = pd.read_csv(os.path.join(OUT, "31_station_flows_by_day.csv"), parse_dates=["date"])
        dev = fl[fl["용도"] == "구조"]
        l24 = pd.read_csv(os.path.join(OUT, "24_link_congestion.csv"))
        l24 = l24[l24["방향비율_출처"] == "15번 가정"]
        nl = pd.read_csv(os.path.join(OUT, "32_normal_link_load.csv"))
        peak = l24.groupby("요일")["피크시간"].first().to_dict()
        dB = {(r["요일"], r["경로"].split(" ")[0]): r["ΔB_피크(명/시)"] for _, r in l24.drop_duplicates(["요일", "경로"]).iterrows()}

        # ---------- 1. 링크별 증가분
        rows = []
        for rname, ln in {**MAIN, **SIDE}.items():
            for wk in ["평일", "주말"]:
                x = dev[(dev["경로"] == rname) & (dev["요일유형"] == wk)]
                if x.empty:
                    continue
                stops = x.drop_duplicates("순서").sort_values("순서")[["순서", "역"]].to_numpy().tolist()
                prev = "올림픽공원"
                E_tot = x.drop_duplicates("date")["기점노선_초과E"].sum()
                h = int(peak[wk])
                for k, st in stops:
                    xs = x[x["순서"] == k]
                    f = xs["유입"].sum() / E_tot
                    lo, hi = boot_ratio(xs.assign(E=xs["기점노선_초과E"]), "유입", "E", rng)
                    tr = nl[(nl["요일유형"] == wk) & (nl["호선"].astype(str) == ln) & (nl["출발역"] == prev) & (nl["도착역"] == st)
                            & (nl["시간"] == h)]
                    n_tr = int(tr["통과열차"].iloc[0]) if len(tr) else 0
                    c0 = float(tr["평상시_혼잡도(%)"].iloc[0]) if len(tr) else np.nan
                    dl = dB[(wk, LINE_NAME[ln])] * f
                    cap = n_tr * CAP[ln]
                    rows.append({"경로": rname, "요일유형": wk, "피크시간": h, "순서": k, "링크": f"{prev}→{st}", "출발역": prev, "도착역": st,
                                 "남은비율_f": f, "f_CI95_하": lo, "f_CI95_상": hi, "ΔB_피크(명/시)": dB[(wk, LINE_NAME[ln])],
                                 "ΔL_OD(명/시)": dl, "통과열차": n_tr, "ΔC_OD(%p)": dl / cap * 100 if cap else np.nan,
                                 "ΔC_CI_하(%p)": dB[(wk, LINE_NAME[ln])] * lo / cap * 100 if cap else np.nan,
                                 "ΔC_CI_상(%p)": dB[(wk, LINE_NAME[ln])] * hi / cap * 100 if cap else np.nan, "평상시_혼잡도(%)": c0})
                    prev = st
        lk = pd.DataFrame(rows)
        wide = lk.pivot_table(index=["경로", "순서", "링크"], columns="요일유형", values=["남은비율_f", "ΔC_OD(%p)"]).reset_index()
        wide.columns = [" ".join(c).strip() if isinstance(c, tuple) else c for c in wide.columns]
        wide = wide.sort_values(["경로", "순서"])
        wide["최대_ΔC(%p)"] = wide[["ΔC_OD(%p) 평일", "ΔC_OD(%p) 주말"]].max(axis=1)
        wide["기준_이상"] = wide["최대_ΔC(%p)"] >= THRESH
        inc = []
        for rname, g in wide.groupby("경로", sort=False):
            run = True
            for ok in g["기준_이상"]:
                run = run and bool(ok)
                inc.append(run)
        wide["관심구간_포함"] = inc
        corr = lk.merge(wide[["경로", "순서", "최대_ΔC(%p)", "관심구간_포함"]], on=["경로", "순서"])
        corr.to_csv(os.path.join(OUT, "38_study_corridor.csv"), index=False, encoding="utf-8-sig")
        ends = {r: g[g["관심구간_포함"]]["링크"].iloc[-1] if g["관심구간_포함"].any() else "(없음)"
                for r, g in wide.groupby("경로", sort=False)}

        # ---------- 2. 구간 안 역별 이탈
        erows = []
        for rname, ln in MAIN.items():
            last = wide[(wide["경로"] == rname) & wide["관심구간_포함"]]["순서"].max()
            for wk in ["평일", "주말"]:
                x = dev[(dev["경로"] == rname) & (dev["요일유형"] == wk) & (dev["순서"] <= last + 1)]
                E_tot = x.drop_duplicates("date")["기점노선_초과E"].sum()
                for (k, st), xs in x.groupby(["순서", "역"]):
                    byl = defaultdict(float)
                    for s_ in xs["환승_노선별"].fillna(""):
                        for part in filter(None, str(s_).split(";")):
                            l_, v = part.rsplit(":", 1)
                            byl[l_] += float(v)
                    g_ = xs["개찰구_하차"].sum() / E_tot
                    lo, hi = boot_ratio(xs.assign(t=xs["개찰구_하차"] + xs["환승_이탈"], E=xs["기점노선_초과E"]), "t", "E", rng)
                    other = {l_: v for l_, v in byl.items() if l_ not in ("5", "9")}
                    r59 = sum(v for l_, v in byl.items() if l_ in ("5", "9"))
                    base = {"경로": rname, "요일유형": wk, "순서": k, "역": st, "관심구간_안": k <= last}
                    erows.append(base | {"구분": "개찰구 하차·다른 노선 환승", "개찰구_하차비율": g_,
                                         "환승_이탈비율": sum(other.values()) / E_tot,
                                         "노선별_환승": ", ".join(f"{_ln(l_)} {v / E_tot:.1%}" for l_, v in sorted(other.items(), key=lambda kv: -kv[1])
                                                             if abs(v / E_tot) >= 0.002),
                                         "전체_이탈비율": (xs["개찰구_하차"].sum() + xs["환승_이탈"].sum()) / E_tot, "전체_CI95_하": lo, "전체_CI95_상": hi})
                    if r59:
                        erows.append(base | {"구분": "5↔9 환승", "개찰구_하차비율": np.nan, "환승_이탈비율": r59 / E_tot,
                                             "노선별_환승": f"{_ln('5' if ln == '9' else '9')} {r59 / E_tot:.1%}", "전체_이탈비율": r59 / E_tot})
        ex = pd.DataFrame(erows)
        ex.to_csv(os.path.join(OUT, "38_corridor_exits.csv"), index=False, encoding="utf-8-sig")

        # ---------- 3. 올림픽공원 5↔9 기점 귀속
        tt = load_timetable(TT23)
        nets = {wk: Network(tt, DAYCODE[wk]) for wk in DAYCODE}   # 기점 환승 허용
        pairs = pd.read_csv(os.path.join(OUT, "31_event_excess_od_pairs.csv"), parse_dates=["date"])
        pairs = pairs[pairs["용도"] == "구조"]
        cal = pd.read_csv(os.path.join(PROC, "calendar.csv"), parse_dates=["date"])
        ev = pd.read_csv(os.path.join(PROC, "events_all_v2.csv"), parse_dates=["date"])
        excl = pd.to_datetime(pd.read_csv(os.path.join(PROC, "excluded_dates.csv"))["date"])
        key, eve = group_keys(cal), holiday_eves(cal)
        od = pd.read_parquet(os.path.join(PROC, "od", "station_od_monthend_all.parquet"))
        od = od[(od["date"] <= "2024-12-31") & (od["승차_역"] == ORIGIN_NAME)]
        base_events = set(ev["date"]) | set(excl)
        refs = [d for d in od["date"].unique() if d not in base_events and not bool(eve.get(d, False))]
        att = []
        for wk in ["평일", "주말"]:
            net = nets[wk]
            for kind, src_df in [("행사일 초과", pairs[pairs["요일유형"] == wk].rename(columns={"초과": "n"})),
                                 ("비행사 말일", od[od["date"].isin([d for d in refs if (key.get(d, 0) >= 5) == (wk == "주말")] or refs)]
                                  .rename(columns={"총_승객수": "n"}))]:
                for L in ["9호선", "5호선"]:
                    x = src_df[src_df["승차_호선"] == L].groupby(["하차_호선", "하차_역"])["n"].sum()
                    src = (L[0], "올림픽공원")
                    sp = net.shortest(src)
                    dem = defaultdict(float)
                    for (dl, dn), v in x.items():
                        node = net.dest_node(dl, dn, sp[0])
                        if node is not None and node[1] != "올림픽공원":
                            dem[node] += v
                    _, trans, _, _ = net.assign(src, dem, sp)
                    other = ("5" if L[0] == "9" else "9", "올림픽공원")
                    t = trans.get((src, other), 0.0)
                    tot = sum(dem.values())
                    att.append({"요일유형": wk, "구분": kind, "개찰구_호선": L, "배정_인원": tot, "다른_노선으로_탑승": t,
                                "비율": t / tot if tot else np.nan, "참조일수": int(src_df["date"].nunique())})
        at = pd.DataFrame(att)
        at.to_csv(os.path.join(OUT, "38_origin_attribution.csv"), index=False, encoding="utf-8-sig")
        shift = []
        for wk in ["평일", "주말"]:
            a = at[(at["요일유형"] == wk) & (at["구분"] == "행사일 초과")].set_index("개찰구_호선")
            e9, e5 = a.loc["9호선", "배정_인원"], a.loc["5호선", "배정_인원"]
            t95, t59 = a.loc["9호선", "다른_노선으로_탑승"], a.loc["5호선", "다른_노선으로_탑승"]
            shift.append({"요일유형": wk, "9호선_개찰구_초과": e9, "9호선_실제탑승_초과": e9 - t95 + t59, "5호선_개찰구_초과": e5,
                          "5호선_실제탑승_초과": e5 - t59 + t95})
        sh = pd.DataFrame(shift)

        # ---------- 보고서
        say("## 한 페이지 요약")
        for rname in MAIN:
            w_ = wide[wide["경로"] == rname]
            say(f"- **{rname.split('(')[0].strip()} 관심 구간:** 올림픽공원 → {ends[rname].split('→')[-1]} "
                f"(마지막 포함 링크 {ends[rname]}, 평일 {w_[w_['링크'] == ends[rname]]['ΔC_OD(%p) 평일'].iloc[0]:+.1f}%p, "
                f"주말 {w_[w_['링크'] == ends[rname]]['ΔC_OD(%p) 주말'].iloc[0]:+.1f}%p). 첫 링크 증가분 평일 "
                f"{w_['ΔC_OD(%p) 평일'].iloc[0]:+.1f}%p, 주말 {w_['ΔC_OD(%p) 주말'].iloc[0]:+.1f}%p.")
        main_links = set(wide[wide["경로"].isin(MAIN)]["링크"])
        for r in SIDE:
            w_ = wide[(wide["경로"] == r) & ~wide["링크"].isin(main_links)]   # 본선과 같이 쓰는 링크(올림픽공원~강동)는 본선에서 판단
            own_inc = w_[w_["관심구간_포함"]] if w_["순서"].min() == 1 else w_[w_["기준_이상"] & (w_["순서"] == w_["순서"].min())]
            mx = w_["최대_ΔC(%p)"].max()
            if mx < THRESH:
                say(f"- {r.split('(')[0].strip()}(본선과 겹치지 않는 링크): 최대 {mx:+.1f}%p → 행사 영향 미미, 관심 구간에서 제외.")
            else:
                inc_l = w_[w_["관심구간_포함"]]["링크"].tolist()
                say(f"- **{r.split('(')[0].strip()}:** 최대 {mx:+.1f}%p로 +3%p 이상 → 규칙대로 관심 구간에 넣음 ({', '.join(inc_l)}). "
                    "v5 0절의 예상(0~1%)과 다르지만 규칙대로 포함한다(팀 결정).")
        for rname in MAIN:
            top = ex[(ex["경로"] == rname) & ex["관심구간_안"] & (ex["구분"] != "5↔9 환승") & (ex["요일유형"] == "평일")].nlargest(4, "전체_이탈비율")
            say(f"- {rname.split('(')[0].strip()} 평일 이탈 상위(기점 초과 대비): " + ", ".join(
                f"{r['역']} {r['전체_이탈비율']:.0%}" for _, r in top.iterrows()))
        a9 = at[(at["구분"] == "행사일 초과") & (at["개찰구_호선"] == "9호선")]
        a5 = at[(at["구분"] == "행사일 초과") & (at["개찰구_호선"] == "5호선")]
        say(f"- 올림픽공원 기점 귀속(망 모형): 행사일 초과 중 9호선 개찰구 → 5호선 탑승 평일 {a9.iloc[0]['비율']:.1%}·주말 {a9.iloc[1]['비율']:.1%}, "
            f"5호선 개찰구 → 9호선 탑승 평일 {a5.iloc[0]['비율']:.1%}·주말 {a5.iloc[1]['비율']:.1%}.")
        say("- 5호선 올림픽공원→둔촌동→강동은 마천 지선 열차만 다녀 22시 시간당 3대(강동부터 본선 8대)라 증가분이 크다. 24번은 구간 안 "
            "최대 열차 수(강동 8대)로 용량을 잡아 이 링크를 낮게 봤다. 링크별 실제 통과 열차 수 기준 값을 메인으로 한다(팀 결정).")
        say("- 기점 귀속은 망 모형 추정(최단 시간 경로)이라 관측이 아니다. 행사일 주말 9호선 개찰구의 29%가 5호선 탑승으로 나오는 것은 "
            "개찰구 선택을 무시한 상한에 가깝다고 본다(조건부).")

        say(f"\n## 1. 관심 구간 (규칙: 평일 또는 주말 ΔC ≥ +{THRESH:.0f}%p 인 링크가 기점부터 이어지는 데까지; 피크 평일 {peak['평일']}시·주말 {peak['주말']}시)")
        for rname in {**MAIN, **SIDE}:
            w_ = wide[wide["경로"] == rname]
            show = w_[w_["관심구간_포함"] | (w_["순서"] <= (w_[w_["관심구간_포함"]]["순서"].max() if w_["관심구간_포함"].any() else 0) + 2)]
            say(f"\n### {rname}")
            say("| 링크 | 남은 비율 평일 | 남은 비율 주말 | ΔC 평일 (%p) | ΔC 주말 (%p) | 관심 구간 |")
            say("|---|---|---|---|---|---|")
            for _, r in show.iterrows():
                say(f"| {r['링크']} | {r['남은비율_f 평일']:.2f} | {r['남은비율_f 주말']:.2f} | {r['ΔC_OD(%p) 평일']:+.1f} | "
                    f"{r['ΔC_OD(%p) 주말']:+.1f} | {'포함' if r['관심구간_포함'] else '-'} |")
            rest = w_[~w_["관심구간_포함"]]
            if len(rest):
                say(f"- 관심 구간 밖 {len(rest)}개 링크: 행사 영향 미미(최대 {rest['최대_ΔC(%p)'].max():+.1f}%p" +
                    (", +3%p 이상이지만 구간이 끊긴 뒤라 제외" if rest["기준_이상"].any() else "") + ").")

        say("\n## 2. 관심 구간 안 역별 이탈 (기점 노선 초과 대비, 2023~2024 9일)")
        say("| 경로 | 요일 | 역 | 구분 | 개찰구 하차 | 다른 노선 환승 | 노선별 환승 | 전체 이탈 [CI] |")
        say("|---|---|---|---|---|---|---|---|")
        for _, r in ex[ex["관심구간_안"] & ((ex["전체_이탈비율"].abs() >= 0.01) | (ex["구분"] == "5↔9 환승"))].iterrows():
            ci = f" [{r['전체_CI95_하']:.1%}~{r['전체_CI95_상']:.1%}]" if pd.notna(r.get("전체_CI95_하")) else ""
            say(f"| {r['경로'].split('(')[0].strip()} | {r['요일유형']} | {r['역']} | {r['구분']} | "
                f"{_p(r['개찰구_하차비율'])} | {r['환승_이탈비율']:.1%} | "
                f"{r['노선별_환승']} | {r['전체_이탈비율']:.1%}{ci} |")

        say("\n## 3. 올림픽공원 5↔9 기점 귀속 (승차 개찰구 호선 ≠ 실제 탑승 노선)")
        say("| 요일 | 구분 | 개찰구 호선 | 배정 인원 | 다른 노선으로 탑승 | 비율 |")
        say("|---|---|---|---|---|---|")
        for _, r in at.iterrows():
            say(f"| {r['요일유형']} | {r['구분']} | {r['개찰구_호선']} | {r['배정_인원']:,.0f} | {r['다른_노선으로_탑승']:,.0f} | {r['비율']:.1%} |")
        say("- 패널 ΔB 배분 영향(행사일 초과 합, 구조 추정일 합산): " + "; ".join(
            f"{r['요일유형']} 9호선 개찰구 {r['9호선_개찰구_초과']:,.0f} → 실제 탑승 {r['9호선_실제탑승_초과']:,.0f} "
            f"({(r['9호선_실제탑승_초과'] / r['9호선_개찰구_초과'] - 1):+.1%}), 5호선 {r['5호선_개찰구_초과']:,.0f} → "
            f"{r['5호선_실제탑승_초과']:,.0f} ({(r['5호선_실제탑승_초과'] / r['5호선_개찰구_초과'] - 1):+.1%})" for _, r in sh.iterrows()))
        say("- 실제 탑승 노선은 관측이 아니라 망 모형(최단 시간, 환승 3분)의 추정이다. 31번 메인 배정은 승차 호선 고정이므로 이 비율만큼 노선 간 배분 오차가 있을 수 있다.")
        say("\n## 4. 가정")
        say(f"- ΔC는 31번 f를 24번 ΔB_피크에 곱하고 32번 링크 통과 열차 수(2023판)로 나눈 값이다. 정원 9호선 {CAP['9']}명, 5호선 {CAP['5']}명.")
        say("- 관심 구간은 기점에서 이어진 링크만 센다. 중간에 기준 밑으로 떨어졌다가 다시 올라가는 링크는 넣지 않는다.")
        head = (f"# 38번 보고서 — 관심 구간 확정과 구간 안 이탈 구조\n\n- 실행: `python 정기세션/scripts/pipeline/08_corridor.py` / 걸린 시간 "
                f"{time.time() - T0:.0f}초\n- 산출: 38_study_corridor.csv, 38_corridor_exits.csv, 38_origin_attribution.csv\n")
        with open(os.path.join(OUT, "38_report.md"), "w", encoding="utf-8") as f:
            f.write(head + "\n" + "\n".join(lines) + "\n")


    def _p(v):
        return "" if pd.isna(v) else f"{v:.1%}"


    def _ln(l_):
        return f"{l_}호선" if str(l_).isdigit() else str(l_)
    main()


def run_39():
    """원본: scripts/39_exit_shrinkage.py (코드 그대로)"""
    # -*- coding: utf-8 -*-
    """
    39_exit_shrinkage.py — 이탈 비율 안정화: 행사일(9일) 추정과 평상시(비행사 말일) 추정 비교·수축 (v5 39번)

    - 역별 이탈 비율 r = (그 역 개찰구 하차 + 그 역에서 다른 노선 환승) / 기점 노선 일 승차(행사일은 초과분).
      관심 구간(38번) 역만 본다. 경로 배정은 31번과 같다(승차 호선 고정, 시각표 20230119판, 환승 3분).
    - 행사일: 31번 구조 추정 9일, CI는 행사일 재추출. 평상시: 올림픽공원 출발 비행사 말일 OD(평일 17일, 2023~2025),
      주말은 비행사 주말 말일이 1일(추석)뿐이라 비행사 말일 전체를 합쳐 쓴다(31번과 같은 가정). CI는 말일 재추출.
    - 판단 규칙(사전 고정): 관심 구간 역 중 '평상시 비율이 행사일 CI 안'인 역이 80% 이상
        → 수축 추정(분산 역수 가중 평균)을 메인. 아니면 행사일 추정 유지, 평상시는 '행선지 정보 없는 행사' 기본값.
    - 2025 확인용 6일: 채택 추정의 CI 안에 2025 비율이 드는 역의 비율(한 번만 비교, 규칙 변경 없음).
    실행 (프로젝트 루트):  python 정기세션/scripts/pipeline/08_corridor.py
    """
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
    from common.network import Network, load_timetable  # noqa: E402

    PROC = os.path.join(ROOT, "data", "processed")
    OUT = paths.OUT
    TT23 = os.path.join(ROOT, "data", "external", "timetable", "서울교통공사_서울 도시철도 열차운행시각표_20230119.csv")
    ORIGIN_NAME = "올림픽공원(한국체대)"
    MAIN = {"9호선 강남 방면(→언주)": "9호선", "5호선 방화 방면 본선(→방화)": "5호선"}
    DAYCODE = {"평일": "DAY", "주말": "SAT"}
    CAP = {"9호선": 960, "5호선": 1280}
    RULE = 0.8
    N_BOOT, SEED = 1000, 42


    def boot(per_day, rng):
        """per_day: DataFrame(date, x, E). 합산 비율과 재추출 분포."""
        g = per_day.groupby("date")[["x", "E"]].sum()
        r = g["x"].sum() / g["E"].sum()
        idx = np.arange(len(g))
        bs = np.array([g.iloc[p]["x"].sum() / g.iloc[p]["E"].sum() for p in (rng.choice(idx, len(idx)) for _ in range(N_BOOT))])
        return r, bs


    def main():
        warnings.filterwarnings("ignore")
        lines = []
        say = lambda s="": (print(s), lines.append(s))
        rng = np.random.default_rng(SEED)
        fl = pd.read_csv(os.path.join(OUT, "31_station_flows_by_day.csv"), parse_dates=["date"])
        cor = pd.read_csv(os.path.join(OUT, "38_study_corridor.csv"))
        l24 = pd.read_csv(os.path.join(OUT, "24_link_congestion.csv"))
        l24 = l24[l24["방향비율_출처"] == "15번 가정"].drop_duplicates(["요일", "경로"])
        dB = {(r["요일"], r["경로"].split(" ")[0]): r["ΔB_피크(명/시)"] for _, r in l24.iterrows()}

        # 평상시 OD 배정 (기점 노선별, 날짜별)
        cal = pd.read_csv(os.path.join(PROC, "calendar.csv"), parse_dates=["date"])
        ev = pd.read_csv(os.path.join(PROC, "events_all_v2.csv"), parse_dates=["date"])
        excl = pd.to_datetime(pd.read_csv(os.path.join(PROC, "excluded_dates.csv"))["date"])
        key, eve = group_keys(cal), holiday_eves(cal)
        base_events = set(ev["date"]) | set(excl)
        od = pd.read_parquet(os.path.join(PROC, "od", "station_od_monthend_all.parquet"))
        od = od[(od["date"] <= "2025-12-31") & (od["승차_역"] == ORIGIN_NAME)]
        refs = sorted(d for d in od["date"].unique() if d not in base_events and not bool(eve.get(d, False)))
        refs_by = {"평일": [d for d in refs if key.get(d, 0) < 5], "주말": refs}
        tt = load_timetable(TT23)
        nets = {wk: Network(tt, DAYCODE[wk], origin_no_transfer={"올림픽공원"}) for wk in DAYCODE}
        normal = []
        for wk, net in nets.items():
            for L in ["9호선", "5호선"]:
                src = (L[0], "올림픽공원")
                sp = net.shortest(src)
                for d in refs_by[wk]:
                    x = od[(od["date"] == d) & (od["승차_호선"] == L)].groupby(["하차_호선", "하차_역"])["총_승객수"].sum()
                    dem = defaultdict(float)
                    for (dl, dn), v in x.items():
                        node = net.dest_node(dl, dn, sp[0])
                        if node is not None and node != src:
                            dem[node] += v
                    _, trans, gate, _ = net.assign(src, dem, sp)
                    tot = sum(dem.values())
                    exits = defaultdict(float)
                    for n_, v in gate.items():
                        if n_[0] == L[0]:
                            exits[n_[1]] += v
                    for (a, b), v in trans.items():
                        if a[0] == L[0]:
                            exits[a[1]] += v
                    for stn, v in exits.items():
                        normal.append({"요일유형": wk, "기점노선": L, "date": d, "역": stn, "x": v, "E": tot})
        nm = pd.DataFrame(normal)

        # 역별 비교
        rows = []
        for rname, L in MAIN.items():
            for wk in ["평일", "주말"]:
                c = cor[(cor["경로"] == rname) & (cor["요일유형"] == wk) & cor["관심구간_포함"]].sort_values("순서")
                for _, link in c.iterrows():
                    stn = link["도착역"]
                    e = fl[(fl["경로"] == rname) & (fl["요일유형"] == wk) & (fl["역"] == stn)]
                    ev_d = e[e["용도"] == "구조"].assign(x=lambda d: d["개찰구_하차"] + d["환승_이탈"], E=lambda d: d["기점노선_초과E"])
                    ck_d = e[e["용도"] == "확인"].assign(x=lambda d: d["개찰구_하차"] + d["환승_이탈"], E=lambda d: d["기점노선_초과E"])
                    r_ev, bs_ev = boot(ev_d, rng)
                    n_d = nm[(nm["요일유형"] == wk) & (nm["기점노선"] == L)]
                    n_all = n_d.drop_duplicates("date")[["date", "E"]]
                    n_st = n_d[n_d["역"] == stn][["date", "x"]]
                    n_st = n_all.merge(n_st, on="date", how="left").fillna({"x": 0.0})   # 그 역 이탈이 없던 날은 0명
                    r_nm, bs_nm = boot(n_st, rng)
                    lo, hi = np.percentile(bs_ev, [2.5, 97.5])
                    v_ev, v_nm = np.var(bs_ev, ddof=1), np.var(bs_nm, ddof=1)
                    w_ev, w_nm = 1 / v_ev, 1 / v_nm
                    r_sh = (r_ev * w_ev + r_nm * w_nm) / (w_ev + w_nm)
                    se_sh = np.sqrt(1 / (w_ev + w_nm))
                    r_ck = ck_d["x"].sum() / ck_d["E"].sum() if len(ck_d) else np.nan
                    rows.append({"경로": rname, "요일유형": wk, "순서": int(link["순서"]), "역": stn, "행사일_비율": r_ev, "행사일_CI95_하": lo,
                                 "행사일_CI95_상": hi, "평상시_비율": r_nm, "평상시_CI95_하": np.percentile(bs_nm, 2.5),
                                 "평상시_CI95_상": np.percentile(bs_nm, 97.5), "평상시가_행사일CI_안": lo <= r_nm <= hi,
                                 "수축_비율": r_sh, "수축_CI95_하": r_sh - 1.96 * se_sh, "수축_CI95_상": r_sh + 1.96 * se_sh,
                                 "행사일_가중치": w_ev / (w_ev + w_nm), "확인_2025_비율": r_ck,
                                 "평상시_참조일수": n_all["date"].nunique()})
        t = pd.DataFrame(rows)
        share_in = t["평상시가_행사일CI_안"].mean()
        adopt = "수축" if share_in >= RULE else "행사일"
        t["채택_비율"] = t["수축_비율"] if adopt == "수축" else t["행사일_비율"]
        t["채택_CI95_하"] = t["수축_CI95_하"] if adopt == "수축" else t["행사일_CI95_하"]
        t["채택_CI95_상"] = t["수축_CI95_상"] if adopt == "수축" else t["행사일_CI95_상"]
        t["CI폭_행사일"] = t["행사일_CI95_상"] - t["행사일_CI95_하"]
        t["CI폭_채택"] = t["채택_CI95_상"] - t["채택_CI95_하"]
        t["확인_채택CI_안"] = t["확인_2025_비율"].between(t["채택_CI95_하"], t["채택_CI95_상"])
        t["확인_행사일CI_안"] = t["확인_2025_비율"].between(t["행사일_CI95_하"], t["행사일_CI95_상"])
        t.to_csv(os.path.join(OUT, "39_exit_ratio_comparison.csv"), index=False, encoding="utf-8-sig")

        # 링크 남은 비율·혼잡도 변화 (첫 링크 비율 s_OD는 그대로, 역별 이탈만 바꿈)
        lk = []
        for (rname, wk), g in t.groupby(["경로", "요일유형"], sort=False):
            c = cor[(cor["경로"] == rname) & (cor["요일유형"] == wk) & cor["관심구간_포함"]].sort_values("순서")
            s0 = float(c["남은비율_f"].iloc[0])
            L = MAIN[rname]
            rem_e, rem_a = s0, s0
            for (_, link), (_, st) in zip(c.iterrows(), g.sort_values("순서").iterrows()):
                # 링크 k(→역 k)의 남은 비율 = 첫 링크 비율 − 그 앞 역들의 이탈 합
                cap = link["통과열차"] * CAP[L]
                lk.append({"경로": rname, "요일유형": wk, "링크": link["링크"], "남은비율_행사일": rem_e, "남은비율_채택": rem_a,
                           "ΔC_행사일(%p)": dB[(wk, L)] * rem_e / cap * 100, "ΔC_채택(%p)": dB[(wk, L)] * rem_a / cap * 100,
                           "ΔC_38번(%p)": link["ΔC_OD(%p)"]})
                rem_e -= st["행사일_비율"]
                rem_a -= st["채택_비율"]
        lk = pd.DataFrame(lk)
        lk["변화(%p)"] = lk["ΔC_채택(%p)"] - lk["ΔC_행사일(%p)"]
        lk.to_csv(os.path.join(OUT, "39_link_change.csv"), index=False, encoding="utf-8-sig")
        adopted = t[["경로", "요일유형", "순서", "역", "채택_비율", "채택_CI95_하", "채택_CI95_상", "평상시_비율"]].assign(채택_방식=adopt)
        adopted.to_csv(os.path.join(OUT, "39_adopted_exits.csv"), index=False, encoding="utf-8-sig")

        big = t[t["확인_2025_비율"].notna()]
        say("## 한 페이지 요약")
        say(f"- 관심 구간 역 {len(t)}개(경로·요일 합) 중 평상시 비율이 행사일 CI 안에 드는 역 {int(t['평상시가_행사일CI_안'].sum())}개 "
            f"({share_in:.0%}) → 규칙(≥{RULE:.0%}): **{'수축 추정(분산 역수 가중)을 메인으로 채택' if adopt == '수축' else '행사일 추정 유지, 평상시 비율은 행선지 정보 없는 행사의 기본값'}**.")
        say(f"- CI 폭(중앙값): 행사일 {t['CI폭_행사일'].median():.3f} → 채택 {t['CI폭_채택'].median():.3f}. 링크 혼잡도 증가분 변화 최대 "
            f"{lk['변화(%p)'].abs().max():.1f}%p.")
        say(f"- 2025 확인용 6일(한 번만 비교): 채택 추정 CI 안 {int(big['확인_채택CI_안'].sum())}/{len(big)} ({big['확인_채택CI_안'].mean():.0%}), "
            f"행사일 추정 CI 안 {int(big['확인_행사일CI_안'].sum())}/{len(big)} ({big['확인_행사일CI_안'].mean():.0%}). "
            "31번의 82%는 '유입 대비 환승 이탈' 기준이라 기준이 다르다(여기는 기점 초과 대비 전체 이탈).")
        disagree = t[~t["평상시가_행사일CI_안"]].sort_values("행사일_비율", ascending=False).head(5)
        say("- 행사일과 평상시가 다른 역(상위): " + ", ".join(
            f"{r['요일유형']} {r['역']} 행사일 {r['행사일_비율']:.1%} vs 평상시 {r['평상시_비율']:.1%}" for _, r in disagree.iterrows()))
        say("- 판단 필요: 없음.")
        say("\n## 1. 역별 이탈 비율 (기점 노선 승차 대비)")
        say("| 경로 | 요일 | 역 | 행사일 [CI] | 평상시 [CI] | 평상시가 CI 안 | 수축 [CI] | 채택 | 2025 확인 |")
        say("|---|---|---|---|---|---|---|---|---|")
        for _, r in t.iterrows():
            say(f"| {r['경로'].split('(')[0].strip()} | {r['요일유형']} | {r['역']} | {r['행사일_비율']:.1%} [{r['행사일_CI95_하']:.1%}~{r['행사일_CI95_상']:.1%}] | "
                f"{r['평상시_비율']:.1%} [{r['평상시_CI95_하']:.1%}~{r['평상시_CI95_상']:.1%}] | {'예' if r['평상시가_행사일CI_안'] else '아니오'} | "
                f"{r['수축_비율']:.1%} [{r['수축_CI95_하']:.1%}~{r['수축_CI95_상']:.1%}] | {r['채택_비율']:.1%} | {r['확인_2025_비율']:.1%} |")
        say("\n## 2. 링크 혼잡도 증가분 (피크, 행사일 추정 → 채택 추정)")
        say("| 경로 | 요일 | 링크 | 남은 비율 행사일 → 채택 | ΔC 행사일 → 채택 (%p) |")
        say("|---|---|---|---|---|")
        for _, r in lk.iterrows():
            say(f"| {r['경로'].split('(')[0].strip()} | {r['요일유형']} | {r['링크']} | {r['남은비율_행사일']:.2f} → {r['남은비율_채택']:.2f} | "
                f"{r['ΔC_행사일(%p)']:+.1f} → {r['ΔC_채택(%p)']:+.1f} |")
        say("\n## 3. 가정")
        say(f"- 평상시 참조: 평일 {len(refs_by['평일'])}일, 주말 {len(refs_by['주말'])}일(비행사 말일 전체 합침). 2025년 비행사 말일도 넣었다(지시서의 평일 17일).")
        say("- 수축 CI는 정규 근사(±1.96·표준오차), 분산은 각 재추출 분포의 분산이다.")
        say("- 링크 남은 비율은 첫 링크 비율(OD 방향 비율)에서 앞 역들의 이탈 비율 합을 빼서 다시 만든다.")
        head = (f"# 39번 보고서 — 이탈 비율 안정화\n\n- 실행: `python 정기세션/scripts/pipeline/08_corridor.py` / 걸린 시간 {time.time() - T0:.0f}초\n"
                "- 산출: 39_exit_ratio_comparison.csv, 39_link_change.csv, 39_adopted_exits.csv\n")
        with open(os.path.join(OUT, "39_report.md"), "w", encoding="utf-8") as f:
            f.write(head + "\n" + "\n".join(lines) + "\n")
    main()


STEPS = {"38": run_38, "39": run_39}


if __name__ == "__main__":
    for k in (sys.argv[1:] or list(STEPS)):
        print(f"\n########## 08_corridor.py : {k} ##########", flush=True)
        STEPS[k]()
