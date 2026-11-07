# -*- coding: utf-8 -*-
"""
06 역별 OD 환승 이탈과 링크 초과(31)

단계: 31 (입력: 01·04 산출)
각 run_* 함수는 원본 스크립트 코드를 그대로 옮긴 것이다(경로만 common/paths.py 기준: 산출은 NEXUS_OUT 또는 outputs/).
실행: python 정기세션/scripts/pipeline/06_transfer.py [단계 ...]   (단계를 빼면 이 파일의 모든 단계를 차례로)
전체 실행은 run_all.py(파일 번호 순서 = 실행 순서).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths  # noqa: E402,F401

def run_31():
    """원본: scripts/31_station_od_transfer.py (코드 그대로)"""
    # -*- coding: utf-8 -*-
    """
    31_station_od_transfer.py — 역별 OD(말일 45일)로 행사 인파의 환승 이탈과 경로별 링크 초과 인원 추정

    1. 행사일 15일(지시서 목록): 구조 추정은 2023~2024 9일, 2025 6일은 확인용.
    2. 행사일 초과 OD(올림픽공원 5·9호선 승차 → 하차역):
       - 기점 승차 기준선 B_d = 승하차 패널 일 합계의 통일 기준선 × k(서울 동별 OD 일 총량, 30번과 같은 방식)
                             × r(역별 OD 기점 승차 / 패널 일 승차, 비행사 말일 중앙값)
       - 하차역 분포 p = 비행사 말일(같은 요일유형) 기점 OD의 하차역 비율. 비행사 주말 말일이 1일(2023-09-30, 추석 연휴)뿐이라
         주말은 비행사 말일 전체를 합쳐 쓴다(가정).
       - 초과 OD = 실제 OD − B_d × p    (OD 표에 없는 쌍은 그날 0명)
       - 지시서의 '일별 전체 승차량 정규화'(중앙값(OD/서울 총 승차) × 그날 총 승차)는 평일 민감도로 같이 낸다.
    3. 경로 배정: 시각표 20230119판 망(common/network.py), 승차 호선 고정 최단 시간 경로, 환승 3분 가정.
    4. 산출: 경로별 링크 초과 비율 f = 링크 초과 / 기점 노선 일 초과, 환승역별 이탈 비율, 개찰구 R vs 환승 포함 누적 이탈,
       ΔL_OD = ΔB_피크(24번) × f 와 24번 현실적 상한·최대 상한 비교.
       일 OD를 퇴장 구간으로 옮기는 가정: 퇴장 구간이 저녁 초과의 c(25b 행사일별 coverage)를 덮으므로, 퇴장 구간 밖 (1−c) 인원이
       전혀 다른 경로를 탔다고 해도 퇴장 구간 f는 [(f − (1−c))/c, f/c] 안에 있다.
    5. 판단 규칙: ΔL_OD ≤ 24번 현실적 상한이면 새 메인([OD 기반, 현실적 상한]), 넘으면 [정지].

    실행 (프로젝트 루트):  python 정기세션/scripts/pipeline/06_transfer.py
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
    from common.network import TRANSFER_MIN, Network, OD_LINE_TO_TT, load_timetable, norm_name  # noqa: E402
    from common.od import daily_excess  # noqa: E402
    from common.routes import SEGMENTS  # noqa: E402

    PROC = os.path.join(ROOT, "data", "processed")
    ODD = os.path.join(PROC, "od")
    OUT = paths.OUT
    TT23 = os.path.join(ROOT, "data", "external", "timetable", "서울교통공사_서울 도시철도 열차운행시각표_20230119.csv")
    EV_DEV = {"평일": ["2023-02-28", "2024-05-31", "2024-12-31"],
              "주말": ["2023-04-30", "2023-12-31", "2024-03-31", "2024-06-30", "2024-08-31", "2024-11-30"]}
    EV_CHECK = {"평일": ["2025-01-31", "2025-02-28", "2025-10-31"], "주말": ["2025-05-31", "2025-08-31", "2025-11-30"]}
    ORIGIN_NAME = "올림픽공원(한국체대)"
    PANEL_NAME = {"9호선": "올림픽공원(9)", "5호선": "올림픽공원(5)"}
    TT_LINE = {"9호선": "9", "5호선": "5"}
    DAYCODE = {"평일": "DAY", "주말": "SAT"}
    N_BOOT, SEED = 1000, 42
    # 경로 끝(전 노선 연장): 환승 이탈표용
    ROUTE_END = {"9호선 강남 방면(→언주)": "개화", "9호선 반대 방면(→중앙보훈병원)": "중앙보훈병원", "5호선 방화 방면 본선(→방화)": "방화",
                 "5호선 하남 방면 지선(→하남검단산)": "하남검단산", "5호선 마천 방면(→마천)": "마천"}
    ROUTE_LINE = {r: ("9호선" if r.startswith("9") else "5호선") for r in ROUTE_END}
    SCOPE_ROUTES = ["9호선 강남 방면(→언주)", "5호선 방화 방면 본선(→방화)"]   # v5 0절 분석 범위


    def route_stops(net, rname, full=False):
        """경로 정차역 이름 목록(올림픽공원부터). full=True면 노선 끝까지 연장."""
        line = TT_LINE[ROUTE_LINE[rname]]
        names = ["올림픽공원"]
        for s in SEGMENTS[rname]:
            if isinstance(s, str):
                a, b = s.split("~")
                seq = [e[0][1] for e in net.expand((line, a), (line, b))] + [b]
                names += seq
            else:
                names += s
        if full and names[-1] != ROUTE_END[rname]:
            names += [e[1][1] for e in net.expand((line, names[-1]), (line, ROUTE_END[rname]))]
        if rname.startswith("5호선 하남"):   # 하남 지선: 강동에서 본선과 갈라짐 (확인용)
            assert names[:3] == ["올림픽공원", "둔촌동", "강동"]
        return names


    def seg_link(stops, seg_end):
        """24번과 같은 링크: 구간 끝 역에서 출발하는 링크(종착역이면 직전 역 → 종착역)."""
        j = stops.index(seg_end)
        return (stops[j], stops[j + 1]) if j + 1 < len(stops) else (stops[j - 1], stops[j])


    def main():
        warnings.filterwarnings("ignore")
        lines = []
        say = lambda s="": (print(s), lines.append(s))
        cal = pd.read_csv(os.path.join(PROC, "calendar.csv"), parse_dates=["date"])
        ev = pd.read_csv(os.path.join(PROC, "events_all_v2.csv"), parse_dates=["date"])
        excl = pd.to_datetime(pd.read_csv(os.path.join(PROC, "excluded_dates.csv"))["date"])
        base_events = pd.DatetimeIndex(sorted(set(ev["date"]) | set(excl)))
        key = group_keys(cal)
        eve = holiday_eves(cal)
        od = pd.read_parquet(os.path.join(ODD, "station_od_monthend_all.parquet"))
        od = od[od["date"] <= "2025-12-31"]
        T = od.groupby("date")["총_승객수"].sum()
        days = pd.DatetimeIndex(sorted(od["date"].unique()))
        wk_of = lambda d: "주말" if key.get(d, 0) >= 5 else "평일"
        ev_listed = {pd.Timestamp(d): (g, grp) for grp, dct in [("구조", EV_DEV), ("확인", EV_CHECK)] for g, ds in dct.items() for d in ds}
        refs = [d for d in days if d not in base_events and not bool(eve.get(d, False))]
        other_ev = [d for d in days if d in base_events and d not in ev_listed]
        for d, (g, _) in ev_listed.items():
            assert wk_of(d) == g, f"{d.date()} 요일유형 불일치"

        # ---------- 기점 OD
        o = od[od["승차_역"] == ORIGIN_NAME]
        o_tot = o.groupby(["date", "승차_호선"])["총_승객수"].sum().unstack()
        # 패널 일 승차 → 통일 기준선 × k
        panel = pd.read_parquet(os.path.join(PROC, "panel_all_v2.parquet"))
        pdaily = (panel[panel["station"].isin(PANEL_NAME.values()) & (panel["kind"] == "승차")]
                  .groupby(["date", "station"])["n"].sum().unstack())
        pdaily = pdaily.rename(columns={v: k for k, v in PANEL_NAME.items()})
        # 패널 결측 의심: 올림픽공원(9) 승차가 19·22시는 있는데 20 또는 21시가 0인 날 (OD에는 승객이 있음)
        w9 = (panel[(panel["station"] == PANEL_NAME["9호선"]) & (panel["kind"] == "승차")]
              .pivot_table(index="date", columns="hour", values="n", aggfunc="sum"))
        gap_days = w9.index[(w9[19] > 50) & (w9[22] > 50) & ((w9[20] == 0) | (w9[21] == 0))]
        pd.DataFrame({"date": gap_days, "행사일": gap_days.isin(ev["date"]), "20시": w9.loc[gap_days, 20].to_numpy(),
                      "21시": w9.loc[gap_days, 21].to_numpy()}).to_csv(os.path.join(OUT, "31_panel_gap_days.csv"), index=False, encoding="utf-8-sig")
        tot = pd.read_parquet(os.path.join(ODD, "seoul_od_daily_total.parquet")).set_index("date")["총_승객수"]
        pex, pmeth, _ = daily_excess(pdaily, cal, base_events, tot)
        pbase = pdaily - pex
        r_scale = {L: float((o_tot[L] / pdaily[L]).reindex(refs).median()) for L in PANEL_NAME}

        def profile(L, ref_days):
            x = o[(o["승차_호선"] == L) & o["date"].isin(ref_days)]
            s = x.groupby(["하차_호선", "하차_역"])["총_승객수"].sum()
            return s / s.sum()

        def ref_set(g, d):
            pool = [r for r in refs if (r.year <= 2024 or d.year >= 2025)]
            if g == "평일":
                return [r for r in pool if wk_of(r) == "평일"]
            return pool   # 주말: 비행사 주말 말일 부족 → 전체 합침

        def excess_od(d, g, L):
            prof = profile(L, ref_set(g, d))
            act = o[(o["date"] == d) & (o["승차_호선"] == L)].groupby(["하차_호선", "하차_역"])["총_승객수"].sum()
            B = float(pbase.loc[d, L]) * r_scale[L]
            idx = act.index.union(prof.index)
            return act.reindex(idx, fill_value=0) - B * prof.reindex(idx, fill_value=0), B

        def excess_od_norm(d, g, L):   # 지시서 정규화(민감도): 중앙값(OD/T) × T_d
            rs = ref_set(g, d)
            x = o[(o["승차_호선"] == L) & o["date"].isin(rs)].pivot_table(index=["하차_호선", "하차_역"], columns="date",
                                                                           values="총_승객수", aggfunc="sum").reindex(columns=rs).fillna(0)
            base = (x / T.reindex(rs).to_numpy()).median(axis=1) * T[d]
            act = o[(o["date"] == d) & (o["승차_호선"] == L)].groupby(["하차_호선", "하차_역"])["총_승객수"].sum()
            idx = act.index.union(base.index)
            return act.reindex(idx, fill_value=0) - base.reindex(idx, fill_value=0)

        # ---------- 망과 배정
        tt = load_timetable(TT23)
        nets = {g: Network(tt, DAYCODE[g], origin_no_transfer={"올림픽공원"}) for g in ["평일", "주말"]}
        sps = {(g, L): nets[g].shortest((TT_LINE[L], "올림픽공원")) for g in nets for L in TT_LINE}
        stops = {g: {r: route_stops(nets[g], r, full=True) for r in ROUTE_END} for g in nets}
        stops24 = {r: route_stops(nets["평일"], r) for r in ROUTE_END}

        def assign_day(ex, g, L):
            net, sp = nets[g], sps[(g, L)]
            dem, unmatched = defaultdict(float), 0.0
            for (dl, dn), v in ex.items():
                node = net.dest_node(dl, dn, sp[0])
                if node is None or node == (TT_LINE[L], "올림픽공원"):
                    unmatched += v if node is None else 0.0
                    continue
                dem[node] += v
            links, trans, gate, unr = net.assign((TT_LINE[L], "올림픽공원"), dem, sp)
            return links, trans, gate, unmatched + unr

        rows, st_rows, day_rows, pair_rows = [], [], [], []
        for d, (g, grp) in sorted(ev_listed.items()):
            for L in TT_LINE:
                ex, B = excess_od(d, g, L)
                pair_rows.append(ex.rename("초과").reset_index().assign(date=d, 요일유형=g, 용도=grp, 승차_호선=L))
                links, trans, gate, unm = assign_day(ex, g, L)
                E = float(ex.sum())
                exn = excess_od_norm(d, g, L) if g == "평일" else None
                ln = assign_day(exn, g, L)[0] if exn is not None else None
                day_rows.append({"date": d, "요일유형": g, "용도": grp, "기점노선": L, "OD_실제": float(o_tot.loc[d, L]),
                                 "기준선_B×r": B, "OD_초과_E": E, "패널_일초과": float(pex.loc[d, L]), "패널_기준선방법": pmeth.get(d),
                                 "망_밖_초과": unm, "정규화민감도_E": float(exn.sum()) if exn is not None else np.nan})
                tl = TT_LINE[L]
                for rname in ROUTE_END:
                    if ROUTE_LINE[rname] != L:
                        continue
                    sl = stops[g][rname]
                    for i in range(1, len(sl)):
                        x = sl[i]
                        inflow = links.get(((tl, sl[i - 1]), (tl, x)), 0.0)
                        outflow = links.get(((tl, x), (tl, sl[i + 1])), 0.0) if i + 1 < len(sl) else 0.0
                        tr = sum(v for (a, b), v in trans.items() if a == (tl, x))
                        trl = {b[0]: v for (a, b), v in trans.items() if a == (tl, x)}
                        st_rows.append({"date": d, "요일유형": g, "용도": grp, "경로": rname, "순서": i, "역": x, "기점노선_초과E": E,
                                        "유입": inflow, "개찰구_하차": gate.get((tl, x), 0.0), "환승_이탈": tr, "유출": outflow,
                                        "환승_노선별": ";".join(f"{k}:{v:.0f}" for k, v in sorted(trl.items()))})
                    for si, seg in enumerate(SEGMENTS[rname]):
                        end = seg.split("~")[1] if isinstance(seg, str) else seg[-1]
                        a, b = seg_link(stops24[rname], end)
                        rows.append({"date": d, "요일유형": g, "용도": grp, "경로": rname, "구간번호": si + 1, "구간끝역": end,
                                     "링크": f"{a}→{b}", "기점노선_초과E": E, "링크_초과": links.get(((tl, a), (tl, b)), 0.0),
                                     "링크_초과_정규화민감도": ln.get(((tl, a), (tl, b)), 0.0) if ln is not None else np.nan,
                                     "기점노선_초과E_정규화민감도": float(exn.sum()) if exn is not None else np.nan})
        dd = pd.DataFrame(day_rows)
        lk = pd.DataFrame(rows)
        st = pd.DataFrame(st_rows)
        st.to_csv(os.path.join(OUT, "31_station_flows_by_day.csv"), index=False, encoding="utf-8-sig")
        pd.concat(pair_rows, ignore_index=True).to_csv(os.path.join(OUT, "31_event_excess_od_pairs.csv"), index=False, encoding="utf-8-sig")

        # ---------- 합산 비율과 부트스트랩 (행사일 재추출)
        rng = np.random.default_rng(SEED)

        def pooled(df, num, den, by):
            out = []
            for k_, g_ in df.groupby(by, sort=False):
                g_ = g_.reset_index(drop=True)
                dates = g_["date"].unique()
                f = g_[num].sum() / g_[den].sum()
                bs = []
                for _ in range(N_BOOT):
                    pick = rng.choice(dates, size=len(dates), replace=True)
                    gg = pd.concat([g_[g_["date"] == p] for p in pick])
                    bs.append(gg[num].sum() / gg[den].sum())
                out.append(dict(zip(by, k_ if isinstance(k_, tuple) else (k_,))) | {"값": f, "CI95_하": np.percentile(bs, 2.5),
                                                                                      "CI95_상": np.percentile(bs, 97.5), "행사일수": len(dates)})
            return pd.DataFrame(out)

        dev = lk[lk["용도"] == "구조"]
        f_dev = pooled(dev, "링크_초과", "기점노선_초과E", ["요일유형", "경로", "구간번호", "구간끝역", "링크"])
        f_gap = dev[~dev["date"].isin(gap_days)].groupby(["요일유형", "경로", "구간번호"]).apply(
            lambda g_: g_["링크_초과"].sum() / g_["기점노선_초과E"].sum(), include_groups=False).rename("f_패널결측일제외").reset_index()
        f_chk = lk[lk["용도"] == "확인"].groupby(["요일유형", "경로", "구간번호"]).apply(
            lambda g_: g_["링크_초과"].sum() / g_["기점노선_초과E"].sum(), include_groups=False).rename("확인_2025").reset_index()
        f_norm = dev[dev["요일유형"] == "평일"].groupby(["요일유형", "경로", "구간번호"]).apply(
            lambda g_: g_["링크_초과_정규화민감도"].sum() / g_["기점노선_초과E_정규화민감도"].sum(), include_groups=False).rename("정규화민감도").reset_index()
        cov = pd.read_csv(os.path.join(OUT, "25b_exit_windows_v3.csv"), parse_dates=["date"]).set_index("date")["coverage"]
        c_dev = {g: float(cov.reindex(pd.to_datetime(ds)).min()) for g, ds in EV_DEV.items()}
        c_all = cov.reindex(pd.to_datetime([d for ds in EV_DEV.values() for d in ds]))

        # 24번 비교
        l24 = pd.read_csv(os.path.join(OUT, "24_link_congestion.csv"))
        l24 = l24[l24["방향비율_출처"] == "15번 가정"].copy()
        l24["구간번호"] = l24.groupby(["요일", "경로"]).cumcount() + 1
        cmp = f_dev.merge(l24.rename(columns={"요일": "요일유형"})[["요일유형", "경로", "구간번호", "구간", "ΔB_피크(명/시)", "s", "누적R/λ",
                                                             "ΔL_개찰구반영(명/시)", "ΔL_하차없음(명/시)", "시간당_용량(명)"]],
                          on=["요일유형", "경로", "구간번호"], how="left")
        cmp = cmp.merge(f_chk, on=["요일유형", "경로", "구간번호"], how="left").merge(f_gap, on=["요일유형", "경로", "구간번호"], how="left").merge(f_norm, on=["요일유형", "경로", "구간번호"], how="left")
        cmp["c_최소"] = cmp["요일유형"].map(c_dev)
        cmp["f_퇴장구간_하"] = ((cmp["값"] - (1 - cmp["c_최소"])) / cmp["c_최소"]).clip(lower=0)
        cmp["f_퇴장구간_상"] = (cmp["값"] / cmp["c_최소"]).clip(upper=1)
        cmp["ΔL_OD(명/시)"] = cmp["ΔB_피크(명/시)"] * cmp["값"]
        cmp["ΔL_OD_CI_하"] = cmp["ΔB_피크(명/시)"] * cmp["CI95_하"]
        cmp["ΔL_OD_CI_상"] = cmp["ΔB_피크(명/시)"] * cmp["CI95_상"]
        cmp["ΔL_OD_퇴장구간가정_상"] = cmp["ΔB_피크(명/시)"] * cmp["f_퇴장구간_상"]
        # 37번: 방향 비율은 OD 관측값(첫 링크 초과 / 기점 노선 초과, 구조 추정 9일 합산)을 메인으로 쓴다 (0.85 가정 폐기)
        s1 = st[(st["용도"] == "구조") & (st["순서"] == 1)]
        s_od = (s1.groupby(["요일유형", "경로"])["유입"].sum()
                / s1.drop_duplicates(["date", "경로"]).groupby(["요일유형", "경로"])["기점노선_초과E"].sum()).rename("s_OD")
        cmp = cmp.merge(s_od.reset_index(), on=["요일유형", "경로"], how="left")
        cmp = cmp.rename(columns={"ΔL_개찰구반영(명/시)": "ΔL_현실적상한_24번_s가정(명/시)", "ΔL_하차없음(명/시)": "ΔL_최대상한_24번_s가정(명/시)"})
        cmp["ΔL_현실적상한(명/시)"] = cmp["ΔB_피크(명/시)"] * (cmp["s_OD"] - cmp["누적R/λ"]).clip(lower=0)
        cmp["ΔL_최대상한(명/시)"] = cmp["ΔB_피크(명/시)"] * cmp["s_OD"].clip(lower=0)
        cmp["ΔC_OD(%p)"] = cmp["ΔL_OD(명/시)"] / cmp["시간당_용량(명)"] * 100
        cmp["ΔC_현실적상한(%p)"] = cmp["ΔL_현실적상한(명/시)"] / cmp["시간당_용량(명)"] * 100
        cmp["현실적상한_이하"] = cmp["ΔL_OD(명/시)"] <= cmp["ΔL_현실적상한(명/시)"] + 1e-9
        cmp = cmp.rename(columns={"값": "f_링크초과비율", "CI95_하": "f_CI95_하", "CI95_상": "f_CI95_상"})
        cmp.to_csv(os.path.join(OUT, "31_link_excess_od.csv"), index=False, encoding="utf-8-sig")

        # 환승역별 이탈 비율 (구조 추정 9일 합산)
        sdev = st[st["용도"] == "구조"]
        agg = sdev.groupby(["요일유형", "경로", "순서", "역"], sort=False)[["유입", "개찰구_하차", "환승_이탈", "유출", "기점노선_초과E"]].sum().reset_index()
        agg["환승_이탈비율(유입 대비)"] = agg["환승_이탈"] / agg["유입"]
        agg["개찰구_하차비율(유입 대비)"] = agg["개찰구_하차"] / agg["유입"]
        sch = st[st["용도"] == "확인"].groupby(["요일유형", "경로", "순서", "역"], sort=False)[["유입", "환승_이탈"]].sum().reset_index()
        sch["확인_2025_환승이탈비율"] = sch["환승_이탈"] / sch["유입"]
        agg = agg.merge(sch[["요일유형", "경로", "순서", "역", "확인_2025_환승이탈비율"]], on=["요일유형", "경로", "순서", "역"], how="left")
        # 부트스트랩 CI (주요 환승역만)
        tr_ci = []
        for (g, rname, x), g_ in sdev.groupby(["요일유형", "경로", "역"], sort=False):
            if g_["환승_이탈"].abs().sum() < 1:
                continue
            dates = g_["date"].unique()
            bs = []
            for _ in range(N_BOOT):
                pick = rng.choice(dates, size=len(dates), replace=True)
                gg = pd.concat([g_[g_["date"] == p] for p in pick])
                bs.append(gg["환승_이탈"].sum() / gg["유입"].sum() if gg["유입"].sum() else np.nan)
            tr_ci.append({"요일유형": g, "경로": rname, "역": x, "환승이탈_CI95_하": np.nanpercentile(bs, 2.5), "환승이탈_CI95_상": np.nanpercentile(bs, 97.5)})
        agg = agg.merge(pd.DataFrame(tr_ci), on=["요일유형", "경로", "역"], how="left")
        agg["확인_CI_안"] = agg["확인_2025_환승이탈비율"].between(agg["환승이탈_CI95_하"], agg["환승이탈_CI95_상"])
        agg.to_csv(os.path.join(OUT, "31_transfer_exit_by_station.csv"), index=False, encoding="utf-8-sig")
        dd.to_csv(os.path.join(OUT, "31_event_day_od_excess.csv"), index=False, encoding="utf-8-sig")

        # 개찰구 R vs 환승 포함 누적 이탈 (24번 구간 끝까지, 기점 노선 초과 대비)
        prop = pd.read_csv(os.path.join(OUT, "25b_propagation.csv"))
        rr = []
        for (g, rname), a_ in agg.groupby(["요일유형", "경로"], sort=False):
            E = sdev[(sdev["요일유형"] == g) & (sdev["경로"] == rname)].drop_duplicates("date")["기점노선_초과E"].sum()
            sl = stops24[rname]
            p25 = prop[(prop["분석"] == f"{g} 보정 후(싸이 제외)") & (prop["경로"] == rname)].reset_index(drop=True)
            for si, seg in enumerate(SEGMENTS[rname]):
                end = seg.split("~")[1] if isinstance(seg, str) else seg[-1]
                upto = a_[a_["순서"] <= sl.index(end)]
                first = a_[a_["순서"] == 1]["유입"].sum()
                rr.append({"요일유형": g, "경로": rname, "구간번호": si + 1, "구간끝역": end, "OD_방향비율(첫 링크/E)": first / E,
                           "OD_개찰구_누적R": upto["개찰구_하차"].sum() / E, "OD_환승_누적이탈": upto["환승_이탈"].sum() / E,
                           "OD_전체_누적이탈": (upto["개찰구_하차"].sum() + upto["환승_이탈"].sum()) / E,
                           "패널_개찰구_누적R(25b)": float(p25.loc[si, "누적R"]) if si < len(p25) else np.nan})
        rr = pd.DataFrame(rr)
        rr.to_csv(os.path.join(OUT, "31_gate_vs_transfer_R.csv"), index=False, encoding="utf-8-sig")

        # ---------- 보고서
        # v5 0절: 분석 범위는 9호선 강남 방면·5호선 방화 방면. 판단 규칙은 범위 안 경로에만 적용하고, 범위 밖 초과는 따로 적는다.
        in_scope = cmp["경로"].isin(SCOPE_ROUTES)
        ok = bool(cmp.loc[in_scope, "현실적상한_이하"].all())
        out_bad = cmp[~in_scope & ~cmp["현실적상한_이하"]]
        m9 = cmp[(cmp["경로"] == "9호선 강남 방면(→언주)")]
        rr9 = rr[rr["경로"] == "9호선 강남 방면(→언주)"]
        g9 = agg[(agg["경로"] == "9호선 강남 방면(→언주)")]
        devd = dd[dd["용도"] == "구조"]
        say("## 한 페이지 요약")
        for g in ["평일", "주말"]:
            x = m9[m9["요일유형"] == g]
            r_ = rr9[rr9["요일유형"] == g]
            say(f"- **{g} 9호선 강남 방면:** 첫 링크(올림픽공원→한성백제)로 간 비율 {r_['OD_방향비율(첫 링크/E)'].iloc[0]:.2f}(24번 가정 0.85). "
                f"언주 출발 링크 초과 비율 f = {x['f_링크초과비율'].iloc[-1]:.2f} [CI {x['f_CI95_하'].iloc[-1]:.2f}~{x['f_CI95_상'].iloc[-1]:.2f}] → "
                f"ΔL_OD {x['ΔL_OD(명/시)'].iloc[-1]:,.0f}명/시 (현실적 상한 {x['ΔL_현실적상한(명/시)'].iloc[-1]:,.0f}, 최대 상한 "
                f"{x['ΔL_최대상한(명/시)'].iloc[-1]:,.0f}; 방향 비율 OD {x['s_OD'].iloc[-1]:.2f}). 언주까지 개찰구 R {r_['OD_개찰구_누적R'].iloc[-1]:.3f}, 환승 포함 누적 이탈 "
                f"{r_['OD_전체_누적이탈'].iloc[-1]:.3f}.")
        top = g9[g9["요일유형"] == "평일"].sort_values("환승_이탈", ascending=False).head(4)
        say("- 9호선 강남 방면 환승 이탈 상위(평일, 유입 대비): " + ", ".join(
            f"{r['역']} {r['환승_이탈비율(유입 대비)']:.0%}" for _, r in top.iterrows()))
        say(f"- **판단 규칙(분석 범위 경로):** ΔL_OD가 현실적 상한(24번 식, 방향 비율은 OD 관측값) 이하인 구간 "
            f"{int(cmp.loc[in_scope, '현실적상한_이하'].sum())}/{int(in_scope.sum())} → "
            + ("**OD 기반을 새 메인 추정치로 채택, 범위 = [OD 기반, 현실적 상한]**" if ok else "**[정지] 현실적 상한을 넘는 구간 있음**"))
        chk_in = agg.dropna(subset=["확인_2025_환승이탈비율", "환승이탈_CI95_하"])
        chk_in = chk_in[chk_in["유입"].abs() > 0.05 * chk_in["기점노선_초과E"]]
        say(f"- 2025 확인용 6일: 주요 역(유입이 기점 초과의 5% 이상) 환승 이탈 비율이 2023~2024 CI 안에 든 비율 "
            f"{chk_in['확인_CI_안'].mean():.0%} ({int(chk_in['확인_CI_안'].sum())}/{len(chk_in)}).")
        say(("- 패널 결측 의심일(올림픽공원(9) 승차 20·21시 0): 없음 (37번에서 sub9 천 단위 쉼표 읽기 오류 수정)." if len(gap_days) == 0 else
             f"- **판단 필요:** 승하차 패널에서 올림픽공원(9) 승차가 20·21시에 0인 날이 {len(gap_days)}일(행사일 "
             f"{int(gap_days.isin(ev['date']).sum())}일) 있다(31_panel_gap_days.csv).")
            + ("" if ok else " 현실적 상한 초과 원인 확인."))
        for _, r in out_bad.iterrows():
            say(f"- **판단 필요(범위 밖 경로):** {r['요일유형']} {r['경로']} {r['구간']}은 ΔL_OD {r['ΔL_OD(명/시)']:,.0f}명/시가 현실적 상한 "
                f"{r['ΔL_현실적상한(명/시)']:,.0f}을 넘는다. 원인 후보: OD 방향 비율 {r['s_OD']:.3f}이 패널 개찰구 R/λ {r['누적R/λ']:.3f}보다 작아 "
                "상한이 0으로 잘림(패널 하류 ΔA에 올림픽공원 승차가 아닌 인파·노이즈가 섞임). v5 0절에 따라 이 경로는 분석 범위에서 빠지므로 진행했다.")

        say("\n## 1. 기점 초과 OD (행사일별)")
        say(f"- 비행사 말일 참조일 {len(refs)}일(평일 {sum(wk_of(r) == '평일' for r in refs)}, 주말 {sum(wk_of(r) == '주말' for r in refs)}). "
            f"행사일 목록 밖 행사일·제외일 {', '.join(str(d.date()) for d in other_ev)}는 참조에서 뺐다.")
        say(f"- r(역별 OD 기점 승차 / 패널 일 승차, 비행사 말일 중앙값): 9호선 {r_scale['9호선']:.3f}, 5호선 {r_scale['5호선']:.3f}")
        say("| 날짜 | 요일유형 | 용도 | 기점 | OD 실제 | 기준선 | OD 초과 | 패널 일 초과 | 패널 기준선 방법 | 망 밖 초과 |")
        say("|---|---|---|---|---|---|---|---|---|---|")
        for _, r in dd.iterrows():
            say(f"| {r['date'].date()} | {r['요일유형']} | {r['용도']} | {r['기점노선']} | {r['OD_실제']:,.0f} | {r['기준선_B×r']:,.0f} | {r['OD_초과_E']:,.0f} | "
                f"{r['패널_일초과']:,.0f} | {r['패널_기준선방법']} | {r['망_밖_초과']:,.0f} |")

        say("\n## 2. 경로별 링크 초과와 24번 범위 비교 (구조 추정 2023~2024)")
        say(f"- ΔL_OD = ΔB_피크(24번) × f. f는 행사일 합산 비율, CI는 행사일 재추출 {N_BOOT}회. 퇴장 구간 가정 상한 = ΔB_피크 × f/c "
            f"(c = 25b 퇴장 구간 coverage 최솟값: 평일 {c_dev['평일']:.2f}, 주말 {c_dev['주말']:.2f}; 9일 범위 {c_all.min():.2f}~{c_all.max():.2f}).")
        say("| 요일 | 경로 | 구간 | f [CI] | 2025 확인 f | ΔL_OD (명/시) | 퇴장 구간 가정 상한 | 현실적 상한(s=OD) | 최대 상한(s=OD) | ΔC_OD (%p) | 상한 이하 |")
        say("|---|---|---|---|---|---|---|---|---|---|---|")
        for _, r in cmp.iterrows():
            say(f"| {r['요일유형']} | {r['경로']} | {r['구간']} | {r['f_링크초과비율']:.3f} [{r['f_CI95_하']:.3f}~{r['f_CI95_상']:.3f}] | "
                f"{r['확인_2025']:.3f} | {r['ΔL_OD(명/시)']:,.0f} | {r['ΔL_OD_퇴장구간가정_상']:,.0f} | {r['ΔL_현실적상한(명/시)']:,.0f} | "
                f"{r['ΔL_최대상한(명/시)']:,.0f} | +{r['ΔC_OD(%p)']:.1f} | {'예' if r['현실적상한_이하'] else '**아니오**'} |")
        nn = cmp.dropna(subset=["정규화민감도"])
        gd = [d for d in ev_listed if d in set(gap_days)]
        if gd:
            say(f"- 패널 결측 의심일({', '.join(str(d.date()) for d in gd)}; 올림픽공원(9) 승차 20·21시 0) 제외 시 f 차이 최대 "
            f"{(cmp['f_패널결측일제외'] - cmp['f_링크초과비율']).abs().max():.3f}. 이 날의 기점 기준선은 패널 기준선을 쓰므로 영향 가능.")
        say(f"- 평일 민감도(지시서 정규화: 중앙값(OD/서울 총 승차) × 그날 총 승차): f 차이 최대 {(nn['정규화민감도'] - nn['f_링크초과비율']).abs().max():.3f}.")

        say("\n## 3. 개찰구 하차 R vs 환승 포함 누적 이탈 (기점 노선 초과 대비)")
        say("| 요일 | 경로 | 구간 끝 | OD 방향 비율 | OD 개찰구 R | OD 환승 이탈 | OD 전체 이탈 | 패널 개찰구 R(25b) |")
        say("|---|---|---|---|---|---|---|---|")
        for _, r in rr.iterrows():
            say(f"| {r['요일유형']} | {r['경로']} | {r['구간끝역']} | {r['OD_방향비율(첫 링크/E)']:.3f} | {r['OD_개찰구_누적R']:.3f} | "
                f"{r['OD_환승_누적이탈']:.3f} | {r['OD_전체_누적이탈']:.3f} | {r['패널_개찰구_누적R(25b)']:.3f} |")

        say("\n## 4. 환승역별 이탈 비율 (유입 대비, 2023~2024 합산, 유입이 기점 초과의 3% 이상인 환승 이탈역)")
        say("| 요일 | 경로 | 역 | 유입 | 환승 이탈 비율 [CI] | 개찰구 하차 비율 | 2025 확인 | 주요 환승 노선 |")
        say("|---|---|---|---|---|---|---|---|")
        show = agg[(agg["환승_이탈"] > 0) & (agg["유입"] > 0.03 * agg["기점노선_초과E"]) & (agg["환승_이탈비율(유입 대비)"] >= 0.02)]
        trl = sdev.groupby(["요일유형", "경로", "역"])["환승_노선별"].apply(lambda s: _sum_lines(s)).to_dict()
        for _, r in show.iterrows():
            say(f"| {r['요일유형']} | {r['경로']} | {r['역']} | {r['유입']:,.0f} | {r['환승_이탈비율(유입 대비)']:.1%} "
                f"[{r['환승이탈_CI95_하']:.1%}~{r['환승이탈_CI95_상']:.1%}] | {r['개찰구_하차비율(유입 대비)']:.1%} | "
                f"{r['확인_2025_환승이탈비율']:.1%} | {trl.get((r['요일유형'], r['경로'], r['역']), '')} |")

        say("\n## 5. 결론")
        x = m9[m9["요일유형"] == "평일"]
        say(f"- **확정:** 역별 OD로 본 행사 인파는 9호선 강남 방면 석촌·종합운동장 등에서 환승으로 빠지며, 언주 출발 링크까지 남는 초과는 "
            f"기점 9호선 초과의 {x['f_링크초과비율'].iloc[-1]:.0%}(평일)다. 개찰구 하차 R만으로는 이 감소를 볼 수 없었다.")
        say("- **조건부:** ΔL_OD는 일 OD 비율을 퇴장 피크 시간에 그대로 적용한 값이다(퇴장 구간 밖 인원의 경로가 다르면 '퇴장 구간 가정 상한'까지).")
        say("- **확정 불가:** 하루 OD에는 시간 정보가 없어 피크 시간 경로 비율을 직접 확인할 수 없다. 망 밖(신림선·별내선 등) 목적지는 배정하지 않았다.")

        say("\n## 6. 가정과 지시와 다르게 정한 부분")
        say(f"- 환승 시간 {TRANSFER_MIN:.0f}분, 대기 시간 무시, 링크 시간 = 열차 종류별 소요 시간 중앙값의 최솟값(9호선 급행 반영). "
            "평일은 2023판 DAY, 주말·공휴일은 SAT 시각표.")
        say("- 신분당선·인천1·2호선·김포골드라인·용인·의정부경전철·우이신설선은 시각표 열차코드가 열차 하나를 가리키지 않아 역사코드 순서로 잇고 "
            "역간 2.5분을 가정했다. 2023판에는 신분당선 신사~강남 연장 구간이 없어 신분당선 승객은 강남·양재에서 갈아타는 것으로 배정된다.")
        say("- 기점 기준선은 지시서의 '일별 전체 승차량 정규화' 대신, 패널 일 승차의 통일 기준선 × k(확정 설계)에 OD 하차역 분포를 곱했다. "
            "비행사 주말 말일이 추석 연휴 하루뿐이라 지시서 방식으로는 주말 기준선을 만들 수 없기 때문이다. 평일은 지시서 방식을 민감도로 냈다.")
        say("- 비교 집단은 같은 요일이 아니라 평일/주말(공휴일 포함) 두 유형이다(말일 45일로는 요일별 참조가 부족).")
        say(f"- 2024-04-30(올림픽홀, 25b에서 추가)은 지시서 행사일 목록에 없어 분석에서 빼고, 참조일에서도 뺐다.")
        say("- 행사일 목록의 2023-02-28·2024-12-31·2025-02-28은 공휴일 전날이다(행사일이라 그대로 썼다). 참조일에서는 공휴일 전날을 뺐다.")
        say("- 2025 확인용 6일의 하차역 분포에는 2025년 비행사 말일도 참조에 넣었다(관측 기준선이며 모델 학습에는 쓰지 않음).")
        head = (f"# 31번 보고서 — 역별 OD로 본 환승 이탈과 경로별 링크 초과\n\n- 실행: `python 정기세션/scripts/pipeline/06_transfer.py` / "
                f"걸린 시간 {time.time() - T0:.0f}초\n- 산출: 31_link_excess_od.csv, 31_transfer_exit_by_station.csv, 31_gate_vs_transfer_R.csv, "
                "31_event_day_od_excess.csv, 31_station_flows_by_day.csv, 31_event_excess_od_pairs.csv\n")
        with open(os.path.join(OUT, "31_report.md"), "w", encoding="utf-8") as f:
            f.write(head + "\n" + "\n".join(lines) + "\n")


    def _sum_lines(series):
        acc = defaultdict(float)
        for s in series:
            for part in filter(None, str(s).split(";")):
                k, v = part.rsplit(":", 1)
                acc[k] += float(v)
        return ", ".join(f"{k}호선" if k.isdigit() else k for k, v in sorted(acc.items(), key=lambda kv: -kv[1])[:3] if v > 0)
    main()


STEPS = {"31": run_31}


if __name__ == "__main__":
    for k in (sys.argv[1:] or list(STEPS)):
        print(f"\n########## 06_transfer.py : {k} ##########", flush=True)
        STEPS[k]()
