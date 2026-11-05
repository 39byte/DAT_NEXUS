# -*- coding: utf-8 -*-
"""
16_subway_sensitivity.py
NEXUS DETOUR: 지하철 혼잡 전파 모델(15_subway_propagation.py) 가정 민감도 분석

목적
  15번 스크립트의 run_link_propagation 수식을 그대로 옮긴 순수 함수(propagate_chain)에
  가정 조절 인자를 붙여, 가정을 바꿨을 때 평일 행사일 22시 올림픽공원 기점 ΔL·잔류율 r(m)·반감 홉수 m_half가
  얼마나 움직이는지 계산한다. 15번 스크립트는 수정하지 않는다 (모듈 최상단에서 전체 파이프라인이 실행되는 구조라
  import 대신 수식을 옮겨 왔고, '현행' 시나리오가 15번 결과와 같은지 먼저 재현 검증한다).

시나리오 묶음
  1. 방향분해비_균일    : 모든 역 승하차에 같은 비율(0.75~0.95) 적용 — 15번의 dir_ratio
  2. 행사인파_도심방면비 : 기준선 승객은 0.85 그대로, 올림픽공원의 '초과 승차(행사 인파)'만 도심방면 비율 0.60~0.95
  3. 급행처리           : 무정차역 0 처리(현행) / 드리프트를 정차역에만 분배 / 둔촌오륜 정차 가정
  4. 드리프트보정       : 균일 분배(현행) / 보정 없음(체인 끝을 열린 경계로 둠)

참고: 방향분해비_균일은 모든 승하차량에 같은 상수를 곱하므로 보정·누적·비음수 이동이 전부 선형 → ΔL은 비율에 정비례,
      r(m)·m_half는 수학적으로 불변이다. 이 묶음의 '안정성'은 견고성 근거가 아니라 항등식이며, 실제 검증력은 2~4번에 있다.

산출물
  outputs/subway_sensitivity_results.csv      시나리오 × 모델 × 하류 홉(m)별 ΔL, r(m), m_half, 기점 혼잡도
  outputs/subway_sensitivity_summary.csv      시나리오 × 모델별 기점 ΔL, m_half, 현행 대비 변화율
  outputs/subway_sensitivity_unit_check.csv   평상시 모델 혼잡도 vs PUZZLE 실측 칸 혼잡도 (단위 점검)
  outputs/figures/subway_sensitivity.png

실행 (정기세션/ 에서):  python scripts/16_subway_sensitivity.py
"""
import os

import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR = os.path.join(ROOT_DIR, "data", "processed")
OUT_DIR = os.path.join(ROOT_DIR, "outputs")
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ---- 15번 스크립트와 동일한 상수 ----
W_WINDOW = 140
MIN_REF = 6
CAP_LINE9 = 160 * 6
CAP_LINE5 = 160 * 8
CHAIN_LINE9 = ["중앙보훈병원(9)", "둔촌오륜(9)", "올림픽공원(9)", "한성백제(9)", "송파나루(9)", "석촌(9)"]
CHAIN_LINE5 = ["마천(5)", "거여(5)", "개롱(5)", "오금(5)", "방이(5)", "올림픽공원(5)", "둔촌동(5)", "강동(5)"]
EXPRESS_SKIP_CURRENT = ["둔촌오륜(9)", "한성백제(9)", "송파나루(9)"]   # 15번 150~203줄
EXPRESS_SKIP_DUNCHON_STOP = ["한성백제(9)", "송파나루(9)"]             # 둔촌오륜 정차 가정 (시간표 확인 필요)
REF_DIR_RATIO = 0.85
PEAK_HOUR = 22

# 보고서(4주차 3장 표) 수치 — 현행 시나리오 재현 확인용
REPORT_VALUES = {("9호선", "완행"): (1265, 134.0), ("9호선", "급행"): (1158, 133.0), ("5호선", "완행"): (561, 87.3)}

# PUZZLE 통계성 칸 혼잡도 실측(도심방면, 평일 21시 / 일요일 22시) — data/processed/puzzle_observed_summary.csv
PUZZLE_SUMMARY = os.path.join(PROC_DIR, "puzzle_observed_summary.csv")


# ---------------------------------------------------------------- 기준선 (15번 compute_station_baseline 동일)
def compute_station_baseline(panel, cal, event_dates, station, kind):
    g = panel[(panel.station == station) & (panel["kind"] == kind)]
    if g.empty:
        return None
    wide = g.pivot_table(index="date", columns="hour", values="n", aggfunc="sum").sort_index()
    dates, vals = wide.index, wide.to_numpy(float)
    dt = cal.set_index("date").loc[dates, "daytype"].to_numpy()
    dn = (dates - dates[0]).days.to_numpy()
    ok = ~np.asarray(dates.isin(event_dates))
    med = np.full_like(vals, np.nan)
    for i in range(len(dates)):
        s = ok & (dt == dt[i]) & (np.abs(dn - dn[i]) <= W_WINDOW)
        s[i] = False
        if s.sum() < MIN_REF:
            continue
        med[i] = np.nanmedian(vals[s], axis=0)
    return pd.DataFrame({
        "date": np.repeat(dates, vals.shape[1]),
        "hour": np.tile(wide.columns, len(dates)),
        "station": station, "kind": kind,
        "actual_n": vals.ravel(), "baseline_n": med.ravel(),
    })


def build_chain_arrays(all_base_df, chain):
    """15번과 같은 방식으로 (date, hour, daytype, is_event) × 역 행렬 4개를 만든다."""
    sub = all_base_df[all_base_df["station"].isin(chain)]
    idx = ["date", "hour", "daytype", "is_event"]
    piv = lambda kind, col: sub[sub.kind == kind].pivot_table(index=idx, columns="station", values=col).reindex(columns=chain)
    mats = [piv("승차", "actual_n"), piv("하차", "actual_n"), piv("승차", "baseline_n"), piv("하차", "baseline_n")]
    common = mats[0].index
    for m in mats[1:]:
        common = common.intersection(m.index)
    common = common.sort_values()
    return common, [m.loc[common].fillna(0.0).to_numpy() for m in mats]


# ---------------------------------------------------------------- 전파 수식 (15번 run_link_propagation 동일 + 조절 인자)
def cumulative_load(board, alight, drift_mode, stop_mask):
    net = board - alight
    if drift_mode == "균일분배":            # 15번 현행: 불일치를 체인 전체 K개 역에 똑같이 나눔 (무정차역 포함)
        adj = net - net.sum(axis=1, keepdims=True) / net.shape[1]
    elif drift_mode == "정차역분배":        # 불일치를 실제 정차하는 역에만 나눔
        n_stop = stop_mask.sum()
        adj = net - (net.sum(axis=1, keepdims=True) / n_stop) * stop_mask
    elif drift_mode == "보정없음":          # 체인 끝을 열린 경계로 둠 (통과 승객이 체인 밖에서 내림)
        adj = net
    else:
        raise ValueError(drift_mode)
    cs = np.cumsum(adj, axis=1)
    return cs - np.minimum(0.0, cs.min(axis=1, keepdims=True))


def propagate_chain(arrays, chain, origin_idx, dir_ratio=REF_DIR_RATIO, event_dir_ratio=None,
                    skip_stations=(), drift_mode="균일분배"):
    b_act, a_act, b_base, a_base = (x.copy() for x in arrays)
    if event_dir_ratio is None:
        b_act, a_act, b_base, a_base = (x * dir_ratio for x in (b_act, a_act, b_base, a_base))
    else:
        # 기점 초과 승차(행사 인파)만 별도 방향 비율, 나머지는 기준 비율
        excess = np.maximum(0.0, b_act[:, origin_idx] - b_base[:, origin_idx])
        origin_b = (b_act[:, origin_idx] - excess) * dir_ratio + excess * event_dir_ratio
        b_act, a_act, b_base, a_base = (x * dir_ratio for x in (b_act, a_act, b_base, a_base))
        b_act[:, origin_idx] = origin_b
    stop_mask = np.ones(len(chain))
    for i, st in enumerate(chain):
        if st in skip_stations:
            stop_mask[i] = 0.0
            for x in (b_act, a_act, b_base, a_base):
                x[:, i] = 0.0
    L_act = cumulative_load(b_act, a_act, drift_mode, stop_mask)
    L_base = cumulative_load(b_base, a_base, drift_mode, stop_mask)
    return L_act, L_base, np.maximum(0.0, L_act - L_base)


def summarize_peak(common, chain, origin_idx, cap, L_act, L_base, delta_L):
    """15번 단계 3과 동일: 평일 행사일 22시, 하류(m>=0) 역별 중앙값 → r(m), m_half."""
    hours = np.asarray(common.get_level_values("hour"))
    mask = ((hours == PEAK_HOUR) & np.asarray(common.get_level_values("is_event"), bool)
            & (np.asarray(common.get_level_values("daytype")) == "평일"))
    cols = list(range(origin_idx, len(chain)))
    dl = np.median(delta_L[mask][:, cols], axis=0)
    cong = np.median((L_act[mask][:, cols] / cap) * 100.0, axis=0)
    cong_base = np.median((L_base[mask][:, cols] / cap) * 100.0, axis=0)
    r = dl / (dl[0] + 1e-6)
    below = np.where(r <= 0.5)[0]
    m_half = int(below[0]) if len(below) else len(cols) - 1
    reached = bool(len(below))
    return pd.DataFrame({"m": range(len(cols)), "station": [chain[c] for c in cols],
                         "median_delta_L": dl, "norm_r_m": r,
                         "median_cong_act": cong, "median_cong_base": cong_base,
                         "m_half": m_half, "m_half_reached": reached, "n_days": int(mask.sum())})


# ---------------------------------------------------------------- 시나리오 정의
def scenarios():
    out = []
    for r in [0.75, 0.80, 0.85, 0.90, 0.95]:
        out.append(("방향분해비_균일", f"dir_ratio={r:.2f}", r, dict(dir_ratio=r)))
    for p in [0.60, 0.70, 0.80, 0.90, 0.95]:
        out.append(("행사인파_도심방면비", f"행사인파 도심비={p:.2f}", p, dict(event_dir_ratio=p)))
    out.append(("급행처리", "현행(3역 무정차·드리프트 6역 분배)", None, dict()))
    out.append(("급행처리", "드리프트 정차역만 분배", None, dict(drift_mode="정차역분배")))
    out.append(("급행처리", "둔촌오륜 정차 가정", None, dict(skip=EXPRESS_SKIP_DUNCHON_STOP)))
    out.append(("드리프트보정", "균일분배(현행)", None, dict()))
    out.append(("드리프트보정", "보정없음(열린 경계)", None, dict(drift_mode="보정없음")))
    return out


MODELS = [  # (호선, 열차, 체인, 정원, 급행 여부)
    ("9호선", "완행", CHAIN_LINE9, CAP_LINE9, False),
    ("9호선", "급행", CHAIN_LINE9, CAP_LINE9, True),
    ("5호선", "완행", CHAIN_LINE5, CAP_LINE5, False),
]


def main():
    print("[1] 패널·달력·행사 로드 및 ±140일 이동창 기준선 계산 (15번과 동일)...")
    panel = pd.read_parquet(os.path.join(PROC_DIR, "panel_all.parquet"))
    cal = pd.read_csv(os.path.join(PROC_DIR, "calendar.csv"), parse_dates=["date"])
    ev = pd.read_csv(os.path.join(PROC_DIR, "events_all.csv"), parse_dates=["date"])
    event_dates = pd.DatetimeIndex(ev["date"].unique())
    recs = [compute_station_baseline(panel, cal, event_dates, st, kd)
            for st in set(CHAIN_LINE9 + CHAIN_LINE5) for kd in ["승차", "하차"]]
    all_base_df = pd.concat([r for r in recs if r is not None], ignore_index=True)
    all_base_df = all_base_df.merge(cal[["date", "daytype"]], on="date", how="left")
    all_base_df["is_event"] = all_base_df["date"].isin(event_dates)

    chains = {}
    for line, train, chain, cap, is_exp in MODELS:
        if chain[0] not in chains:
            chains[chain[0]] = build_chain_arrays(all_base_df, chain)

    print("[2] 시나리오 실행...")
    rows = []
    for group, label, value, kw in scenarios():
        for line, train, chain, cap, is_exp in MODELS:
            if group == "급행처리" and not is_exp:
                continue  # 급행 처리 변형은 9호선 급행에만 의미 있음
            common, arrays = chains[chain[0]]
            origin_idx = chain.index("올림픽공원(9)" if line == "9호선" else "올림픽공원(5)")
            skip = kw.get("skip", EXPRESS_SKIP_CURRENT) if is_exp else ()
            res = summarize_peak(common, chain, origin_idx, cap, *propagate_chain(
                arrays, chain, origin_idx, dir_ratio=kw.get("dir_ratio", REF_DIR_RATIO),
                event_dir_ratio=kw.get("event_dir_ratio"), skip_stations=skip,
                drift_mode=kw.get("drift_mode", "균일분배")))
            res.insert(0, "시나리오값", value)
            res.insert(0, "시나리오", label)
            res.insert(0, "시나리오묶음", group)
            res.insert(3, "line", line)
            res.insert(4, "train_type", train)
            rows.append(res)
    results = pd.concat(rows, ignore_index=True)

    # 현행 시나리오 재현 확인 (보고서 수치)
    ref = results[(results["시나리오"] == "dir_ratio=0.85") & (results["m"] == 0)]
    print("\n[재현 확인] 현행 설정 기점 ΔL / 혼잡도 vs 4주차 보고서")
    for _, r in ref.iterrows():
        rep = REPORT_VALUES[(r["line"], r["train_type"])]
        print(f"  {r['line']} {r['train_type']}: ΔL {r['median_delta_L']:.0f}명 (보고서 {rep[0]}) | "
              f"혼잡도 {r['median_cong_act']:.1f}% (보고서 {rep[1]})")

    # 시나리오 × 모델 요약
    origin = results[results["m"] == 0].copy()
    ref_map = ref.set_index(["line", "train_type"])["median_delta_L"]
    ref_mhalf = results[(results["시나리오"] == "dir_ratio=0.85")].groupby(["line", "train_type"])["m_half"].first()
    last = results.groupby(["시나리오묶음", "시나리오", "line", "train_type"])["norm_r_m"].last().rename("r_체인끝")
    summary = origin.merge(last.reset_index(), on=["시나리오묶음", "시나리오", "line", "train_type"])
    summary["기점ΔL_현행대비_%"] = [
        (v / ref_map[(l, t)] - 1) * 100 for v, l, t in zip(summary["median_delta_L"], summary["line"], summary["train_type"])]
    summary["m_half_현행"] = [ref_mhalf[(l, t)] for l, t in zip(summary["line"], summary["train_type"])]
    summary = summary[["시나리오묶음", "시나리오", "시나리오값", "line", "train_type", "median_delta_L", "기점ΔL_현행대비_%",
                       "median_cong_act", "m_half", "m_half_reached", "m_half_현행", "r_체인끝", "n_days"]]
    summary = summary.rename(columns={"median_delta_L": "기점ΔL_명", "median_cong_act": "기점혼잡도_%"})

    results.to_csv(os.path.join(OUT_DIR, "subway_sensitivity_results.csv"), index=False, encoding="utf-8-sig")
    summary.to_csv(os.path.join(OUT_DIR, "subway_sensitivity_summary.csv"), index=False, encoding="utf-8-sig")

    pd.set_option("display.unicode.east_asian_width", True)
    pd.set_option("display.width", 200)
    print("\n[요약] 평일 행사일 22시 올림픽공원 기점")
    print(summary.drop(columns=["n_days"]).to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    unit_check(chains)
    plot(results, summary)


# ---------------------------------------------------------------- 단위 점검: 시간당 통과 인원 / 1편성 정원 vs PUZZLE 칸 혼잡도
def unit_check(chains):
    """
    15번의 혼잡도 = L(시간당 링크 통과 인원) / 1편성 정원. PUZZLE은 열차 1편성 기준 칸 혼잡도 실측 평균.
    평상시(비행사일) 같은 요일유형·시각에서 두 값을 비교하면, 비율 = 모델이 암묵적으로 가정한 '시간당 열차 1대' 대비
    실제 운행 횟수의 근사치가 된다 (비율 ≈ 시간당 운행 횟수라면 단위 불일치가 주원인).
    """
    if not os.path.exists(PUZZLE_SUMMARY):
        print("※ PUZZLE 요약 파일이 없어 단위 점검 생략")
        return
    pz = pd.read_csv(PUZZLE_SUMMARY, encoding="utf-8-sig")
    pz = pz[pz["방면"] == "도심방면"]
    dow_to_daytype = {"MON": "평일", "WED": "평일", "SAT": "토", "SUN": "일·공휴일"}
    out = []
    for line, train, chain, cap, is_exp in MODELS:
        if is_exp:
            continue
        common, arrays = chains[chain[0]]
        origin_idx = chain.index("올림픽공원(9)" if line == "9호선" else "올림픽공원(5)")
        L_act, L_base, _ = propagate_chain(arrays, chain, origin_idx)
        hours = np.asarray(common.get_level_values("hour"))
        daytype = np.asarray(common.get_level_values("daytype"))
        non_event = ~np.asarray(common.get_level_values("is_event"), bool)
        for _, p in pz[pz["호선"] == int(line[0])].iterrows():
            m = non_event & (daytype == dow_to_daytype[p["요일"]]) & (hours == p["시"])
            model_cong = float(np.median(L_base[m][:, origin_idx] / cap * 100))
            out.append({"line": line, "PUZZLE_요일": p["요일"], "시": p["시"], "방면": "도심방면",
                        "모델_평상시혼잡도_%(L/1편성정원)": model_cong, "PUZZLE_평균칸혼잡도_%": p["평균혼잡도"],
                        "배율(모델/PUZZLE)": model_cong / p["평균혼잡도"] if p["평균혼잡도"] else np.nan})
    uc = pd.DataFrame(out)
    uc.to_csv(os.path.join(OUT_DIR, "subway_sensitivity_unit_check.csv"), index=False, encoding="utf-8-sig")
    print("\n[단위 점검] 평상시 모델 혼잡도(시간당 인원/1편성 정원) vs PUZZLE 칸 혼잡도 (올림픽공원 출발 도심방면)")
    print(uc.to_string(index=False, float_format=lambda x: f"{x:.1f}"))


# ---------------------------------------------------------------- 차트
def plot(results, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for name in ["AppleGothic", "Malgun Gothic", "NanumGothic", "Noto Sans CJK KR"]:
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False

    ink, muted, grid, surface = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
    # 고정 순서 범주색 (dataviz 기본 팔레트 1~3번, CVD 검증 통과 순서)
    colors = {("9호선", "완행"): "#2a78d6", ("9호선", "급행"): "#eb6834", ("5호선", "완행"): "#1baf7a"}
    markers = {("9호선", "완행"): "o", ("9호선", "급행"): "s", ("5호선", "완행"): "^"}
    label = lambda l, t: f"{l} {t}" if l == "9호선" else "5호선 마천지선"

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), facecolor=surface)

    def style(ax, title):
        ax.set_facecolor(surface)
        ax.set_title(title, loc="left", fontsize=11, color=ink)
        ax.grid(axis="y", color=grid, linewidth=0.8, zorder=0)
        for s in ["top", "right", "left"]:
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(grid)
        ax.tick_params(colors=muted, labelsize=9, length=0)

    # (a)(b) 방향분해비 균일 / 행사인파 도심방면비 → 기점 ΔL
    for ax, group, xlabel, title in [
        (axes[0][0], "방향분해비_균일", "dir_ratio (모든 역 균일)", "① 방향분해비(균일) → 기점 ΔL  (r(m)·m_half는 항등적으로 불변)"),
        (axes[0][1], "행사인파_도심방면비", "행사 인파 도심방면 비율 (기준선 승객은 0.85 고정)", "② 행사 인파 방향비 → 기점 ΔL"),
    ]:
        sub = summary[summary["시나리오묶음"] == group]
        for key, g in sub.groupby(["line", "train_type"]):
            g = g.sort_values("시나리오값")
            ax.plot(g["시나리오값"], g["기점ΔL_명"], color=colors[key], marker=markers[key], markersize=7,
                    linewidth=2, label=label(*key), zorder=3)
            last = g.iloc[-1]
            lo, hi = int(g["m_half"].min()), int(g["m_half"].max())
            txt = f"m_half {lo}" if lo == hi else f"m_half {lo}~{hi}"
            if not g["m_half_reached"].all():
                txt = f"m_half >{hi} (체인 내 미도달)"
            ax.annotate(txt,
                        (last["시나리오값"], last["기점ΔL_명"]), xytext=(6, 0), textcoords="offset points",
                        fontsize=8, color=muted, va="center")
        ax.axvline(0.85, color=muted, linewidth=0.8, linestyle=":", zorder=1)
        ax.set_xlabel(xlabel, color=muted, fontsize=9)
        ax.set_ylabel("기점 ΔL 중앙값 (명/시)", color=muted, fontsize=9)
        ax.set_ylim(bottom=0)
        style(ax, title)
    axes[0][0].legend(frameon=False, fontsize=9, loc="lower right", labelcolor=ink)

    # (c) 잔류율 곡선: 현행 vs 드리프트 보정 없음
    ax = axes[1][0]
    for key in colors:
        for scen, ls in [("균일분배(현행)", "-"), ("보정없음(열린 경계)", "--")]:
            g = results[(results["시나리오"] == scen) & (results["line"] == key[0]) & (results["train_type"] == key[1])]
            ax.plot(g["m"], g["norm_r_m"], color=colors[key], linestyle=ls, marker=markers[key], markersize=6,
                    linewidth=2, label=f"{label(*key)} · {'현행' if ls == '-' else '보정 없음'}", zorder=3)
    ax.axhline(0.5, color=muted, linewidth=0.8, linestyle=":")
    ax.set_xticks(range(0, 4))
    ax.set_xlabel("올림픽공원으로부터 하류 홉 수 m", color=muted, fontsize=9)
    ax.set_ylabel("잔류율 r(m) = ΔL(m)/ΔL(0)", color=muted, fontsize=9)
    style(ax, "③ 드리프트 보정(체인 끝 경계) 유무 → 잔류율 곡선")
    ax.set_ylim(0, 1.2)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left", labelcolor=ink, ncol=2)

    # (d) 급행 처리 변형 → 기점 ΔL, m_half
    ax = axes[1][1]
    sub = summary[summary["시나리오묶음"] == "급행처리"].reset_index(drop=True)
    y = np.arange(len(sub))[::-1]
    ax.barh(y, sub["기점ΔL_명"], color=colors[("9호선", "급행")], height=0.5, zorder=2)
    for yi, (_, r) in zip(y, sub.iterrows()):
        mh = f"m_half {int(r['m_half'])}" if r["m_half_reached"] else f"m_half >{int(r['m_half'])} (체인 내 미도달)"
        ax.text(r["기점ΔL_명"] * 1.01, yi, f"{r['기점ΔL_명']:.0f}명 · {mh}",
                va="center", fontsize=8.5, color=muted)
    ax.set_yticks(y, sub["시나리오"], fontsize=9, color=ink)
    ax.set_xlim(0, sub["기점ΔL_명"].max() * 1.6)
    ax.set_xlabel("기점 ΔL 중앙값 (명/시)", color=muted, fontsize=9)
    style(ax, "④ 9호선 급행 처리 방식 → 기점 ΔL·m_half")
    ax.grid(axis="x", color=grid, linewidth=0.8, zorder=0)
    ax.grid(axis="y", visible=False)

    fig.suptitle("지하철 혼잡 전파 모델 가정 민감도 — 평일 행사일 22시 올림픽공원 기점", x=0.01, ha="left",
                 fontsize=13, color=ink)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "subway_sensitivity.png")
    fig.savefig(path, dpi=150, facecolor=surface)
    plt.close(fig)
    print(f"\n저장: {path}")


if __name__ == "__main__":
    main()
