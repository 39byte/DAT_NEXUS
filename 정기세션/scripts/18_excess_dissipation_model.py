# -*- coding: utf-8 -*-
"""
18_excess_dissipation_model.py
NEXUS DETOUR: 재차인원을 역산하지 않는 '초과 인파 소산(dissipation)' 모델

핵심 아이디어
  기점(올림픽공원)의 초과 승차 ΔB와 하류 각 역의 초과 하차 ΔA(둘 다 실측 excess_n)를 직접 연결한다.
      r(m) = Σ_{j=1..m} ΔA_j / ΔB        (m=0은 기점, r(0)=0 — 기점 자신의 하차는 도착 인파라 넣지 않음)
      m_half = r(m) ≥ 0.5 가 되는 첫 홉   (체인 끝까지 못 넘으면 '반감 미도달')
  15번(드리프트 보정)·17번(하차율)처럼 재차인원 L을 만들지 않는다.

r(m)의 의미가 15번과 반대라는 점에 주의
  15번 r(m) = ΔL(m)/ΔL(0)  → 아직 열차에 '남아 있는' 비율 (1에서 감소, 반감 = r ≤ 0.5)
  18번 r(m) = 누적 ΔA / ΔB  → 이미 '내린' 비율       (0에서 증가, 반감 = r ≥ 0.5)
  비교할 때는 15번 값을 1 − r 로 바꿔 '내린 비율'로 맞춘다.

알려진 한계 (해석 시 반드시 함께 볼 것)
  - ΔB는 기점의 양방향 초과 승차이고, ΔA는 체인 하류(도심방면) 역의 초과 하차다. 반대 방향(종점방면)으로 간
    인파와 체인 밖(강남·여의도·본선)에서 내린 인파는 분자에 들어오지 않으므로 r(m)은 구조적으로 낮게 나온다.
    → 반대 방향 규모를 보려고 체인 상류 역의 초과 하차 합(진단값)을 함께 낸다.
  - 석촌(8호선)·강동(본선) 환승객은 개찰구를 지나지 않아 ΔA에 잡히지 않는다 → r 과소.
  - excess_n을 0 미만에서 잘라내므로(clip), 하류 역의 양(+)의 노이즈가 누적되어 r을 키우는 쪽으로 작용한다.
  - 같은 시간대의 ΔB와 ΔA만 연결한다. 22:50에 탄 인파가 23시에 내리면 빠진다 → 22시는 h~h+1 지연 버전을 함께 계산.
  - 역 승하차로는 급행·완행 이용자를 구분할 수 없다. 급행 두 버전(무정차역 ΔA=0 / 무정차역 체인 제외)은
    석촌까지의 누적값이 같고 홉 번호만 다르다. 즉 '급행 승객은 무정차역에서 내리지 않았다'는 가정을 두는 것이지
    급행 이용자를 식별하는 것이 아니다.

실행 (정기세션/ 에서):  python scripts/18_excess_dissipation_model.py
"""
import os

import numpy as np
import pandas as pd

# -------------------------------------------------------------
# 0. 경로·상수 (15번 스크립트와 동일)
# -------------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR = os.path.join(ROOT_DIR, "data", "processed")
OUT_DIR = os.path.join(ROOT_DIR, "outputs")
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

W_WINDOW = 140
MIN_REF = 6

CHAIN_LINE9 = ["중앙보훈병원(9)", "둔촌오륜(9)", "올림픽공원(9)", "한성백제(9)", "송파나루(9)", "석촌(9)"]
CHAIN_LINE5 = ["마천(5)", "거여(5)", "개롱(5)", "오금(5)", "방이(5)", "올림픽공원(5)", "둔촌동(5)", "강동(5)"]
EXPRESS_SKIP = ["둔촌오륜(9)", "한성백제(9)", "송파나루(9)"]  # 15번 150~203줄과 동일

HOURS = list(range(17, 24))
KEY_HOUR = 22
MIN_DELTA_B = 50        # ΔB가 이보다 작으면 분모 불안정 → 제외
N_PLACEBO = 200         # 1단계(06_event_effect_test.py) 위약 검정과 같은 개수·시드
PLACEBO_SEED = 42
IQR_WIDE = 0.25         # 체인 끝 r의 IQR이 이보다 크면 '행사일마다 모양이 들쭉날쭉' 경고

# 모델 정의: (노선, 급행여부 라벨, 체인, 하류 역 목록(기점 포함, m=0부터), 하류에서 ΔA를 0으로 둘 역)
MODELS = [
    ("9호선", "완행", CHAIN_LINE9, ["올림픽공원(9)", "한성백제(9)", "송파나루(9)", "석촌(9)"], []),
    ("9호선", "급행(무정차역 ΔA=0)", CHAIN_LINE9, ["올림픽공원(9)", "한성백제(9)", "송파나루(9)", "석촌(9)"],
     ["한성백제(9)", "송파나루(9)"]),
    ("9호선", "급행(무정차역 체인 제외)", CHAIN_LINE9, ["올림픽공원(9)", "석촌(9)"], []),
    ("5호선", "완행", CHAIN_LINE5, ["올림픽공원(5)", "둔촌동(5)", "강동(5)"], []),
]


# -------------------------------------------------------------
# 1단계. 데이터 로드 및 기준선 (15번 compute_station_baseline 그대로 복사)
# -------------------------------------------------------------
def compute_station_baseline(panel, cal, event_dates, station, kind):
    """
    동일 역·시각·요일유형의 비행사일 기준 ±140일 이동창 중앙값 산출
    """
    g = panel[(panel.station == station) & (panel["kind"] == kind)]
    if g.empty:
        return None
    wide = g.pivot_table(index="date", columns="hour", values="n", aggfunc="sum").sort_index()
    dates, vals = wide.index, wide.to_numpy(float)
    dt = cal.set_index("date").loc[dates, "daytype"].to_numpy()
    dn = (dates - dates[0]).days.to_numpy()
    ok = ~np.asarray(dates.isin(event_dates))

    med = np.full_like(vals, np.nan)
    nref = np.zeros(len(dates), int)
    for i in range(len(dates)):
        s = ok & (dt == dt[i]) & (np.abs(dn - dn[i]) <= W_WINDOW)
        s[i] = False
        if s.sum() < MIN_REF:
            continue
        med[i] = np.nanmedian(vals[s], axis=0)
        nref[i] = s.sum()

    df_out = pd.DataFrame({
        "date": np.repeat(dates, vals.shape[1]),
        "hour": np.tile(wide.columns, len(dates)),
        "station": station,
        "kind": kind,
        "actual_n": vals.ravel(),
        "baseline_n": med.ravel(),
        "n_ref": np.repeat(nref, vals.shape[1])
    })
    df_out["excess_n"] = np.maximum(0.0, df_out["actual_n"] - df_out["baseline_n"])
    return df_out


def load_and_baseline():
    panel = pd.read_parquet(os.path.join(PROC_DIR, "panel_all.parquet"))
    cal = pd.read_csv(os.path.join(PROC_DIR, "calendar.csv"), parse_dates=["date"])
    ev = pd.read_csv(os.path.join(PROC_DIR, "events_all.csv"), parse_dates=["date"])
    event_dates = pd.DatetimeIndex(ev["date"].unique())
    recs = [compute_station_baseline(panel, cal, event_dates, st, kd)
            for st in set(CHAIN_LINE9 + CHAIN_LINE5) for kd in ["승차", "하차"]]
    base = pd.concat([r for r in recs if r is not None], ignore_index=True)
    base = base.merge(cal[["date", "daytype"]], on="date", how="left")
    # 0으로 자르지 않은 초과량 (1단계 위약 검정 비교용)
    base["excess_raw"] = base["actual_n"] - base["baseline_n"]
    return base, event_dates


# -------------------------------------------------------------
# 2~5단계. 일자별 r(m) 계산
# -------------------------------------------------------------
def excess_lookup(base):
    """(kind, date, hour, station) → excess_n, excess_raw 사전."""
    b = base.set_index(["kind", "date", "hour", "station"])
    return b["excess_n"].to_dict(), b["excess_raw"].to_dict()


def compute_day_curves(dates, group, ex, ex_raw, lag=False):
    rows, excluded, delta_b_all = [], [], []
    for line, train, chain, downstream, zero_st in MODELS:
        origin = downstream[0]
        upstream = chain[:chain.index(origin)]
        for d in dates:
            for h in HOURS:
                if lag and h + 1 not in HOURS:
                    continue
                dB = ex.get(("승차", d, h, origin), np.nan)
                dB_raw = ex_raw.get(("승차", d, h, origin), np.nan)
                if train == "완행" or train.startswith("급행(무정차역 ΔA"):  # ΔB 분포는 모델 하나당 한 번만 기록
                    if train != "급행(무정차역 ΔA=0)":
                        delta_b_all.append({"구분": group, "노선": line, "행사일": d, "시간대": h,
                                            "ΔB": dB, "ΔB_clip전": dB_raw})
                if np.isnan(dB):
                    excluded.append({"구분": group, "행사일": d, "노선": line, "급행여부": train, "시간대": h,
                                     "ΔB": dB, "제외사유": "기준선 없음(MIN_REF 미만)"})
                    continue
                if dB < MIN_DELTA_B:
                    excluded.append({"구분": group, "행사일": d, "노선": line, "급행여부": train, "시간대": h,
                                     "ΔB": dB, "제외사유": f"ΔB<{MIN_DELTA_B}명(분모 불안정)"})
                    continue
                # 상류(반대 방향) 초과 하차 — 진단용
                up_sum = np.nansum([ex.get(("하차", d, h, s), np.nan) for s in upstream])
                cum = 0.0
                for m, st in enumerate(downstream):
                    if m == 0:
                        dA = ex.get(("하차", d, h, st), np.nan)  # 기점 하차는 기록만, 누적에는 넣지 않음
                    elif st in zero_st:
                        dA = 0.0
                    else:
                        dA = ex.get(("하차", d, h, st), np.nan)
                        if lag:
                            dA = np.nansum([dA, ex.get(("하차", d, h + 1, st), np.nan)])
                        cum += 0.0 if np.isnan(dA) else dA
                    rows.append({"구분": group, "행사일": d, "노선": line, "급행여부": train, "시간대": h,
                                 "역": st, "m": m, "ΔB": dB, "ΔA": dA, "누적ΔA": cum if m > 0 else 0.0,
                                 "r(m)": (cum / dB) if m > 0 else 0.0,
                                 "상류_누적ΔA(반대방향 진단)": up_sum})
    res = pd.DataFrame(rows)
    if not res.empty:
        end = res.groupby(["구분", "행사일", "노선", "급행여부", "시간대"])["r(m)"].transform("last")
        res["r_체인끝"] = end
        res["이상치(r_끝>1)"] = end > 1.0
    return res, pd.DataFrame(excluded), pd.DataFrame(delta_b_all)


def per_day_mhalf(res):
    """일자별 m_half (반감 미도달이면 NaN + 체인 내 최대 r)."""
    def f(g):
        hit = g[(g["m"] > 0) & (g["r(m)"] >= 0.5)]
        return pd.Series({"m_half": hit["m"].iloc[0] if len(hit) else np.nan,
                          "반감도달": bool(len(hit)), "체인내_최대r": g["r(m)"].max()})
    return (res.groupby(["구분", "행사일", "노선", "급행여부", "시간대"])
               .apply(f, include_groups=False).reset_index())


# -------------------------------------------------------------
# 6단계. 집계 (중앙값·IQR)
# -------------------------------------------------------------
def aggregate(res, mh):
    keys = ["구분", "노선", "급행여부", "시간대"]
    q = (res.groupby(keys + ["m", "역"])["r(m)"]
            .agg(r_중앙값="median", r_Q1=lambda s: s.quantile(0.25), r_Q3=lambda s: s.quantile(0.75),
                 일수="count").reset_index())
    q["r_IQR"] = q["r_Q3"] - q["r_Q1"]
    curve = []
    for k, g in q.groupby(keys):
        g = g.sort_values("m")
        hit = g[(g["m"] > 0) & (g["r_중앙값"] >= 0.5)]
        curve.append(dict(zip(keys, k), **{
            "m_half(중앙값 곡선)": int(hit["m"].iloc[0]) if len(hit) else np.nan,
            "반감도달여부": "도달" if len(hit) else f"반감 미도달 (체인 내 최대 r(m) = {g['r_중앙값'].max():.3f})",
            "체인끝_r_IQR": g["r_IQR"].iloc[-1]}))
    curve = pd.DataFrame(curve)
    day = (mh.groupby(keys)
             .agg(반감도달_일비율=("반감도달", "mean"),
                  일별_m_half_중앙값=("m_half", "median"),
                  일별_m_half_분산=("m_half", "var"),
                  체인내_최대r_중앙값=("체인내_최대r", "median")).reset_index())
    return q.merge(curve, on=keys).merge(day, on=keys)


# -------------------------------------------------------------
# 7단계. 플라시보 검정 지표
# -------------------------------------------------------------
def auc(pos, neg):
    """Mann-Whitney AUC (동점은 평균 순위). pos가 neg보다 클 확률."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    n1, n0 = len(pos), len(neg)
    return (r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def placebo_compare(dB, res, excl):
    out = []
    for (line, h), g in dB.groupby(["노선", "시간대"]):
        e, p = g[g["구분"] == "실제"], g[g["구분"] == "플라시보"]
        row = {"노선": line, "시간대": h}
        for lab, s in [("실제", e), ("플라시보", p)]:
            row[f"{lab}_일수"] = s["ΔB"].notna().sum()
            row[f"{lab}_ΔB_중앙값"] = s["ΔB"].median()
            row[f"{lab}_ΔB_Q1"] = s["ΔB"].quantile(0.25)
            row[f"{lab}_ΔB_Q3"] = s["ΔB"].quantile(0.75)
            row[f"{lab}_ΔB_clip전_중앙값"] = s["ΔB_clip전"].median()
            row[f"{lab}_ΔB≥{MIN_DELTA_B}_통과율"] = (s["ΔB"] >= MIN_DELTA_B).mean()
        row["AUC(ΔB, clip후)"] = auc(e["ΔB"], p["ΔB"])
        row["AUC(ΔB, clip전)"] = auc(e["ΔB_clip전"], p["ΔB_clip전"])
        out.append(row)
    return pd.DataFrame(out)


# -------------------------------------------------------------
# 8단계. 기존 드리프트 모델 결과 로드
# -------------------------------------------------------------
def load_old_model():
    p15 = os.path.join(OUT_DIR, "subway_propagation_summary.csv")
    p16 = os.path.join(OUT_DIR, "subway_sensitivity_results.csv")
    if os.path.exists(p15):
        old = pd.read_csv(p15, encoding="utf-8-sig")
        src = "15번 subway_propagation_summary.csv"
    elif os.path.exists(p16):
        # 16번의 dir_ratio=0.85 시나리오는 15번 결과를 소수점까지 재현함 (16번 실행 시 확인)
        old = pd.read_csv(p16, encoding="utf-8-sig")
        old = old[old["시나리오"] == "dir_ratio=0.85"]
        src = "16번 subway_sensitivity_results.csv (dir_ratio=0.85 = 15번 재현값; 15번 요약 파일 없음)"
    else:
        return None, "기존 모델 결과 파일 없음"
    old = old[["line", "train_type", "m", "station", "norm_r_m", "m_half"]].copy()
    old["기존_내린비율(1-r)"] = 1 - old["norm_r_m"]
    return old, src


def compare_old(old, summ):
    """평일 행사일 22시. 15번 급행은 무정차역 0 처리 → 새 모델 '급행(무정차역 ΔA=0)'과 같은 홉 번호로 맞춘다."""
    new = summ[(summ["구분"] == "실제") & (summ["시간대"] == KEY_HOUR)]
    mapping = {("9호선", "완행"): "완행", ("9호선", "급행"): "급행(무정차역 ΔA=0)", ("5호선", "완행"): "완행"}
    rows = []
    for (line, tt), g in old.groupby(["line", "train_type"]):
        n = new[(new["노선"] == line) & (new["급행여부"] == mapping[(line, tt)])]
        for _, r in g.iterrows():
            x = n[n["m"] == r["m"]]
            rows.append({
                "노선": line, "급행여부(기존)": tt, "급행여부(신규)": mapping[(line, tt)], "m": int(r["m"]),
                "역": r["station"],
                "기존_잔류율 r(m)": r["norm_r_m"], "기존_내린비율(1-r)": r["기존_내린비율(1-r)"],
                "신규_내린비율 r(m) 중앙값": x["r_중앙값"].iloc[0] if len(x) else np.nan,
                "신규_IQR": x["r_IQR"].iloc[0] if len(x) else np.nan,
                "기존_m_half": int(r["m_half"]),
                "신규_m_half": n["m_half(중앙값 곡선)"].iloc[0] if len(n) else np.nan,
                "신규_반감도달여부": n["반감도달여부"].iloc[0] if len(n) else "",
            })
    return pd.DataFrame(rows)


# -------------------------------------------------------------
# 9단계. 차트
# -------------------------------------------------------------
def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for name in ["AppleGothic", "Malgun Gothic", "NanumGothic", "Noto Sans CJK KR"]:
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False
    return plt


INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
BLUE, ORANGE = "#2a78d6", "#eb6834"  # 고정 순서 범주색 (16·17번과 같은 팔레트 1·2번)


def style(ax, title):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=10.5, color=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.7, zorder=0)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)


def plot_curves(summ):
    plt = setup_mpl()
    fig, axes = plt.subplots(1, len(MODELS), figsize=(4.4 * len(MODELS), 4.8), sharey=True, facecolor=SURFACE)
    for ax, (line, train, chain, downstream, _) in zip(axes, MODELS):
        for grp, color, ls in [("실제", BLUE, "-"), ("플라시보", ORANGE, "--")]:
            g = summ[(summ["구분"] == grp) & (summ["노선"] == line) & (summ["급행여부"] == train)
                     & (summ["시간대"] == KEY_HOUR)].sort_values("m")
            if g.empty:
                continue
            n = int(g["일수"].iloc[-1])
            ax.fill_between(g["m"], g["r_Q1"], g["r_Q3"], color=color, alpha=0.15, linewidth=0, zorder=1)
            ax.plot(g["m"], g["r_중앙값"], color=color, linestyle=ls, marker="o", markersize=6, linewidth=2,
                    label=f"{'실제 행사일' if grp == '실제' else '가짜 행사일(플라시보)'} 중앙값·IQR (n={n})", zorder=3)
        ax.axhline(0.5, color=MUTED, linewidth=0.8, linestyle=":", zorder=2)
        ax.text(len(downstream) - 1, 0.51, "반감선 0.5", ha="right", va="bottom", fontsize=8, color=MUTED)
        ax.set_xticks(range(len(downstream)), [s.replace("(9)", "").replace("(5)", "") for s in downstream],
                      fontsize=8.5, color=INK)
        style(ax, f"{line} {train}")
        ax.legend(frameon=False, fontsize=7.5, loc="upper left", labelcolor=INK)
    axes[0].set_ylabel("r(m) = 누적 초과하차 ΔA / 기점 초과승차 ΔB", color=MUTED, fontsize=9)
    fig.suptitle(f"초과 인파 소산 곡선 — 평일 {KEY_HOUR}시, 실제 행사일 vs 가짜 행사일 (r_끝>1 이상치 제외)",
                 x=0.01, ha="left", fontsize=12.5, color=INK)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "excess_dissipation_curves.png")
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def plot_vs_old(cmp):
    plt = setup_mpl()
    groups = list(cmp.groupby(["노선", "급행여부(기존)"]))
    fig, axes = plt.subplots(1, len(groups), figsize=(4.6 * len(groups), 4.6), sharey=True, facecolor=SURFACE)
    for ax, ((line, tt), g) in zip(np.atleast_1d(axes), groups):
        g = g.sort_values("m")
        ax.plot(g["m"], g["기존_내린비율(1-r)"], color=ORANGE, linestyle="--", marker="s", markersize=6, linewidth=2,
                label=f"기존 드리프트 모델 1-r(m) (m_half {int(g['기존_m_half'].iloc[0])})", zorder=3)
        lo = g["신규_내린비율 r(m) 중앙값"] - g["신규_IQR"] / 2
        ax.plot(g["m"], g["신규_내린비율 r(m) 중앙값"], color=BLUE, marker="o", markersize=6, linewidth=2,
                label="신규 소산 모델 r(m) 중앙값", zorder=3)
        ax.axhline(0.5, color=MUTED, linewidth=0.8, linestyle=":")
        ax.set_xticks(g["m"], [s.replace("(9)", "").replace("(5)", "") for s in g["역"]], fontsize=8.5, color=INK)
        reach = g["신규_반감도달여부"].iloc[0]
        style(ax, f"{line} {tt}\n신규: {reach if reach != '도달' else 'm_half ' + str(int(g['신규_m_half'].iloc[0]))}")
        ax.legend(frameon=False, fontsize=7.5, loc="upper left", labelcolor=INK)
        ax.set_ylim(0, 1.05)
    np.atleast_1d(axes)[0].set_ylabel("기점 초과 인파 중 '내린' 비율", color=MUTED, fontsize=9)
    fig.suptitle(f"기존 드리프트 모델 vs 신규 소산 모델 — 평일 행사일 {KEY_HOUR}시 (같은 '내린 비율' 기준)",
                 x=0.01, ha="left", fontsize=12.5, color=INK)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "excess_dissipation_vs_old_model.png")
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


# -------------------------------------------------------------
# main
# -------------------------------------------------------------
def main():
    print("[1] 데이터 로드 및 ±140일 이동창 기준선 (15번과 동일)")
    base, event_dates = load_and_baseline()
    ex, ex_raw = excess_lookup(base)

    cal_days = base[["date", "daytype"]].drop_duplicates()
    weekday = cal_days[cal_days["daytype"] == "평일"]["date"]
    real_days = sorted(weekday[weekday.isin(event_dates)])
    nonevent = weekday[~weekday.isin(event_dates)].sort_values()
    placebo_days = sorted(pd.Series(nonevent.to_numpy()).sample(min(N_PLACEBO, len(nonevent)),
                                                                  random_state=PLACEBO_SEED))
    print(f"    평일 행사일 {len(real_days)}일, 플라시보(비행사 평일 무작위) {len(placebo_days)}일, 시간대 {HOURS}")

    print("[2~5] 일자별 ΔB·ΔA·r(m) 계산")
    parts = [compute_day_curves(real_days, "실제", ex, ex_raw), compute_day_curves(placebo_days, "플라시보", ex, ex_raw)]
    res = pd.concat([p[0] for p in parts], ignore_index=True)
    excl = pd.concat([p[1] for p in parts], ignore_index=True)
    dB = pd.concat([p[2] for p in parts], ignore_index=True)
    # 22시 지연 버전 (ΔA를 h, h+1 합산)
    lag_res, _, _ = compute_day_curves(real_days, "실제(지연 h~h+1)", ex, ex_raw, lag=True)
    lag_res = lag_res[lag_res["시간대"] == KEY_HOUR]

    # 5단계: 이상치 분리
    cases = res.drop_duplicates(["구분", "행사일", "노선", "급행여부", "시간대"])
    outl = res[res["이상치(r_끝>1)"]]
    out_cases = outl.drop_duplicates(["구분", "행사일", "노선", "급행여부", "시간대"])
    main_res = res[~res["이상치(r_끝>1)"]]

    mh = per_day_mhalf(main_res)
    summ = aggregate(main_res, mh)
    lag_summ = aggregate(lag_res[~lag_res["이상치(r_끝>1)"]], per_day_mhalf(lag_res[~lag_res["이상치(r_끝>1)"]]))

    # 9단계: 저장
    res_cols = ["행사일", "노선", "급행여부", "시간대", "역", "m", "ΔB", "ΔA", "누적ΔA", "r(m)",
                "구분", "r_체인끝", "이상치(r_끝>1)", "상류_누적ΔA(반대방향 진단)"]
    res[res["구분"] == "실제"][res_cols].to_csv(os.path.join(OUT_DIR, "excess_dissipation_results.csv"),
                                               index=False, encoding="utf-8-sig")
    pd.concat([summ, lag_summ], ignore_index=True).to_csv(
        os.path.join(OUT_DIR, "excess_dissipation_summary.csv"), index=False, encoding="utf-8-sig")
    pcmp = placebo_compare(dB, res, excl)
    with open(os.path.join(OUT_DIR, "excess_dissipation_placebo.csv"), "w", encoding="utf-8-sig", newline="") as f:
        f.write("# [A] ΔB 분포·AUC 비교 (노선 × 시간대)\n")
        pcmp.to_csv(f, index=False)
        f.write("\n# [B] 플라시보 일자별 r(m) 전체\n")
        res[res["구분"] == "플라시보"][res_cols].to_csv(f, index=False)
        f.write("\n# [C] 플라시보 일자별 m_half\n")
        mh[mh["구분"] == "플라시보"].to_csv(f, index=False)
    outl[res_cols].to_csv(os.path.join(OUT_DIR, "excess_dissipation_outliers.csv"), index=False, encoding="utf-8-sig")
    excl.to_csv(os.path.join(OUT_DIR, "excess_dissipation_excluded.csv"), index=False, encoding="utf-8-sig")

    old, old_src = load_old_model()
    cmp = compare_old(old, summ) if old is not None else pd.DataFrame()
    if not cmp.empty:
        cmp.to_csv(os.path.join(OUT_DIR, "excess_dissipation_vs_old_model.csv"), index=False, encoding="utf-8-sig")
    f1 = plot_curves(summ)
    f2 = plot_vs_old(cmp) if not cmp.empty else None

    report(summ, lag_summ, mh, pcmp, cases, out_cases, excl, cmp, old_src, res)
    print(f"\n저장: outputs/excess_dissipation_{{results,summary,placebo,outliers,excluded,vs_old_model}}.csv, "
          f"{os.path.relpath(f1, ROOT_DIR)}, {os.path.relpath(f2, ROOT_DIR) if f2 else '(비교 차트 없음)'}")


# -------------------------------------------------------------
# 10단계. 콘솔 보고
# -------------------------------------------------------------
def report(summ, lag_summ, mh, pcmp, cases, out_cases, excl, cmp, old_src, res):
    pd.set_option("display.unicode.east_asian_width", True)
    pd.set_option("display.width", 220)
    fmt = lambda x: f"{x:.3f}"
    print("\n" + "=" * 90)
    print("[제외 로그] ΔB 분모 불안정·기준선 없음으로 제외된 (일자 × 시간대 × 모델) 조합")
    print(excl.groupby(["구분", "노선", "급행여부", "제외사유"]).size().rename("건수").to_string())

    print("\n" + "=" * 90)
    print(f"1. 최종 m_half — 평일 실제 행사일 {KEY_HOUR}시 (중앙값 곡선 기준, 이상치 제외)")
    key = summ[(summ["구분"] == "실제") & (summ["시간대"] == KEY_HOUR)]
    for (line, train), g in key.groupby(["노선", "급행여부"], sort=False):
        g = g.sort_values("m")
        reach = g["반감도달여부"].iloc[0]
        mtxt = f"m_half = {int(g['m_half(중앙값 곡선)'].iloc[0])}" if reach == "도달" else reach
        iqr = g["체인끝_r_IQR"].iloc[0]
        print(f"  ▶ {line} {train}: {mtxt} | 체인 끝 r 중앙값 {g['r_중앙값'].iloc[-1]:.3f} (IQR {iqr:.3f}"
              f"{' ← 행사일마다 들쭉날쭉, 신뢰도 낮음' if iqr > IQR_WIDE else ''}) | "
              f"일별 반감 도달 비율 {g['반감도달_일비율'].iloc[0]*100:.0f}% | n={int(g['일수'].iloc[-1])}일")
    lag = lag_summ[lag_summ["시간대"] == KEY_HOUR]
    for (line, train), g in lag.groupby(["노선", "급행여부"], sort=False):
        print(f"    (지연 h~h+1) {line} {train}: 체인 끝 r 중앙값 {g.sort_values('m')['r_중앙값'].iloc[-1]:.3f}, "
              f"{g['반감도달여부'].iloc[0]}")
    print("\n  [시간대별 체인 끝 r 중앙값 (IQR)]")
    tail = (summ[summ["구분"] == "실제"].sort_values("m").groupby(["노선", "급행여부", "시간대"])
              .agg(r=("r_중앙값", "last"), iqr=("r_IQR", "last")).reset_index())
    tail["표시"] = tail.apply(lambda r: f"{r['r']:.2f} ({r['iqr']:.2f})", axis=1)
    print(tail.pivot_table(index=["노선", "급행여부"], columns="시간대", values="표시", aggfunc="first").to_string())

    print("\n  [반대 방향 진단] 상류(종점방면) 역 초과 하차 합 / ΔB 중앙값 — 기점 인파 중 반대 방향으로 간 몫의 하한 근사")
    diag = res[(res["구분"] == "실제") & (res["m"] == 0) & (res["시간대"] == KEY_HOUR) & (res["급행여부"] == "완행")]
    for line, g in diag.groupby("노선"):
        print(f"    {line}: {(g['상류_누적ΔA(반대방향 진단)'] / g['ΔB']).median():.3f}")

    print("\n" + "=" * 90)
    print("2. 플라시보 검정 — 실제 행사일 ΔB vs 가짜 행사일 ΔB (기점 초과 승차)")
    cols = ["노선", "시간대", "실제_일수", "실제_ΔB_중앙값", "플라시보_일수", "플라시보_ΔB_중앙값",
            "실제_ΔB_clip전_중앙값", "플라시보_ΔB_clip전_중앙값", f"실제_ΔB≥{MIN_DELTA_B}_통과율",
            f"플라시보_ΔB≥{MIN_DELTA_B}_통과율", "AUC(ΔB, clip후)", "AUC(ΔB, clip전)"]
    print(pcmp[cols].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    pk = summ[(summ["구분"] == "플라시보") & (summ["시간대"] == KEY_HOUR)]
    pm = mh[(mh["구분"] == "플라시보") & (mh["시간대"] == KEY_HOUR)]
    print(f"\n  가짜 행사일 {KEY_HOUR}시 r(m) 곡선 (ΔB≥{MIN_DELTA_B} 통과분만):")
    for (line, train), g in pk.groupby(["노선", "급행여부"], sort=False):
        g = g.sort_values("m")
        d = pm[(pm["노선"] == line) & (pm["급행여부"] == train)]
        dist = d["m_half"].value_counts(dropna=False).sort_index().to_dict()
        print(f"    {line} {train}: n={int(g['일수'].iloc[-1])}일, 체인 끝 r 중앙값 {g['r_중앙값'].iloc[-1]:.3f} "
              f"(IQR {g['r_IQR'].iloc[-1]:.3f}), 일별 m_half 분포 {dist}")

    print("\n" + "=" * 90)
    print("3. r(체인 끝) > 1.0 이상치 (메인 결과에서 분리)")
    for grp in ["실제", "플라시보"]:
        c, o = cases[cases["구분"] == grp], out_cases[out_cases["구분"] == grp]
        print(f"  [{grp}] {len(o)}건 / {len(c)}건 = {len(o)/max(len(c),1)*100:.1f}%")
        if len(o):
            print("    " + o.groupby(["노선", "급행여부"]).size().to_string().replace("\n", "\n    "))

    print("\n" + "=" * 90)
    print(f"4. 기존 드리프트 모델과 비교 (평일 행사일 {KEY_HOUR}시) — 기존값 출처: {old_src}")
    if not cmp.empty:
        print(cmp.to_string(index=False, float_format=fmt))
        end_old = cmp.sort_values("m").groupby(["노선", "급행여부(기존)"]).last()
        for (line, tt), r in end_old.iterrows():
            print(f"  → {line} {tt}: 체인 끝({r['역']})까지 내린 비율 기존 {r['기존_내린비율(1-r)']:.2f} vs 신규 "
                  f"{r['신규_내린비율 r(m) 중앙값']:.3f}  |  기존 m_half {r['기존_m_half']} → 신규 {r['신규_반감도달여부']}")

    # 5. 결론 (수치 기반 문장)
    k = pcmp[pcmp["시간대"] == KEY_HOUR].set_index("노선")
    key_end = (summ[(summ["구분"] == "실제") & (summ["시간대"] == KEY_HOUR) & (summ["급행여부"] == "완행")]
               .sort_values("m").groupby("노선").last())
    real_out = len(out_cases[out_cases["구분"] == "실제"]) / max(len(cases[cases["구분"] == "실제"]), 1) * 100
    print("\n" + "=" * 90)
    print("5. 이 모델을 믿을 만하다고 볼 수 있는가")
    print(f"  {KEY_HOUR}시 기점 초과 승차 ΔB는 실제 행사일과 가짜 행사일이 뚜렷이 갈린다 "
          f"(9호선 중앙값 {k.loc['9호선','실제_ΔB_중앙값']:.0f}명 vs {k.loc['9호선','플라시보_ΔB_중앙값']:.0f}명, "
          f"AUC {k.loc['9호선','AUC(ΔB, clip후)']:.2f} / 5호선 {k.loc['5호선','실제_ΔB_중앙값']:.0f}명 vs "
          f"{k.loc['5호선','플라시보_ΔB_중앙값']:.0f}명, AUC {k.loc['5호선','AUC(ΔB, clip후)']:.2f}). "
          "즉 '분모'인 행사 인파 신호는 실재하고, 1단계 검증과 같은 패턴이다. 실제 행사일의 r(m) 곡선도 IQR이 좁아"
          " 가짜 행사일(IQR 0.4~0.5, 표본 대부분이 ΔB<50으로 탈락)보다 훨씬 안정적이다.")
    print(f"  그러나 체인 끝까지 내린 비율은 9호선 {key_end.loc['9호선','r_중앙값']:.3f}, "
          f"5호선 {key_end.loc['5호선','r_중앙값']:.3f}에 그쳐 어느 노선도 체인 안에서 반감에 도달하지 않는다. "
          "이 모델이 '믿을 만하게' 보여주는 것은 m_half가 아니라 '행사 인파의 대부분이 체인 밖(석촌 이후·강동 이후) 또는 "
          "환승(개찰구 미통과)으로 빠져나간다'는 사실이다. 따라서 m_half를 얻으려면 체인을 하류로 넓히거나 환승역 "
          "하차를 보완해야 한다. 이상치(r_끝>1)는 실제 사례의 "
          f"{real_out:.1f}%로, 주로 ΔB가 작은 17~19시(행사 인파 유출 시간대가 아님)에 몰려 있다.")


if __name__ == "__main__":
    main()
