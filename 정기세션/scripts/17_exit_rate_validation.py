# -*- coding: utf-8 -*-
"""
17_exit_rate_validation.py
NEXUS DETOUR: 역별 '평소 하차율(exit_rate)'이 안정적인 역 특성인지 홀드아웃 검증 (전파 모델 개선 1단계)

설계
  - TRAIN: 2023-01-01 ~ 2024-12-31 비행사일 → exit_rate 산출에만 사용
  - TEST : 2025-01-01 ~ 2025-12-31 비행사일 → 검증에만 사용 (TRAIN 값과 섞지 않음)
  - (역, 시간대, 요일유형[평일/주말]) 조합별로 각 기간 비행사일의 실제 승차·하차 인원 중앙값을 구함.
    표본 수가 MIN_REF(=6, 15번과 동일) 미만이면 결측 처리.
  - L_base(k) = 체인 순서대로 Σ_{j<k}(승차_j − 하차_j)  → k번째 역 '도착 직전' 재차인원.
    드리프트 보정은 하지 않는다 (이번 단계의 목적이 보정 없는 하차율 방식의 기초 검증이기 때문).
  - exit_rate(k) = 하차_k / L_base(k)
  - 예측 하차(TEST) = exit_rate_TRAIN(k) × L_base_TEST(k),  실측 = 하차_TEST(k)
  - 참고 기준선: 단순 지속 예측 = 하차_TRAIN(k) (exit_rate가 이보다 나아야 쓸모가 있음)

방향분해비(dir_ratio)를 적용하지 않는 이유
  15번은 모든 승하차에 dir_ratio(0.85)를 곱한다. 균일 상수 r을 곱하면
  exit_rate = (r·하차_k) / (r·Σ(승차−하차)) = 하차_k / Σ(승차−하차) 로 분자·분모에서 상쇄되고,
  예측값 = exit_rate × L_base_TEST 와 실측값도 같은 r배가 되어 상대오차·상관계수는 그대로다.
  (MAE 같은 절대 오차는 r배가 되므로, 이 스크립트의 MAE는 '양방향 합계 인원' 기준이다.)

주의 (해석상 한계)
  - 역 승하차는 양방향 합계다. 따라서 L_base는 한 방향 열차의 실제 재차인원이 아니라
    '체인 상류 역들의 순승차 누계'이고, exit_rate도 물리적 하차율이라기보다 역 집계값의 비율이다.
    exit_rate > 1(재차인원보다 하차가 많음)이나 L_base ≤ 0이 나오면 이 한계가 드러난 것이다.
  - 체인 첫 역(중앙보훈병원, 마천)은 L_base = 0이라 exit_rate를 정의할 수 없다.
  - 요일유형은 요청대로 평일 / 주말(토 + 일·공휴일) 2분류. 15번은 평일/토/일·공휴일 3분류다.
  - 시간대는 두 노선 공통 운행 시간 5~23시만 사용한다 (9호선 0시·5호선 24시 표기가 다르고, 1~4시는 운행 없음).
  - README 규칙상 MAPE는 보고 지표로 쓰지 않는다. 요청에 따라 계산은 하되, WAPE(Σ|오차|/Σ실측)와
    피크 시간대(07~09시, 17~19시, 21~23시) MAE를 함께 낸다.

산출물
  outputs/exit_rate_validation.csv
  outputs/exit_rate_validation_summary.csv
  outputs/figures/exit_rate_validation.png

실행 (정기세션/ 에서):  python scripts/17_exit_rate_validation.py
"""
import os

import numpy as np
import pandas as pd

# -------------------------------------------------------------
# 0. 경로·상수 (15번 스크립트와 동일한 정의)
# -------------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR = os.path.join(ROOT_DIR, "data", "processed")
OUT_DIR = os.path.join(ROOT_DIR, "outputs")
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

MIN_REF = 6  # 15번과 동일: 표본 수 6 미만이면 결측

# 15_subway_propagation.py 의 CHAIN_LINE9 / CHAIN_LINE5 그대로
CHAIN_LINE9 = ["중앙보훈병원(9)", "둔촌오륜(9)", "올림픽공원(9)", "한성백제(9)", "송파나루(9)", "석촌(9)"]
CHAIN_LINE5 = ["마천(5)", "거여(5)", "개롱(5)", "오금(5)", "방이(5)", "올림픽공원(5)", "둔촌동(5)", "강동(5)"]
CHAINS = {"9호선": CHAIN_LINE9, "5호선": CHAIN_LINE5}

PERIODS = {"TRAIN": ("2023-01-01", "2024-12-31"), "TEST": ("2025-01-01", "2025-12-31")}
HOURS = list(range(5, 24))
PEAK_HOURS = [7, 8, 9, 17, 18, 19, 21, 22, 23]
DAYTYPE2 = {"평일": "평일", "토": "주말", "일·공휴일": "주말"}

SMALL_L = 100      # L_base가 이보다 작으면 비율이 불안정하다고 경고 (명/시, 양방향 합계 기준)
UNSTABLE_REL = 50  # 상대오차가 이 %를 넘으면 '불일치' 경고


# -------------------------------------------------------------
# 1. 데이터 로드 (15번과 동일한 파일·방식)
# -------------------------------------------------------------
def load_inputs():
    panel = pd.read_parquet(os.path.join(PROC_DIR, "panel_all.parquet"))
    cal = pd.read_csv(os.path.join(PROC_DIR, "calendar.csv"), parse_dates=["date"])
    ev = pd.read_csv(os.path.join(PROC_DIR, "events_all.csv"), parse_dates=["date"])
    event_dates = pd.DatetimeIndex(ev["date"].unique())
    return panel, cal, event_dates


# -------------------------------------------------------------
# 2. 기간별 (역, 시간대, 요일유형) 중앙값 — 기간끼리 섞지 않음
# -------------------------------------------------------------
def period_medians(panel, cal, event_dates, period):
    start, end = PERIODS[period]
    stations = CHAIN_LINE9 + CHAIN_LINE5
    df = panel[panel["station"].isin(stations) & panel["hour"].isin(HOURS)]
    df = df[(df["date"] >= start) & (df["date"] <= end) & ~df["date"].isin(event_dates)]
    df = df.merge(cal[["date", "daytype"]], on="date", how="left")
    df["요일유형"] = df["daytype"].map(DAYTYPE2)
    g = (df.groupby(["station", "kind", "hour", "요일유형"])["n"]
           .agg(median="median", n_days="count").reset_index())
    g.loc[g["n_days"] < MIN_REF, "median"] = np.nan
    return g


def chain_table(med, chain):
    """역 × (시간대, 요일유형) 별 승차·하차 중앙값과 L_base(도착 직전) 표."""
    wide = med.pivot_table(index=["hour", "요일유형", "station"], columns="kind",
                           values=["median", "n_days"], aggfunc="first")
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide = wide.reset_index()
    rows = []
    for (h, dt), g in wide.groupby(["hour", "요일유형"]):
        g = g.set_index("station").reindex(chain)
        board, alight = g["median_승차"].to_numpy(float), g["median_하차"].to_numpy(float)
        net = board - alight
        # 도착 직전 재차인원: 첫 역은 0, 이후는 상류 역 순승차 누계. 상류에 결측이 하나라도 있으면 결측.
        l_before = np.concatenate([[0.0], np.cumsum(net)[:-1]])
        upstream_missing = np.concatenate([[False], np.cumsum(np.isnan(net))[:-1] > 0])
        l_before[upstream_missing] = np.nan
        n_min = np.minimum(g["n_days_승차"].to_numpy(float), g["n_days_하차"].to_numpy(float))
        for k, st in enumerate(chain):
            rows.append({"역": st, "역순서": k, "시간대": h, "요일유형": dt,
                         "승차": board[k], "하차": alight[k], "L_base": l_before[k],
                         "표본수": n_min[k], "상류_결측": bool(upstream_missing[k])})
    return pd.DataFrame(rows)


# -------------------------------------------------------------
# 3~4. exit_rate(TRAIN) → TEST 예측·검증
# -------------------------------------------------------------
def classify(r):
    if r["역순서"] == 0:
        return "판단불가: 첫 역(L_base=0)"
    if pd.isna(r["TRAIN표본수"]) or r["TRAIN표본수"] < MIN_REF or pd.isna(r["TEST표본수"]) or r["TEST표본수"] < MIN_REF:
        return "판단보류: 표본 부족(MIN_REF 미만)"
    if r["상류_결측_TRAIN"] or r["상류_결측_TEST"]:
        return "판단보류: 상류 역 표본 부족"
    if r["L_base_TRAIN"] <= 0 or r["L_base_TEST"] <= 0:
        return "판단불가: L_base≤0(양방향 합계 한계)"
    return "계산"


def build_validation(train_tbl, test_tbl, line):
    m = train_tbl.merge(test_tbl, on=["역", "역순서", "시간대", "요일유형"], suffixes=("_TRAIN", "_TEST"))
    m = m.rename(columns={"표본수_TRAIN": "TRAIN표본수", "표본수_TEST": "TEST표본수"})
    m.insert(0, "노선", line)
    m["상태"] = m.apply(classify, axis=1)
    ok = m["상태"] == "계산"
    m["exit_rate(TRAIN)"] = np.where(ok, m["하차_TRAIN"] / m["L_base_TRAIN"], np.nan)
    m["예측_하차인원"] = m["exit_rate(TRAIN)"] * m["L_base_TEST"]
    m["실측_하차인원"] = m["하차_TEST"]
    m["절대오차"] = (m["예측_하차인원"] - m["실측_하차인원"]).abs()
    m["상대오차(%)"] = np.where(m["실측_하차인원"] > 0, m["절대오차"] / m["실측_하차인원"] * 100, np.nan)
    m["단순지속_예측"] = np.where(ok, m["하차_TRAIN"], np.nan)
    m["단순지속_절대오차"] = (m["단순지속_예측"] - m["실측_하차인원"]).abs()

    warn = []
    for _, r in m.iterrows():
        w = []
        if r["상태"] == "계산":
            if r["exit_rate(TRAIN)"] > 1:
                w.append("exit_rate>1(물리적으로 불가능: 양방향 합계 영향)")
            if min(r["L_base_TRAIN"], r["L_base_TEST"]) < SMALL_L:
                w.append(f"L_base<{SMALL_L}명(비율 불안정)")
            if r["상대오차(%)"] > UNSTABLE_REL:
                w.append(f"상대오차>{UNSTABLE_REL}%")
        warn.append("; ".join(w))
    m["경고"] = warn
    return m


def metrics(g):
    g = g[g["상태"] == "계산"]
    if g.empty:
        return pd.Series(dtype=float)
    pos = g[g["실측_하차인원"] > 0]
    peak = g[g["시간대"].isin(PEAK_HOURS)]
    return pd.Series({
        "검증_조합수": len(g),
        "MAE(명)": g["절대오차"].mean(),
        "MAPE(%)": pos["상대오차(%)"].mean(),
        "WAPE(%)": g["절대오차"].sum() / g["실측_하차인원"].sum() * 100,
        "피어슨_r": g["예측_하차인원"].corr(g["실측_하차인원"]) if len(g) >= 3 else np.nan,
        "피크시간대_MAE(명)": peak["절대오차"].mean() if len(peak) else np.nan,
        "단순지속_MAE(명)": g["단순지속_절대오차"].mean(),
        "단순지속_WAPE(%)": g["단순지속_절대오차"].sum() / g["실측_하차인원"].sum() * 100,
        "exit_rate>1_조합수": int((g["exit_rate(TRAIN)"] > 1).sum()),
    })


# -------------------------------------------------------------
# 5. 차트
# -------------------------------------------------------------
def plot(val):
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
    colors = {"평일": "#2a78d6", "주말": "#eb6834"}  # 고정 순서 범주색 (16번과 같은 팔레트 1·2번)

    ok = val[val["상태"] == "계산"]
    fig = plt.figure(figsize=(14, 10), facecolor=surface)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1])

    def style(ax, title):
        ax.set_facecolor(surface)
        ax.set_title(title, loc="left", fontsize=11, color=ink)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        for s in ["left", "bottom"]:
            ax.spines[s].set_color(grid)
        ax.tick_params(colors=muted, labelsize=9, length=0)

    for i, line in enumerate(["9호선", "5호선"]):
        ax = fig.add_subplot(gs[0, i])
        sub = ok[ok["노선"] == line]
        # 9호선 이상치(예측 수만 명)가 있어 로그 축 사용. 0 이하는 1로 올려 표시
        sub = sub.assign(예측_하차인원=sub["예측_하차인원"].clip(lower=1), 실측_하차인원=sub["실측_하차인원"].clip(lower=1))
        lo, lim = 5, max(sub["예측_하차인원"].max(), sub["실측_하차인원"].max()) * 1.5
        ax.plot([lo, lim], [lo, lim], color=muted, linewidth=1, linestyle="--", zorder=1, label="예측 = 실측")
        for dt, c in colors.items():
            d = sub[sub["요일유형"] == dt]
            ax.scatter(d["실측_하차인원"], d["예측_하차인원"], s=28, color=c, edgecolor=surface, linewidth=0.8,
                       alpha=0.9, zorder=3, label=dt)
        flagged = sub[sub["경고"].str.contains("exit_rate>1|L_base<", regex=True)]
        ax.scatter(flagged["실측_하차인원"], flagged["예측_하차인원"], s=70, facecolor="none", edgecolor=ink,
                   linewidth=1, zorder=4, label="경고(exit_rate>1 또는 L_base 작음)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, lim)
        ax.set_ylim(lo, lim)
        ax.set_xlabel("실측 하차인원 (2025 TEST, 명/시, 양방향, 로그축)", color=muted, fontsize=9)
        ax.set_ylabel("예측 하차인원 = exit_rate(TRAIN) × L_base(TEST), 로그축", color=muted, fontsize=9)
        ax.grid(color=grid, linewidth=0.6, zorder=0)
        style(ax, f"{line}: 예측 vs 실측 (역 × 시간대 × 요일유형)")
        ax.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=ink)

    # 역별 상대오차 (시간대 평균 MAPE와 WAPE) — 막대는 요일유형별
    ax = fig.add_subplot(gs[1, :])
    order = [s for s in CHAIN_LINE9 + CHAIN_LINE5]
    per = (ok.groupby(["역", "요일유형"])
             .apply(lambda g: g["절대오차"].sum() / g["실측_하차인원"].sum() * 100, include_groups=False)
             .rename("WAPE").reset_index())
    per = per[per["역"].isin(order)]
    stations = [s for s in order if s in set(per["역"])]
    x = np.arange(len(stations))
    w = 0.38
    for j, (dt, c) in enumerate(colors.items()):
        vals = [per[(per["역"] == s) & (per["요일유형"] == dt)]["WAPE"].mean() for s in stations]
        pos = x + (j - 0.5) * (w + 0.02)
        ax.bar(pos, vals, width=w, color=c, label=dt, zorder=2)
        for px, v in zip(pos, vals):
            if not np.isnan(v):
                ax.text(px, v + 0.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5, color=muted)
    excluded = [s for s in order if s not in stations]
    ax.set_xticks(x, stations, fontsize=9, color=ink, rotation=0)
    ax.set_ylabel("역별 상대오차 WAPE (%) = Σ|오차| / Σ실측", color=muted, fontsize=9)
    ax.grid(axis="y", color=grid, linewidth=0.6, zorder=0)
    note = f"  ※ 그래프에서 빠진 역(판단 불가·보류): {', '.join(excluded)}" if excluded else ""
    style(ax, "역별 상대오차 (5~23시 합산, 요일유형별)" + note)
    ax.legend(frameon=False, fontsize=9, loc="upper right", labelcolor=ink)

    fig.suptitle("exit_rate 홀드아웃 검증 — TRAIN 2023~24 비행사일 → TEST 2025 비행사일", x=0.01, ha="left",
                 fontsize=13, color=ink)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "exit_rate_validation.png")
    fig.savefig(path, dpi=150, facecolor=surface)
    plt.close(fig)
    return path


# -------------------------------------------------------------
# 6. 콘솔 해석
# -------------------------------------------------------------
def interpret(val, summary):
    ok = val[val["상태"] == "계산"]
    lines = []
    for line in ["9호선", "5호선"]:
        s = summary.loc[line]
        better = s["MAE(명)"] < s["단순지속_MAE(명)"]
        lines.append(
            f"- {line}: 검증 {int(s['검증_조합수'])}개 조합, MAE {s['MAE(명)']:.0f}명, WAPE {s['WAPE(%)']:.1f}%, "
            f"MAPE {s['MAPE(%)']:.1f}%, r={s['피어슨_r']:.3f}. 단순 지속 예측(MAE {s['단순지속_MAE(명)']:.0f}명)보다 "
            f"{'작음 → L_base 변화를 반영한 이득이 있음' if better else '크거나 같음 → exit_rate가 단순 지속보다 나은 점이 없음'}.")
    worst = (ok.groupby(["노선", "역"])
               .apply(lambda g: g["절대오차"].sum() / g["실측_하차인원"].sum() * 100, include_groups=False)
               .sort_values(ascending=False))
    over1 = ok[ok["exit_rate(TRAIN)"] > 1]
    small = ok[ok["경고"].str.contains("L_base<")]
    blocked = val[val["상태"] != "계산"].groupby(["상태", "역"]).size()

    print("\n" + "=" * 80)
    print("[해석] exit_rate가 안정적인 역 특성이라고 볼 수 있는가")
    print("=" * 80)
    print("\n".join(lines))
    print(f"- 가장 안 맞는 역(WAPE): " + ", ".join(f"{l} {s} {v:.1f}%" for (l, s), v in worst.head(3).items()))
    print("\n이 검증은 'TRAIN 기간 비율 × TEST 기간 상류 순승차'로 TEST 하차를 맞히는 구조라서, 연도 간 평소 패턴이"
          " 크게 변하지 않으면 오차가 작게 나오기 쉽다. 그래서 오차 크기 자체보다 ① 단순 지속 예측보다 나은지,"
          " ② 오차가 특정 역·시간대에 몰리는지, ③ exit_rate가 물리적으로 말이 되는 값(0~1)인지를 함께 봐야 한다."
          " 역 승하차가 양방향 합계라서 L_base는 한 방향 열차의 실제 재차인원이 아니다. 따라서 여기서 안정적이라는 결과는"
          " '역 집계 비율이 해마다 안정적'이라는 뜻이지, '열차에서 내리는 비율이 안정적'이라는 뜻은 아니다.")
    print("\n[경고]")
    if len(over1):
        print(f"- exit_rate>1 조합 {len(over1)}개 (재차인원보다 하차가 많음 → 하차율로 해석 불가): "
              + ", ".join(sorted(set(over1["역"]))))
    if len(small):
        print(f"- L_base<{SMALL_L}명이라 비율이 불안정한 조합 {len(small)}개: " + ", ".join(sorted(set(small["역"]))))
    for (status, st), n in blocked.items():
        print(f"- {status}: {st} ({n}개 조합)")
    low_n = val[(val["상태"] == "계산") & (val[["TRAIN표본수", "TEST표본수"]].min(axis=1) < 30)]
    if len(low_n):
        print(f"- 표본 수가 MIN_REF 이상이지만 30 미만인 조합 {len(low_n)}개 (주말 일부 등): 결과 신뢰도 낮음")


def main():
    print("[1] 데이터 로드 (panel_all.parquet, calendar.csv, events_all.csv)")
    panel, cal, event_dates = load_inputs()
    med = {p: period_medians(panel, cal, event_dates, p) for p in PERIODS}
    for p, g in med.items():
        n_days = g.groupby("요일유형")["n_days"].max().to_dict()
        print(f"    {p} {PERIODS[p][0]}~{PERIODS[p][1]} 비행사일 수(최대 표본): {n_days}")

    print("[2] exit_rate(TRAIN) 산출 → TEST 검증")
    val = pd.concat([build_validation(chain_table(med["TRAIN"], chain), chain_table(med["TEST"], chain), line)
                     for line, chain in CHAINS.items()], ignore_index=True)

    cols = ["노선", "역", "시간대", "요일유형", "TRAIN표본수", "TEST표본수", "exit_rate(TRAIN)", "예측_하차인원",
            "실측_하차인원", "절대오차", "상대오차(%)",
            # 이하 참고 컬럼
            "상태", "경고", "L_base_TRAIN", "L_base_TEST", "하차_TRAIN", "단순지속_예측", "단순지속_절대오차"]
    val = val[cols].sort_values(["노선", "역", "요일유형", "시간대"], key=lambda s: s.map(
        {v: i for i, v in enumerate(CHAIN_LINE9 + CHAIN_LINE5)}) if s.name == "역" else s)
    val.to_csv(os.path.join(OUT_DIR, "exit_rate_validation.csv"), index=False, encoding="utf-8-sig")

    groups = {"9호선": val[val["노선"] == "9호선"], "5호선": val[val["노선"] == "5호선"], "전체": val}
    groups.update({f"{l}-{d}": val[(val["노선"] == l) & (val["요일유형"] == d)]
                   for l in ["9호선", "5호선"] for d in ["평일", "주말"]})
    clean = val["경고"] == ""
    groups["전체(경고 제외)"] = val[clean]
    summary = pd.DataFrame({k: metrics(g) for k, g in groups.items()}).T
    summary.index.name = "구분"
    summary.to_csv(os.path.join(OUT_DIR, "exit_rate_validation_summary.csv"), encoding="utf-8-sig")

    pd.set_option("display.unicode.east_asian_width", True)
    pd.set_option("display.width", 200)
    print("\n[요약]")
    print(summary.to_string(float_format=lambda x: f"{x:.2f}"))
    path = plot(val)
    interpret(val, summary)
    print(f"\n저장: outputs/exit_rate_validation.csv, outputs/exit_rate_validation_summary.csv, {os.path.relpath(path, ROOT_DIR)}")


if __name__ == "__main__":
    main()
