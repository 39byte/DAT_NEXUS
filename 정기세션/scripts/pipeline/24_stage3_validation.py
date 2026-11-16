# -*- coding: utf-8 -*-
"""
24 3단계(전파·급행/완행) 조건부 검증 — 2025 공식 혼잡도 조사일

"출발 인원이 정확할 때 3단계가 얼마나 맞나": 검증일의 올림픽공원(5+9) 시간대별 관측 초과 승차(통일 기준선 × k, 21번 survey_excess)를 넣고,
현재 메인 3단계 계산(파이프라인 predict_event와 같은 식)으로 9호선 하선 관심 구간 급행 정차역 출발 링크의 열차 1대당 행사 증가분을 낸 뒤,
2025 공식 조사값(하선, 급행·일반, 보정 없음)과 비교한다.

- 증가분(열차 1대, %p) = E_h × 9호선 몫(share9) × 링크 남은 비율 f × 종류 몫 ÷ (그 시간 그 종류 통과 열차 수 × 922) × 100
  종류 몫: 급행 = p × ρ, 일반 = 1 − p × ρ(ρ = 남은 인원 중 급행 정차역 행선지 몫, 40번). 24시 열차가 없으면 24시 몫을 23시에 더함(파이프라인과 같음).
  시간 단위 예측을 그 시간의 30분 칸 두 개에 같게 쓴다(해상도 한계).
- 예측 총 혼잡도 = 모델 평소값(메인: 2023·2024 공식 평균, 휴일 weekday_scaled, 평일 observed 보정) + 증가분 평균(조사일 중 행사일) × 행사일 수 ÷ 조사일 수.
- 기준 모형: (가) 평소값만, (나) 급행·일반 같은 증가분(행사 인원을 모든 열차 수로 평균), (다) 메인 p 0.60, (라) p 0.65, (마) p 0.85.
- 비교 칸: 관심 구간(올림픽공원→당산) 급행 정차역 10곳(당산은 구간 끝이라 제외) × 급행·일반 × 퇴장 시간대 30분 칸(휴일 19:00~22:59, 평일 21:00~23:59).
- 메인 설정과 기존 산출은 바꾸지 않는다(이 스크립트는 24_* 만 쓴다). STCIS 호출 없음.

실행 (프로젝트 루트):  python 정기세션/scripts/pipeline/24_stage3_validation.py
산출: outputs/24_cells.csv, 24_metrics.csv, 24_normal_check.csv, 24_report.md, figures/24_stage3_validation.png
"""
import importlib.util
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import paths  # noqa: E402
from common.line9_official import OFFICIAL_CAP, Official, read_all  # noqa: E402
from common.pipeline import Params  # noqa: E402

warnings.filterwarnings("ignore")
T0 = time.time()
OUT = paths.OUT
ROUTE9 = "9호선 강남 방면(→언주)"
CHECK = {"휴일": {"dates": ["2025-11-22", "2025-11-23"], "n_survey": 2, "hours": [19, 20, 21, 22], "g": "주말"},
         "평일": {"dates": ["2025-11-21"], "n_survey": 5, "hours": [21, 22, 23], "g": "평일"}}
MODELS = [("가", "평소값만", None), ("나", "구분 없음(같은 증가분)", "flat"), ("다", "메인 p 0.60", 0.60), ("라", "p 0.65", 0.65), ("마", "p 0.85", 0.85)]
SEATED, B1, B2 = 34.0, 80.0, 130.0
GRADES = ["쾌적", "보통", "혼잡", "매우 혼잡"]
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def grade(c):
    return np.nan if pd.isna(c) else (0 if c <= SEATED else (1 if c <= B1 else (2 if c <= B2 else 3)))


def m21():
    sp = importlib.util.spec_from_file_location("p21", os.path.join(HERE, "21_line9_official_congestion.py"))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def build(corr=None):
    """corr=None: 메인 평소값(스위치 기본값: 휴일 weekday_scaled, 평일 observed). 민감도: 'observed'·'none'."""
    params = Params(n_boot=10)
    off_main = Official("main", "dep", corr=corr)
    L = read_all()
    L = L[(L["연도"] == 2025) & (L["방향"] == "하선")].copy()
    L.loc[L["혼잡도(%)"] == 0, "혼잡도(%)"] = np.nan        # 0 = 결측(21번 A0)
    v25 = L.set_index(["요일", "열차종류", "역", "구간시작(분)"])["혼잡도(%)"]
    ex40 = pd.read_csv(os.path.join(OUT, "40_express_local.csv"))
    ex40 = ex40[np.isclose(ex40["p"], 0.85)]
    rho = {(r["요일유형"], r["링크"]): r["급행_비율"] / 0.85 / r["남은비율_전체"] for _, r in ex40.iterrows()}
    links = params.links[params.links["경로"] == ROUTE9].sort_values("순서")
    exp_stops = [s for s in links["출발역"] if s in set(L.loc[L["열차종류"] == "급행", "역"])]
    lk_of = {r["출발역"]: r for _, r in links.iterrows()}
    alld = [d for c in CHECK.values() for d in c["dates"]]
    exc, meth = m21().survey_excess([pd.Timestamp(d) for d in alld])
    rows, nrows = [], []
    for day, c in CHECK.items():
        g = c["g"]
        frac = len(c["dates"]) / c["n_survey"]
        for s in exp_stops:
            lk = lk_of[s]
            a, b, k = lk["출발역"], lk["도착역"], int(lk["순서"])
            f = params.point[g][("f", ROUTE9, k)]
            rh = rho.get((g, lk["링크"]), np.nan)
            n = {h: {kd: params.n_trains(g, "9", a, b, h, kd) for kd in ("급행", "완행", "전체")} for h in range(17, 25)}
            # 날짜별 시간 초과(24시 몫은 24시 열차가 없으면 23시에)
            Eh = {}
            for d in c["dates"]:
                e = exc[pd.Timestamp(d)]
                x = {h: e.get(h, np.nan) for h in range(17, 25)}
                if n[24]["전체"] == 0 and pd.notna(x.get(24)):
                    x[23] = x[23] + x[24]
                Eh[d] = x
            for h in c["hours"]:
                for half in (0, 30):
                    slot = h * 60 + half
                    for kind, kcode in (("급행", "급행"), ("일반", "완행")):
                        obs = v25.get((day, kind, s, slot), np.nan)
                        normal = off_main.pct(g, a, b, slot, kcode)
                        rec = {"요일": day, "역": s, "링크": lk["링크"], "순서": k, "열차종류": kind, "구간시작(분)": slot, "시간": h,
                               "공식 2025(%)": obs, "모델 평소(%)": normal, "열차 수(종류)": n[h][kcode], "열차 수(전체)": n[h]["전체"],
                               "관측 초과 E_h 평균(명/시)": np.mean([Eh[d][h] for d in c["dates"]])}
                        for code, _, p in MODELS:
                            if p is None:
                                inc = 0.0
                            else:
                                incs = []
                                for d in c["dates"]:
                                    load = Eh[d][h] * params.point[g]["share9"] * f
                                    if p == "flat":
                                        nt, sh = n[h]["전체"], 1.0
                                    else:
                                        nt, sh = n[h][kcode], (p * rh if kind == "급행" else 1 - p * rh)
                                    incs.append(load * sh / (nt * OFFICIAL_CAP) * 100 if nt else np.nan)
                                inc = float(np.nanmean(incs)) * frac
                            rec[f"증가({code})"] = inc
                            rec[f"예측({code})"] = normal + inc
                        rows.append(rec)
            # 평소값 점검: 18:00~18:59(퇴장 전)
            for slot in (1080, 1110):
                for kind, kcode in (("급행", "급행"), ("일반", "완행")):
                    nrows.append({"요일": day, "역": s, "열차종류": kind, "구간시작(분)": slot, "공식 2025(%)": v25.get((day, kind, s, slot), np.nan),
                                  "모델 평소(%)": off_main.pct(g, a, b, slot, kcode)})
    return pd.DataFrame(rows), pd.DataFrame(nrows), meth, exp_stops


def metrics(t):
    out = []
    for day, x in t.groupby("요일"):
        out_day = []
        x = x.dropna(subset=["공식 2025(%)"])
        base = {}
        for code, name, _ in MODELS:
            e = x[f"예측({code})"] - x["공식 2025(%)"]
            gm = np.mean([grade(a) == grade(b) for a, b in zip(x[f"예측({code})"], x["공식 2025(%)"])])
            # 급행 − 일반 차이(같은 역·칸)
            pv = x.pivot_table(index=["역", "구간시작(분)"], columns="열차종류", values=[f"예측({code})", "공식 2025(%)"]).dropna()
            dp = pv[(f"예측({code})", "급행")] - pv[(f"예측({code})", "일반")]
            do = pv[("공식 2025(%)", "급행")] - pv[("공식 2025(%)", "일반")]
            r = {"요일": day, "모형": f"({code}) {name}", "칸 수": len(x), "MAE(%p)": e.abs().mean(), "최대 오차(%p)": e.abs().max(),
                 "평균 오차(%p, +과대)": e.mean(), "과대 칸 비율": (e > 0).mean(), "등급 일치율": gm,
                 "MAE 급행": e[x["열차종류"] == "급행"].abs().mean(), "MAE 일반": e[x["열차종류"] == "일반"].abs().mean(),
                 "급행−일반 부호 일치": (np.sign(dp) == np.sign(do)).mean(), "급행−일반 차이 MAE(%p)": (dp - do).abs().mean(),
                 "급행−일반 예측 평균": dp.mean(), "급행−일반 관측 평균": do.mean()}
            base[code] = r["MAE(%p)"]
            out_day.append(r)
        for r in out_day:
            r["(가) 대비 감소율"] = 1 - r["MAE(%p)"] / base["가"]
            r["(나) 대비 감소율"] = 1 - r["MAE(%p)"] / base["나"]
        out += out_day
    return pd.DataFrame(out)


def plot(t, stops):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["AppleGothic", "Malgun Gothic", "Noto Sans CJK KR", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False
    ink, muted, grid, surf = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
    show = [s for s in ["올림픽공원", "석촌", "종합운동장", "고속터미널", "노량진"] if s in stops]
    x = t[t["요일"] == "휴일"]
    fig, axes = plt.subplots(2, len(show), figsize=(3.3 * len(show), 6.4), facecolor=surf, sharey=True)
    st = [("공식 2025(%)", "공식 2025(실측)", ink, "o", "-"), ("예측(가)", "(가) 평소값만", "#9a9993", None, ":"),
          ("예측(나)", "(나) 구분 없음", "#1baf7a", None, "--"), ("예측(다)", "(다) 메인 p 0.60", "#2a78d6", None, "-"), ("예측(마)", "(마) p 0.85", "#eb6834", None, "-")]
    for i, kind in enumerate(["급행", "일반"]):
        for j, s in enumerate(show):
            ax = axes[i, j]
            ax.set_facecolor(surf)
            y = x[(x["역"] == s) & (x["열차종류"] == kind)].sort_values("구간시작(분)")
            for col, lab, colr, mk, ls in st:
                ax.plot(y["구간시작(분)"], y[col], color=colr, marker=mk, markersize=5 if mk else 0, linewidth=2 if col in ("공식 2025(%)", "예측(다)") else 1.4,
                        linestyle=ls, label=lab, markeredgecolor=surf)
            for yy in (34, 80):
                ax.axhline(yy, color=grid, linewidth=1, zorder=0)
            tk = [1140, 1200, 1260, 1320]
            ax.set_xticks(tk, [f"{q // 60}:00" for q in tk], fontsize=8, color=muted)
            ax.set_title(f"{s} 출발 · {kind}", loc="left", fontsize=10, color=ink)
            ax.grid(False)
            for sp in ["top", "right"]:
                ax.spines[sp].set_visible(False)
            for sp in ["left", "bottom"]:
                ax.spines[sp].set_color(grid)
            ax.tick_params(colors=muted, length=0)
    axes[0, 0].set_ylabel("혼잡도(%, 922명 = 100)", color=muted, fontsize=9)
    axes[1, 0].set_ylabel("혼잡도(%, 922명 = 100)", color=muted, fontsize=9)
    h, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, loc="upper right", frameon=False, fontsize=9, ncol=5)
    fig.suptitle("2025 휴일 조사일(11-22·23) — 9호선 하선 퇴장 시간대, 관측 출발 인원을 넣은 3단계 예측 vs 공식 실측", x=0.01, ha="left", fontsize=12, color=ink)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    os.makedirs(paths.FIG, exist_ok=True)
    fig.savefig(os.path.join(paths.FIG, "24_stage3_validation.png"), dpi=150, facecolor=surf)
    plt.close(fig)


def main():
    t, nc, meth, stops = build()
    t.to_csv(os.path.join(OUT, "24_cells.csv"), index=False, encoding="utf-8-sig")
    nc.to_csv(os.path.join(OUT, "24_normal_check.csv"), index=False, encoding="utf-8-sig")
    m = metrics(t)
    m.to_csv(os.path.join(OUT, "24_metrics.csv"), index=False, encoding="utf-8-sig")
    sens = {}
    for corr in ("observed", "none"):
        ts, _, _, _ = build(corr)
        ts.to_csv(os.path.join(OUT, f"24_cells_normal_{corr}.csv"), index=False, encoding="utf-8-sig")
        sens[corr] = metrics(ts).assign(평소값=corr)
    pd.concat([m.assign(평소값="메인(휴일 weekday_scaled)")] + list(sens.values())).to_csv(os.path.join(OUT, "24_metrics_by_normal.csv"), index=False, encoding="utf-8-sig")
    plot(t, stops)
    hm = m[m["요일"] == "휴일"].set_index("모형")
    main_ = hm.loc["(다) 메인 p 0.60"]
    say("## 한 페이지 요약")
    say(f"- **출발 인원이 정확할 때(그날 관측 초과 승차를 넣었을 때) 3단계의 열차 혼잡도 오차는 평균 {main_['MAE(%p)']:.1f}%p(최대 {main_['최대 오차(%p)']:.1f}%p), "
        f"쾌적 등급 일치 {main_['등급 일치율'] * 100:.0f}%** — 2025 휴일 조사일(11-22·23, 임영웅), 9호선 하선 급행 정차역 {len(stops)}곳 출발 링크 × 급행·일반 × 19:00~22:59 30분 칸 {int(main_['칸 수'])}칸.")
    say(f"- 평균 오차 {main_['평균 오차(%p, +과대)']:+.1f}%p(과대 칸 {main_['과대 칸 비율'] * 100:.0f}%). 급행 MAE {main_['MAE 급행']:.1f}%p, 일반 {main_['MAE 일반']:.1f}%p.")
    a, b = hm.loc["(가) 평소값만"], hm.loc["(나) 구분 없음(같은 증가분)"]
    say(f"- **급행/일반 분리:** (다)의 MAE는 (가) 평소값만 {a['MAE(%p)']:.1f}%p 대비 {main_['(가) 대비 감소율'] * 100:+.0f}%, (나) 구분 없음 {b['MAE(%p)']:.1f}%p 대비 {main_['(나) 대비 감소율'] * 100:+.0f}% "
        f"(+면 줄어듦). 급행−일반 차이의 부호 일치: (가) {a['급행−일반 부호 일치'] * 100:.0f}%, (나) {b['급행−일반 부호 일치'] * 100:.0f}%, (다) {main_['급행−일반 부호 일치'] * 100:.0f}%; "
        f"차이 MAE (가) {a['급행−일반 차이 MAE(%p)']:.1f} / (나) {b['급행−일반 차이 MAE(%p)']:.1f} / (다) {main_['급행−일반 차이 MAE(%p)']:.1f}%p "
        f"(관측 급행−일반 평균 {main_['급행−일반 관측 평균']:+.1f}%p, (다) 예측 {main_['급행−일반 예측 평균']:+.1f}%p).")
    say("- **p별:** " + ", ".join(f"{k} MAE {hm.loc[k, 'MAE(%p)']:.1f}%p·등급 일치 {hm.loc[k, '등급 일치율'] * 100:.0f}%·평균 오차 {hm.loc[k, '평균 오차(%p, +과대)']:+.1f}"
                                for k in ["(다) 메인 p 0.60", "(라) p 0.65", "(마) p 0.85"]) + ".")
    nh = nc[nc["요일"] == "휴일"].dropna()
    say(f"- **평소값 불확실성(휴일 18:00~18:59, 퇴장 전):** 모델 평소값 − 2025 공식 평균 {(nh['모델 평소(%)'] - nh['공식 2025(%)']).mean():+.1f}%p, MAE {(nh['모델 평소(%)'] - nh['공식 2025(%)']).abs().mean():.1f}%p "
        f"(급행 {(nh[nh['열차종류'] == '급행']['모델 평소(%)'] - nh[nh['열차종류'] == '급행']['공식 2025(%)']).abs().mean():.1f}, 일반 "
        f"{(nh[nh['열차종류'] == '일반']['모델 평소(%)'] - nh[nh['열차종류'] == '일반']['공식 2025(%)']).abs().mean():.1f}). 퇴장 시간대 오차의 일부는 평소값 몫이다.")
    wm = m[m["요일"] == "평일"].set_index("모형")
    say(f"- 평일(보조, 2025-11-21 하루가 5일 평균에 1/5): (가) MAE {wm.loc['(가) 평소값만', 'MAE(%p)']:.1f}, (나) {wm.loc['(나) 구분 없음(같은 증가분)', 'MAE(%p)']:.1f}, "
        f"(다) {wm.loc['(다) 메인 p 0.60', 'MAE(%p)']:.1f}, (마) {wm.loc['(마) p 0.85', 'MAE(%p)']:.1f}%p — 행사 몫이 1/5로 희석돼 모형 차이가 작다(참고).")
    so, sn = sens["observed"], sens["none"]
    so_h, sn_h = so[so["요일"] == "휴일"].set_index("모형"), sn[sn["요일"] == "휴일"].set_index("모형")
    say(f"- **오차의 대부분은 휴일 평소값(메인 weekday_scaled)에서 온다.** 같은 칸에서 평소값을 'observed'(2023·2024 휴일 시트에서 조사일 행사 몫을 뺀 값)로 바꾸면 "
        f"(가) 평소값만 MAE {so_h.loc['(가) 평소값만', 'MAE(%p)']:.1f}%p, (다) {so_h.loc['(다) 메인 p 0.60', 'MAE(%p)']:.1f}%p(평균 {so_h.loc['(다) 메인 p 0.60', '평균 오차(%p, +과대)']:+.1f}, "
        f"등급 일치 {so_h.loc['(다) 메인 p 0.60', '등급 일치율'] * 100:.0f}%), (나) {so_h.loc['(나) 구분 없음(같은 증가분)', 'MAE(%p)']:.1f}%p. "
        f"보정 없는 'none'은 (가) {sn_h.loc['(가) 평소값만', 'MAE(%p)']:.1f}, (다) {sn_h.loc['(다) 메인 p 0.60', 'MAE(%p)']:.1f}%p(행사 몫이 평소값에 이미 들어 있어 이중 계산). "
        "weekday_scaled는 평일 저녁의 퇴근 뒤 감소 모양을 휴일에 옮겨 19시 이후 평소값을 낮게 잡는다(2023~25 휴일 시트 어느 해보다 낮음).")
    say("- **제안(메인은 바꾸지 않음):** A6' 사전 규칙이 주말 메인을 weekday_scaled로 바꿨지만, 이 검증에서는 observed가 오차를 절반 이하로 줄인다. "
        "주말 평소값 방식을 다시 정할지 사람이 판단해야 한다(2025를 써서 고르는 것이 되므로, 바꾸려면 2025 밖 근거나 사전 규칙이 필요). "
        "급행/일반 분리의 이득은 평소값 방식과 관계없이 작다(아래 1절의 observed 표).")
    say("- **메인 설정은 바꾸지 않는다.**\n")
    say("## 1. 지표 (모형별)")
    cols = ["칸 수", "MAE(%p)", "최대 오차(%p)", "평균 오차(%p, +과대)", "과대 칸 비율", "등급 일치율", "MAE 급행", "MAE 일반", "급행−일반 부호 일치", "급행−일반 차이 MAE(%p)", "(가) 대비 감소율", "(나) 대비 감소율"]
    for day in ["휴일", "평일"]:
        say(f"\n**{day}{' (메인)' if day == '휴일' else ' (보조, 참고)'}**")
        say("| 모형 | " + " | ".join(cols) + " |")
        say("|---|" + "---|" * len(cols))
        for _, r in m[m["요일"] == day].iterrows():
            say(f"| {r['모형']} | " + " | ".join(
                (f"{r[c] * 100:.0f}%" if c in ("과대 칸 비율", "등급 일치율", "급행−일반 부호 일치", "(가) 대비 감소율", "(나) 대비 감소율") else f"{r[c]:.0f}" if c == "칸 수" else f"{r[c]:+.1f}" if "평균 오차" in c else f"{r[c]:.1f}")
                for c in cols) + " |")
    for corr, sm in sens.items():
        say(f"\n**휴일, 평소값 = {corr} (민감도)**")
        say("| 모형 | " + " | ".join(cols) + " |")
        say("|---|" + "---|" * len(cols))
        for _, r in sm[sm["요일"] == "휴일"].iterrows():
            say(f"| {r['모형']} | " + " | ".join(
                (f"{r[c] * 100:.0f}%" if c in ("과대 칸 비율", "등급 일치율", "급행−일반 부호 일치", "(가) 대비 감소율", "(나) 대비 감소율") else f"{r[c]:.0f}" if c == "칸 수" else f"{r[c]:+.1f}" if "평균 오차" in c else f"{r[c]:.1f}")
                for c in cols) + " |")
    say("- 평일은 세 방식 모두 평일 시트(observed 보정)를 써서 같다.")
    say("\n## 2. 구간별 (휴일, 퇴장 시간대 평균, %)")
    x = t[t["요일"] == "휴일"].dropna(subset=["공식 2025(%)"])
    g = x.groupby(["순서", "역", "열차종류"]).agg(공식=("공식 2025(%)", "mean"), 평소=("모델 평소(%)", "mean"), 나=("예측(나)", "mean"), 다=("예측(다)", "mean"),
                                                마=("예측(마)", "mean"), 칸=("공식 2025(%)", "size")).reset_index()
    say("| 출발역 | 열차 | 칸 | 공식 2025 | (가) 평소값 | (나) 구분 없음 | (다) p 0.60 | (마) p 0.85 | (다) 오차 |")
    say("|---|---|---|---|---|---|---|---|---|")
    for _, r in g.sort_values(["순서", "열차종류"]).iterrows():
        say(f"| {r['역']} | {r['열차종류']} | {r['칸']} | {r['공식']:.1f} | {r['평소']:.1f} | {r['나']:.1f} | {r['다']:.1f} | {r['마']:.1f} | {r['다'] - r['공식']:+.1f} |")
    say("\n![검증](figures/24_stage3_validation.png)\n")
    say("\n## 3. 시간대별 (휴일, 구간 평균, %)")
    h = x.groupby(["구간시작(분)", "열차종류"]).agg(공식=("공식 2025(%)", "mean"), 평소=("모델 평소(%)", "mean"), 다=("예측(다)", "mean"), 마=("예측(마)", "mean"),
                                            E=("관측 초과 E_h 평균(명/시)", "first")).reset_index()
    say("| 칸 | 열차 | 관측 초과 승차(5+9, 명/시, 두 날 평균) | 공식 2025 | (가) 평소값 | (다) p 0.60 | (마) p 0.85 |")
    say("|---|---|---|---|---|---|---|")
    for _, r in h.iterrows():
        say(f"| {int(r['구간시작(분)']) // 60}:{int(r['구간시작(분)']) % 60:02d} | {r['열차종류']} | {r['E']:,.0f} | {r['공식']:.1f} | {r['평소']:.1f} | {r['다']:.1f} | {r['마']:.1f} |")
    say("\n## 4. 방법")
    say("- 입력: 검증일 올림픽공원(5+9) 시간대별 초과 승차(통일 기준선 대칭 창 × 대조군 k, 21번 survey_excess; 기준선 방법 " +
        ", ".join(f"{d.date()} {meth.get(d)}" for d in sorted(meth.index) if str(d.date()) in sum([c['dates'] for c in CHECK.values()], [])) + ").")
    say("- 9호선 하선 몫 = OD 기점 노선 비율(share9, 31번) × 링크 남은 비율 f(31·39번 채택, 방향 비율 포함). 급행 몫 p × ρ(40번). 열차 수 = 링크별 실제 통과 열차(2023판 시각표). 정원 922명.")
    say("- 시간 단위 증가분을 그 시간 30분 칸 두 개에 같게 쓴다. 휴일은 조사일 2일이 모두 행사일(×2/2), 평일은 5일 중 1일(×1/5).")
    say("- 공식 2025 값은 21번 A0 규칙대로 0을 결측으로 둔다. 급행 링크 값은 정차역 값(출발역 기준). 비교는 급행 정차역 출발 링크만(급행·일반 같은 역에서 맞대기).")
    say("\n## 5. 한계")
    say("- 검증일이 사실상 하루다(휴일 2일이 한 조사 평균으로 묶임, 평일은 1/5 희석).")
    say("- 공식값은 조사일 평균이고 조사 방식(표본 열차·시각)이 공개되지 않았다.")
    say("- 휴일 평소값은 추정(평일 × 휴일/평일 비율, weekday_scaled)이다. 퇴장 전 칸 점검 오차가 퇴장 시간대 오차에 섞인다.")
    say("- 시간 단위 예측을 30분으로 나눴다. 실제 퇴장은 30분 안에 몰려 칸별로는 과소·과대가 엇갈린다(시간 합은 맞아도 칸 오차가 남음).")
    say("- 2025 휴일은 22번에서 p 확인용(최적 0.65)으로 이미 썼다. p 추정에는 쓰지 않았지만 완전히 독립된 검증은 아니다.")
    say("- 2025는 잠긴 시험지로 다뤄 왔다. 이 결과로 모델·설정을 고르지 않는다.")
    head = (f"# 24번 보고서 — 3단계 조건부 검증: 2025 공식 혼잡도 조사일\n\n- 실행: `python 정기세션/scripts/pipeline/24_stage3_validation.py` / 걸린 시간 {time.time() - T0:.0f}초\n"
            "- 산출: 24_cells.csv(칸별, 메인 평소값), 24_cells_normal_observed.csv·24_cells_normal_none.csv(평소값 민감도), 24_metrics.csv, 24_metrics_by_normal.csv, 24_normal_check.csv, figures/24_stage3_validation.png. 메인 설정·기존 산출 변경 없음, STCIS 호출 없음.\n")
    with open(os.path.join(OUT, "24_report.md"), "w", encoding="utf-8") as f:
        f.write(head + "\n" + "\n".join(lines) + "\n")
    print(f"저장 ({time.time() - T0:.0f}초)")


if __name__ == "__main__":
    main()
