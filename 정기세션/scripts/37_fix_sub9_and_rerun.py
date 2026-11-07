# -*- coding: utf-8 -*-
"""
37_fix_sub9_and_rerun.py — 남은 데이터·추정 수정 (v5 37번)

1. 승하차 패널 '결측' 재확인: 31번에서 올림픽공원(9) 승차 20·21시 0으로 잡힌 25일을 sub9 원자료에서 보면 값이 있다.
   원인은 결측이 아니라 읽기 오류: sub9 2024(6~12월)·2025(2~4월) 파일은 1,000 이상 값에 천 단위 쉼표('2,734')가 있어
   숫자 변환에 실패했고, 로더가 실패 칸을 0으로 채웠다. → 쉼표를 읽도록 고치고(common/raw_panel·control은 thousands=',',
   19번 로더는 이 실행 안에서만 같은 옵션으로 읽게 감쌈) 결과를 다시 낸다.
   33번 이후: 19번은 archive로 옮겼고 23b 등은 common/propagation.py(고친 로더)를 쓴다. 지금 이 스크립트의 역할은
   panel_all_v2.parquet 생성과 23b~32 재실행이다(감싸기는 남아 있지만 영향 없음).
   원자료가 실제로 비어 있는 칸은 없으므로 '결측 표시·제외'는 하지 않는다.
2. 방향 비율: 31번 OD 관측값을 메인으로(31·32번 스크립트에 반영), 0.85~0.95 가정 폐기.
3. 9호선 평상시 혼잡도: 시간대 비율 후보 3개를 5호선 검증 MAE로 골라 채택(32번 스크립트에 반영).

순서: 변경 전 산출물 보관(outputs/37_before/) → panel_all_v2 재생성 → 23b → 24 → 25b → 30 → 31 → 32 재실행 → 변화 표.
실행 (프로젝트 루트):  python 정기세션/scripts/37_fix_sub9_and_rerun.py
"""
import glob
import os
import shutil
import subprocess
import sys
import time
import warnings

import numpy as np
import pandas as pd

T0 = time.time()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from common.raw_panel import fix_sub9_dates  # noqa: E402
PROC = os.path.join(ROOT, "data", "processed")
OUT = os.path.join(ROOT, "outputs")
BEFORE = os.path.join(OUT, "37_before")
RERUN = ["23b_midnight_baseline_checks.py", "24_congestion_level.py", "25b_apply_event_corrections.py",
         "30_dong_od_event_flows.py", "31_station_od_transfer.py", "32_line9_normal_load.py"]
KEEP = ["23b_*", "24_*", "25b_*", "30_*", "31_*", "32_*"]

_read_csv = pd.read_csv


def _read_csv_sub9(path, *a, **k):
    """sub9 원자료만 천 단위 쉼표를 숫자로 읽고 날짜 오기를 보정한다 (19번 로더용, 이 실행 안에서만)."""
    if "sub9_" in os.path.basename(str(path)) and "dtype" not in k:
        k.setdefault("thousands", ",")
        return fix_sub9_dates(_read_csv(path, *a, **k))[0]
    return _read_csv(path, *a, **k)


def raw_check():
    """sub9 원자료: 쉼표 칸 수, 쉼표 제거 후에도 숫자가 아닌 칸 수(=진짜 결측)."""
    rows = []
    for p in sorted(glob.glob(os.path.join(ROOT, "data", "sub9_*.csv"))):
        d = _read_csv(p, encoding="cp949", dtype=str)
        slots = [c for c in d.columns if c.replace(" ", "")[:3].endswith("시") and "-" in c]
        v = d[slots].stack()
        comma = v.str.contains(",", na=False)
        bad = pd.to_numeric(v.str.replace(",", "", regex=False).str.strip(), errors="coerce").isna()
        dd = pd.to_datetime(d.loc[comma[comma].index.get_level_values(0), "날짜"])
        rows.append({"파일": os.path.basename(p), "시간 칸": len(v), "쉼표 칸": int(comma.sum()), "쉼표 제거 후 숫자 아님": int(bad.sum()),
                     "쉼표 기간": f"{dd.min().date()}~{dd.max().date()}" if len(dd) else "-",
                     "쉼표 역 수": int(d.loc[comma[comma].index.get_level_values(0), "역사명"].nunique())})
    return pd.DataFrame(rows)


def main():
    warnings.filterwarnings("ignore")
    lines = []
    say = lambda s="": (print(s), lines.append(s))
    # ---------- 0. 변경 전 보관 (이미 있으면 덮어쓰지 않음: 재실행해도 '변경 전'이 유지되게)
    if not os.path.isdir(BEFORE):
        os.makedirs(BEFORE)
        for pat in KEEP:
            for f in glob.glob(os.path.join(OUT, pat)):
                shutil.copy2(f, BEFORE)
        shutil.copy2(os.path.join(PROC, "panel_all_v2.parquet"), os.path.join(BEFORE, "panel_all_v2.parquet"))
    rc = raw_check()

    # ---------- 1. 패널 재생성
    pd.read_csv = _read_csv_sub9
    from common.raw_panel import build_panel_v2
    new = build_panel_v2(os.path.join(ROOT, "data"))
    old = pd.read_parquet(os.path.join(BEFORE, "panel_all_v2.parquet"))
    j = old.merge(new, on=["date", "station", "kind", "hour"], how="outer", suffixes=("_전", "_후"), indicator=True)
    moved_days = {pd.Timestamp(f"{y}-{md}") for y in (2023, 2024, 2025) for md in ("03-21", "03-22", "06-21", "06-22")}
    only = j[j["_merge"] != "both"]
    assert (only["_merge"] == "right_only").all() and only["date"].isin(moved_days).all() and (only["kind"] == "하차").all(), \
        "날짜 오기 보정 외의 행 구성 변화"
    n_new_rows = len(only)
    j["n_전"] = j["n_전"].fillna(0)
    ch = j[(j["n_전"] != j["n_후"]) & (j["station"] != "올림픽공원(5+9)")]
    odd = ch[~(((ch["n_전"] == 0) & (ch["n_후"] >= 1000)) | (ch["date"].isin(moved_days) & (ch["kind"] == "하차")))]
    assert odd.empty, f"예상 밖 변경 {len(odd)}칸"
    moved = sum(fix_sub9_dates(_read_csv(p, encoding="cp949", dtype=str))[1]
                for p in sorted(glob.glob(os.path.join(ROOT, "data", "sub9_*.csv"))))
    new.to_parquet(os.path.join(PROC, "panel_all_v2.parquet"), index=False)
    ch_tab = ch.groupby(["station", "kind"]).size().rename("바뀐 칸").reset_index()

    # ---------- 2. 재실행
    shutil.copy2(os.path.join(PROC, "headways_template_blank.csv"), os.path.join(PROC, "headways_template.csv"))
    pd.read_csv = _read_csv
    # 스크립트마다 따로 실행: common.propagation.win_sum 교체(23b·25b)가 다음 스크립트로 넘어가지 않게 한다
    for s in RERUN:
        print(f"\n===== {s} =====", flush=True)
        subprocess.run([sys.executable, os.path.join(ROOT, "scripts", s)], check=True, cwd=os.path.dirname(ROOT))

    # ---------- 3. 변화 표
    def rd(base, name):
        return pd.read_csv(os.path.join(base, name), encoding="utf-8-sig")

    def end_r(df, lab, route):
        x = df[(df["분석"] == lab) & (df["경로"] == route)]
        return float(x["누적R"].iloc[-1]) if len(x) else np.nan

    def n_days(df, lab, route):
        x = df[(df["분석"] == lab) & (df["경로"] == route)]
        return int(x["행사일수"].iloc[-1]) if len(x) else np.nan

    def sig_we(df):
        x = df[df["weekend"].astype(bool)]
        return int(x["signal"].astype(bool).sum()), len(x)

    G9, G5 = "9호선 강남 방면(→언주)", "5호선 방화 방면 본선(→방화)"
    rows = []
    for wk in ["주말", "평일"]:
        for lab_fmt, fn in [("23b", f"{wk} 메인 퇴장 구간"), ("25b", f"{wk} 보정 후(싸이 제외)")]:
            f = "23b_propagation.csv" if lab_fmt == "23b" else "25b_propagation.csv"
            b, a = rd(BEFORE, f), rd(OUT, f)
            for route in [G9, G5]:
                rows.append({"요일": wk, "항목": f"{lab_fmt} 누적 R (경로 끝, {route.split(' ')[0]})", "변경 전": end_r(b, fn, route),
                             "변경 후": end_r(a, fn, route)})
            rows.append({"요일": wk, "항목": f"{lab_fmt} 분석 행사일 수", "변경 전": n_days(b, fn, G9), "변경 후": n_days(a, fn, G9)})
        lb, la = rd(BEFORE, "23b_lambda.csv"), rd(OUT, "23b_lambda.csv")
        for line in ["9호선", "5호선"]:
            q = lambda d: float(d[(d["분석"] == f"{wk} 메인 퇴장 구간") & (d["노선"] == line)]["λ"].iloc[0])
            rows.append({"요일": wk, "항목": f"23b λ ({line})", "변경 전": q(lb), "변경 후": q(la)})
        cb, ca = rd(BEFORE, "24_link_congestion.csv"), rd(OUT, "24_link_congestion.csv")
        for route in [G9, G5]:
            q = lambda d, col: float(d[(d["요일"] == wk) & (d["경로"] == route) & (d["방향비율_출처"] == "15번 가정")][col].iloc[0])
            rows.append({"요일": wk, "항목": f"24 ΔB_피크 ({route.split(' ')[0]}, 명/시)", "변경 전": q(cb, "ΔB_피크(명/시)"),
                         "변경 후": q(ca, "ΔB_피크(명/시)")})
            rows.append({"요일": wk, "항목": f"24 첫 구간 ΔC 현실적 상한 ({route.split(' ')[0]}, %p)", "변경 전": q(cb, "ΔC_개찰구반영(%p)"),
                         "변경 후": q(ca, "ΔC_개찰구반영(%p)")})
    for f in ["23b_exit_windows_v2.csv", "25b_exit_windows_v3.csv"]:
        (sb, nb), (sa, na) = sig_we(rd(BEFORE, f)), sig_we(rd(OUT, f))
        rows.append({"요일": "주말", "항목": f"{f[:3].rstrip('_')} 퇴장 신호 있는 주말 행사일", "변경 전": sb, "변경 후": sa})
    tab = pd.DataFrame(rows)
    tab["변화"] = tab["변경 후"] - tab["변경 전"]
    tab.to_csv(os.path.join(OUT, "37_change_table.csv"), index=False, encoding="utf-8-sig")

    # 31·32 결과 요약 (방향 비율, 시간대 비율 채택)
    l31 = rd(OUT, "31_link_excess_od.csv")
    so = l31.drop_duplicates(["요일유형", "경로"])[["요일유형", "경로", "s_OD"]]
    hc = rd(OUT, "32_hour_share_candidates.csv")
    chosen = hc.groupby("후보", sort=False)["MAE(%p)"].mean().idxmin()
    gap_after = rd(OUT, "31_panel_gap_days.csv")

    say("## 한 페이지 요약")
    say(f"- **'결측' 25일의 원인은 읽기 오류였다.** sub9 원자료에는 값이 있고, 1,000 이상 값의 천 단위 쉼표 때문에 숫자 변환이 실패해 0으로 "
        f"채워졌다. 영향 칸 {int(rc['쉼표 칸'].sum()):,}개(2024-06~12월, 2025-02~04월, 9호선 {int(rc['쉼표 역 수'].max())}개 역). "
        f"패널(6개 9호선 역)에서는 {len(ch):,}칸이 0 → 실제 값(1,000 이상)으로 바뀌었다. 쉼표를 지워도 숫자가 아닌 칸(진짜 결측)은 "
        f"{int(rc['쉼표 제거 후 숫자 아님'].sum())}개라 결측 표시·제외는 하지 않았다. 수정 후 31번 결측 의심일 {len(gap_after)}일.")
    say(f"- 같이 찾은 원자료 날짜 오기: 2023~2025년 매년 03-21·06-21의 순하차 행(모두 {moved}행, 13개 역)이 다음 날짜로 적혀 있어 "
        f"22일에 두 번 합산되고 21일 하차는 행 자체가 없었다. 연번 순서로 앞선 행을 21일로 돌렸다(패널에 21일 하차 {n_new_rows}행 새로 생김).")
    for wk in ["주말", "평일"]:
        t = tab[tab["요일"] == wk]
        r9 = t[t["항목"] == "25b 누적 R (경로 끝, 9호선)"].iloc[0]
        say(f"- {wk} 25b 9호선 강남 방면 누적 R {r9['변경 전']:.3f} → {r9['변경 후']:.3f}"
            + (f", 퇴장 신호 있는 주말 행사일 {int(tab[tab['항목'].str.startswith('25b 퇴장')]['변경 전'].iloc[0])} → "
               f"{int(tab[tab['항목'].str.startswith('25b 퇴장')]['변경 후'].iloc[0])}일" if wk == "주말" else "") + ".")
    say("- 방향 비율은 31번 OD 관측값으로 바꿨다: " + ", ".join(
        f"{r['요일유형']} {r['경로'].split('(')[0].strip()} {r['s_OD']:.2f}" for _, r in so[so["경로"].isin([G9, G5])].iterrows())
        + " (0.85 가정 폐기; 현실적·최대 상한은 이 값으로 다시 계산).")
    say(f"- 9호선 평상시 혼잡도 시간대 비율은 **{chosen}**을 채택했다(5호선 MAE 최소, 32번 보고서).")
    say("- 판단 필요: 2단계 모델(22번)도 panel_all_v2를 쓰므로 수치가 바뀔 수 있다. 26번 재설계에서 새 패널로 다시 낸다(22번은 재실행하지 않음).")

    say("\n## 1. sub9 원자료 점검")
    say("| 파일 | 시간 칸 | 쉼표 칸 | 쉼표 제거 후 숫자 아님 | 쉼표 기간 | 쉼표 역 수 |")
    say("|---|---|---|---|---|---|")
    for _, r in rc.iterrows():
        say(f"| {r['파일']} | {r['시간 칸']:,} | {r['쉼표 칸']:,} | {r['쉼표 제거 후 숫자 아님']} | {r['쉼표 기간']} | {r['쉼표 역 수']} |")
    say("- 패널에서 바뀐 칸(역·승하차별): " + ", ".join(f"{r['station']} {r['kind']} {r['바뀐 칸']}" for _, r in ch_tab.iterrows()))
    say("\n## 2. 23b·24·25b 결과 변화 (변경 전 = outputs/37_before/)")
    say("| 요일 | 항목 | 변경 전 | 변경 후 | 변화 |")
    say("|---|---|---|---|---|")
    for _, r in tab.iterrows():
        fmt = (lambda v: f"{v:,.0f}") if abs(r["변경 전"]) >= 20 or "일" in r["항목"] else (lambda v: f"{v:.3f}")
        say(f"| {r['요일']} | {r['항목']} | {fmt(r['변경 전'])} | {fmt(r['변경 후'])} | {r['변화']:+.3f} |"
            if fmt(1.0) == "1.000" else f"| {r['요일']} | {r['항목']} | {fmt(r['변경 전'])} | {fmt(r['변경 후'])} | {r['변화']:+,.0f} |")
    say("\n## 3. 지시와 다르게 정한 부분")
    say("- 지시는 '원자료도 0이면 결측 표시 후 시간대 분석에서 제외'였다. 원자료에는 값이 있어 제외하지 않고 읽기를 고쳐 그대로 썼다.")
    say("- 오류는 25일만이 아니라 9호선 다른 역(봉은사·언주·선정릉·석촌 등)의 1,000 이상 칸 전체에 있었다. 평일 결과도 바뀌어 표에 함께 넣었다.")
    say("- 19번 로더는 수정하지 않고 이 실행 안에서만 sub9 파일을 thousands=','로 읽게 했다. 33번 리팩터링에서 공통 로더로 옮기며 고정한다.")
    say("- 24번은 headways_template.csv를 빈 서식(data/processed/headways_template_blank.csv)으로 되돌린 뒤 다시 채웠다(운행 횟수는 같음).")
    head = (f"# 37번 보고서 — 남은 데이터·추정 수정\n\n- 실행: `python 정기세션/scripts/37_fix_sub9_and_rerun.py` / 걸린 시간 {time.time() - T0:.0f}초\n"
            "- 재실행: " + ", ".join(RERUN) + "\n- 산출: 37_change_table.csv, outputs/37_before/(변경 전 보관)\n")
    with open(os.path.join(OUT, "37_report.md"), "w", encoding="utf-8") as f:
        f.write(head + "\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
