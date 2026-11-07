# -*- coding: utf-8 -*-
"""
반복이 예측에 얼마를 벌어주는가.

같은 조건이 다시 왔을 때 "지난번과 같겠거니" 하고 중앙값으로 찍으면 얼마나 맞는가.
정보 수준을 세 단계로 올리며, **같은 날짜 집합**에 대해 비교한다(그래야 공정하다).

여기서 남는 오차는 같은 조건을 반복해도 사라지지 않는 변동이며,
예측 모델이 넘기 어려운 현실적인 천장을 가리킨다.
"""
import sys, io, os, re, ast
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
import pandas as pd
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROC = os.path.join(ROOT, "data", "processed")
OUT = os.path.join(ROOT, "outputs")

# 주체 식별 패턴은 10번 스크립트의 ACTOR 목록을 그대로 읽어 쓴다.
# (모듈을 import 하면 그쪽의 stdout 래핑이 이쪽 출력을 닫아버린다.)
def _load_actor_table():
    src = io.open(os.path.join(os.path.dirname(__file__), "10_repeat_structure.py"),
                  encoding="utf-8").read()
    for node in ast.parse(src).body:
        if (isinstance(node, ast.Assign)
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "ACTOR"):
            return ast.literal_eval(node.value)
    raise RuntimeError("ACTOR 목록을 찾지 못했다")

ACTOR = _load_actor_table()


def actor_of(name):
    """라틴 문자 패턴은 대소문자 구분 + 단어 경계 강제 (10번 스크립트와 동일 규칙)."""
    for pat, canon in ACTOR:
        if pat.isascii():
            if re.search(r"(?<![A-Za-z0-9])(?:" + pat + r")(?![A-Za-z0-9])", name):
                return canon
        elif re.search(pat, name, re.I):
            return canon
    return None

RULES = [("요일유형만 알 때", ["daytype"]),
         ("+ 행사유형·관객규모", ["event_type", "규모대", "daytype"]),
         ("+ 누가 오는지", ["actor", "daytype"])]


def main():
    ev = pd.read_csv(os.path.join(PROC, "events_all.csv"), parse_dates=["date"])
    exc = pd.read_csv(os.path.join(OUT, "daily_excess_5plus9.csv"), parse_dates=["date"])
    ev["actor"] = ev["event_name"].map(actor_of)

    d = ev.merge(exc[["date", "excess", "daytype"]], on="date")
    dup = d[d.duplicated("date", keep=False)].date
    d = d[~d.date.isin(dup)].drop_duplicates("date")        # 병행 개최일 제외
    d = d.dropna(subset=["actor", "scale"]).copy()
    d["규모대"] = pd.cut(d.scale, [0, 6000, 9000, 12000, 1e9],
                       labels=["~6천", "6~9천", "9~1.2만", "1.2만~"])
    d = d.reset_index(drop=True)

    # 참조 풀은 전체(d)에서 가져오되, 세 규칙 모두 자기 자신을 뺀 참조가
    # 2일 이상 남는 날만 평가 대상으로 삼는다 — 그래야 세 줄이 같은 날짜를 본다.
    grp = {lbl: d.groupby(keys, observed=True).ngroup() for lbl, keys in RULES}
    keep = np.ones(len(d), bool)
    for lbl, _ in RULES:
        keep &= (grp[lbl].map(grp[lbl].value_counts()) >= 3).to_numpy()
    eval_idx = np.where(keep)[0]

    print("=" * 74)
    print("반복이 예측에 벌어주는 것 — '지난번과 같겠거니'로 찍었을 때의 오차")
    print(f"  평가 대상 {len(eval_idx)}일 · 병행 개최일 제외 · 세 규칙 모두 참조 2일 이상")
    print(f"  참조 풀 {len(d)}일 · 평가일 실제 초과 중앙값 "
          f"{d.excess.iloc[eval_idx].median():,.0f}명")
    print()
    print(f"  {'정보 수준':24s} {'MAE':>9s} {'중앙오차':>9s} {'실제 대비':>9s}")

    med = d.excess.iloc[eval_idx].median()
    for lbl, _ in RULES:
        g, v = grp[lbl].to_numpy(), d.excess.to_numpy()
        errs = np.array([abs(v[i] - np.median(v[(g == g[i]) & (np.arange(len(v)) != i)]))
                         for i in eval_idx])
        print(f"  {lbl:24s} {errs.mean():9,.0f} {np.median(errs):9,.0f} "
              f"{errs.mean()/med*100:8.0f}%")

    print()
    print("  → 줄어드는 폭이 그 정보의 값어치다.")
    print("     남는 오차는 같은 조건을 반복해도 사라지지 않는 변동이고,")
    print("     예측 모델이 현실적으로 넘기 어려운 천장을 가리킨다.")


if __name__ == "__main__":
    main()
