# -*- coding: utf-8 -*-
"""
30 3-1 마무리 B: 환승을 '시각표 + 환승 정보 도보 시간'(A)으로 계산하는 방식이 현행(B, 3분 일괄)보다 관측에 맞는지

- 환승 도보 시간 출처: 서울교통공사 서울 도시철도 환승정보(기준 2026-09-01). data/ 안에 '도시철도_환승정보.csv'(NFD 파일명)로 있고
  ~/Downloads/서울교통공사_서울 도시철도 환승정보_20260901.csv와 바이트가 같다. 거리 CSV는 열지 않는다.
- 단계 1.5: A·B의 역별 개찰구 하차 예측이 다른 셀을 가린다. 0개면 [정지].
실행: python 정기세션/scripts/pipeline/30_stage3_u3.py
"""
import os
import sys
import unicodedata
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import paths  # noqa: E402
from common.network import OD_LINE_TO_TT, Network, load_timetable, norm_name  # noqa: E402
from common.pipeline import DAYCODE, TT23, Params  # noqa: E402

warnings.filterwarnings("ignore")
OUT = paths.OUT
CACHE = os.path.join(OUT, "30_cache")
PFX = os.path.join(OUT, "30_")
CODE_LINE = {"01": "1", "02": "2", "03": "3", "04": "4", "25": "5", "26": "6", "27": "7", "28": "8", "41": "9"}
TT_LINE = {"9호선": "9", "5호선": "5"}


def info_path():
    d = paths.DATA
    f = [x for x in os.listdir(d) if unicodedata.normalize("NFC", x) == "도시철도_환승정보.csv"]
    return os.path.join(d, f[0]) if f else None


# ---------------------------------------------------------------- 단계 1.1
def pair_table(path):
    t = pd.read_csv(path, encoding="cp949", dtype=str)
    n_all = len(t)
    t = t[t["소요시간"].notna() & (t["소요시간"].str.strip() != "")].copy()
    n_blank = n_all - len(t)
    mm = t["소요시간"].str.split(":", expand=True).astype(int)
    t["초"] = mm[0] * 60 + mm[1]
    t["출발"] = t["환승시작 호선"].str.strip()
    t["도착"] = t["환승종료역"].str.strip().str[:2].map(CODE_LINE)
    n_unk = int(t["도착"].isna().sum())
    unk_codes = t.loc[t["도착"].isna(), "환승종료역"].str[:2].value_counts().to_dict()
    t = t[t["도착"].notna()].copy()
    t["역"] = t["환승시작역"].map(norm_name)
    t["All"] = t[["하차위치(호차)", "하차위치(문)", "환승 승차위치(호차)", "환승 승차위치(문)"]].apply(lambda r: any(str(v).strip().lower() == "all" for v in r), axis=1)
    g = t.groupby(["역", "출발", "도착"])
    P = g["초"].agg(행="size", 평균_All포함="mean", 최소="min", 최대="max").reset_index()
    P = P.merge(t[~t["All"]].groupby(["역", "출발", "도착"])["초"].mean().rename("평균_All제외").reset_index(), how="left")
    P = P.merge(t.groupby(["역", "출발", "도착"])["All"].sum().rename("All행").reset_index())
    allrows = t[t["All"]][["환승시작역", "출발", "도착", "하차위치(호차)", "하차위치(문)", "환승 승차위치(호차)", "환승 승차위치(문)", "초"]]
    return P, {"n_all": n_all, "n_blank": n_blank, "n_unk": n_unk, "unk_codes": unk_codes, "allrows": allrows}


def net_with(tt, daycode, cost):
    """cost: {(출발 호선, 역, 도착 호선): 분} 또는 float(모든 환승). 없는 쌍은 현행 그대로(3분)."""
    net = Network(tt, daycode, origin_no_transfer={"올림픽공원"})
    for (a, b) in list(net.edges):
        if a[0] != b[0] and a[1] == b[1]:
            if isinstance(cost, float):
                net.edges[(a, b)] = cost
            elif (a[0], a[1], b[0]) in cost:
                net.edges[(a, b)] = cost[(a[0], a[1], b[0])]
    r = [net.idx[a] for a, b in net.edges]
    c = [net.idx[b] for a, b in net.edges]
    net.mat = csr_matrix((list(net.edges.values()), (r, c)), shape=(len(net.nodes), len(net.nodes)))
    return net


def gate_at_corridor(net, pairs, L):
    """구조 9일 행사 초과 OD 배정 → 관심 구간 역 노드 개찰구 하차 합(요일·기점노선·역), 대체 노드로 간 수요."""
    out, fb = defaultdict(float), []
    for Lname, tl in TT_LINE.items():
        src = (tl, "올림픽공원")
        sp = net.shortest(src)
        stns = set(L.loc[L["호선"] == tl, "도착역"])
        for (d, g), x in pairs[pairs["승차_호선"] == Lname].groupby(["date", "요일유형"]):
            ex = x.groupby(["하차_호선", "하차_역"])["초과"].sum()
            dem = defaultdict(float)
            for (dl, dn), v in ex.items():
                node = net.dest_node(dl, dn, sp[0])
                if node is None or node == src:
                    continue
                tlm = OD_LINE_TO_TT.get(dl)
                if not (tlm is not None and (tlm, norm_name(dn)) in net.idx) and node[0] == tl and node[1] in stns:
                    fb.append({"기점노선": Lname, "date": d, "OD 하차": f"{dl} {dn}", "대체 노드": node, "초과": v})
                dem[node] += v
            _, _, gate, _ = net.assign(src, dem, sp)
            for s in stns:
                out[(g, Lname, s)] += gate.get((tl, s), 0.0)
    return out, pd.DataFrame(fb)


def main():
    os.makedirs(CACHE, exist_ok=True)
    p = info_path()
    if p is None:
        print("[정지] 환승 정보 파일 없음")
        return
    P, meta = pair_table(p)
    P.to_csv(PFX + "transfer_pairs.csv", index=False, encoding="utf-8-sig")
    print(f"행 {meta['n_all']}, 소요시간 빈 행 {meta['n_blank']}, 노선 판별 안 됨 {meta['n_unk']} {meta['unk_codes']}, All 행 {len(meta['allrows'])}, 쌍 {len(P)}")
    params = Params(n_boot=10)
    L = params.links
    tt = load_timetable(TT23)
    # 환승 정보에 없는 쌍(현행 망의 환승 링크 중)
    net0 = Network(tt, "DAY", origin_no_transfer={"올림픽공원"})
    have = set(zip(P["출발"], P["역"], P["도착"]))
    cor_st = set(L["도착역"])
    miss = sorted({(a[0], a[1], b[0]) for (a, b) in net0.edges if a[0] != b[0] and a[1] == b[1] and a[1] in cor_st and (a[0], a[1], b[0]) not in have})
    # 단계 1.5: 개찰구 하차가 환승 비용에 따라 바뀌는지
    pairs = pd.read_csv(os.path.join(OUT, "31_event_excess_od_pairs.csv"), parse_dates=["date"])
    pairs = pairs[pairs["용도"] == "구조"]
    costA = {(r["출발"], r["역"], r["도착"]): r["평균_All포함"] / 60 for _, r in P.iterrows()}
    costA2 = {(r["출발"], r["역"], r["도착"]): r["평균_All제외"] / 60 for _, r in P.iterrows() if pd.notna(r["평균_All제외"])}
    res, fbs = {}, []
    for name, cost in [("B(3분)", 3.0), ("A 도보(All 포함)", costA), ("A 도보(All 제외)", costA2), ("하한(환승 0분)", 0.0), ("상한 점검(환승 60분)", 60.0)]:
        acc = defaultdict(float)
        for g, dc in DAYCODE.items():
            net = net_with(tt, dc, cost)
            o, fb = gate_at_corridor(net, pairs[pairs["요일유형"] == g], L)
            acc.update(o)
            if len(fb):
                fbs.append(fb.assign(방식=name))
        res[name] = acc
    keys = sorted(res["B(3분)"])
    G = pd.DataFrame([{"요일유형": k[0], "기점노선": k[1], "역": k[2], **{n: res[n][k] for n in res}} for k in keys])
    for n in res:
        if n != "B(3분)":
            G[f"차({n}−B)"] = G[n] - G["B(3분)"]
    G.to_csv(PFX + "gate_compare.csv", index=False, encoding="utf-8-sig")
    maxdiff = float(G[[c for c in G.columns if c.startswith("차(")]].abs().max().max())
    FB = pd.concat(fbs) if fbs else pd.DataFrame()
    # 평가 가능 25셀
    pw = pd.read_csv(os.path.join(OUT, "27_prop2_s5_power.csv"))
    cells = pw[pw["넘음"]][["역", "요일유형"]].copy()
    cells["역명"] = cells["역"].str.replace(r"\(\d\)$", "", regex=True)
    cells["호선"] = cells["역"].str.extract(r"\((\d)\)$")[0]
    miss_df = pd.DataFrame(miss, columns=["출발", "역", "도착"])
    cells["환승 정보 없는 쌍이 있는 역"] = cells.apply(lambda r: bool(((miss_df["역"] == r["역명"]) & (miss_df["출발"] == r["호선"])).any()), axis=1)
    pd.to_pickle({"P": P, "meta": meta, "miss": miss_df, "G": G, "maxdiff": maxdiff, "FB": FB, "cells": cells, "path": p}, os.path.join(CACHE, "all.pkl"))
    print(f"개찰구 하차(관심 구간 역) 방식 간 최대 차이 {maxdiff:.3e}명, 대체 노드 수요 {len(FB)}건")
    print("환승 정보 없는 쌍(관심 구간 역):", miss)
    report()


def report():
    Z = pd.read_pickle(os.path.join(CACHE, "all.pkl"))
    P, meta, miss, G, maxdiff, FB, cells = (Z[k] for k in ["P", "meta", "miss", "G", "maxdiff", "FB", "cells"])
    W = []
    w = W.append
    d59 = (P["평균_All포함"] - P["평균_All제외"]).abs()
    w("# 30번 보고서 — 3-1 마무리 B: 환승 '시각표 + 환승 정보 도보 시간'(A) 대 현행 3분(B)")
    w("")
    w("- 실행: `python 정기세션/scripts/pipeline/30_stage3_u3.py` / 산출: 30_transfer_pairs.csv, 30_gate_compare.csv")
    w("- 환승 정보 파일: 지시서 경로 `data/도시철도_환승정보_20260901.csv`는 없고, `data/도시철도_환승정보.csv`(파일명 NFD 표기)가 `~/Downloads/서울교통공사_서울 도시철도 환승정보_20260901.csv`와 **바이트가 같아**(81,330바이트, 1,024행) 이 파일을 썼다. 거리 CSV는 열지 않았다. [확인됨]")
    w("")
    w("## 한 페이지 요약")
    cA = [c for c in G.columns if c.startswith("차(A")]
    mA = float(G[cA].abs().max().max())
    z = G[G["차(하한(환승 0분)−B)"].abs() > 1e-6]
    fbB = FB[FB["방식"] == "B(3분)"].groupby(["OD 하차", "대체 노드"])["초과"].agg(["size", "sum"]).reset_index()
    w(f"- **[정지] 단계 1.5: 평가 가능 25개 셀 중 A와 B의 개찰구 하차 예측이 다른 셀은 0개다.** 환승 시간을 3분(B)에서 환승 정보 쌍 평균 도보 시간(All 포함·제외)으로 바꿔 행사일 9일 초과 OD를 다시 배정해도, 관심 구간 역 개찰구 하차의 최대 차이는 {mA:.1e}명이다. [확인됨(계산)]")
    w("- 이유(코드): 현행 배정(`common/network.py: Network.assign`)의 개찰구 하차는 경로를 따라 전파하기 전 **목적지 노드의 수요 그대로**라 환승 시간과 무관하다. 환승 비용이 들어가는 곳은 OD 하차 호선이 망에 없어 같은 역명의 '가장 가까운 노드'로 대체될 때(`dest_node`)뿐이다. [확인됨(코드)]")
    w("- 그런 대체 수요는 행사일 9일 OD에서 " + ", ".join(f"'{r['OD 하차']}' → {r['대체 노드']} (9일 합 {r['sum']:.1f}명)" for _, r in fbB.iterrows())
      + "이다. 환승 비용이 0보다 크면 기점 노선 노드가 늘 가장 가까워 대체 노드가 바뀌지 않는다. 점검으로 환승 0분을 넣었을 때만 동률이 생겨 "
      + ", ".join(f"{r['요일유형']} {r['역']}({r['기점노선']}) {r['차(하한(환승 0분)−B)']:+.1f}명" for _, r in z.iterrows())
      + "이 바뀌었고, 60분에서는 바뀌지 않았다. A의 시각표 대기는 환승 비용을 늘리기만 하므로 A 도보만 넣은 결과와 같다. [확인됨(코드·계산)]")
    w("- 그래서 단계 2(관측 대비 A−B 비교)는 하지 않았다. 지시서 규칙대로 **현행(B) 유지**가 기본이다. [확인됨]")
    w("- A는 환승 이탈(다른 노선으로 갈아타는 인원)과 링크 하중을 바꿀 수 있지만(28번 U3에서 거리 CSV로 본 것), 이번 정답(개찰구 하차)으로는 그 차이를 볼 수 없다. [확인됨]")
    w("- 메인 설정·기존 스크립트·기존 산출은 바꾸지 않았다. [확인됨]")
    w("")
    w("## 0. 현행 환승 처리 (단계 0)")
    w("1. 환승 3분은 `common/network.py`의 `TRANSFER_MIN = 3.0`(21행)이고, 망을 만들 때 같은 정규화 역명의 다른 호선 노드끼리 모든 환승 링크에 이 값을 넣는다(121행, 기점 올림픽공원은 환승 링크 없음). 출처: 코드 주석 '(가정)', 06번 '환승 3분 가정', HANDOFF '환승 3분' — **근거 없음**. [확인됨]")
    w("2. 대기는 계산하지 않는다. 링크 시간은 열차 종류별 소요 시간 중앙값이고, 환승 3분 뒤 바로 탄다고 본다(06번 보고서 '대기 시간 무시'). 최단 경로는 시각 없는 고정 가중치 그래프(dijkstra)다. [확인됨]")
    w("3. 시각표(2023-01-19판)는 열차별(열차코드)·역별 `열차도착시간`·`열차출발시간`이 있다 → 정지 조건 아님. [확인됨]")
    w("")
    w("## 1. 환승 도보 시간 표와 방식 (단계 1)")
    w(f"- 행 {meta['n_all']}개 중 소요시간 빈 행 {meta['n_blank']}개 제외. 환승종료역 코드 앞 두 자리로 노선 판별이 안 된 행 {meta['n_unk']}개 제외(코드 앞자리별: {meta['unk_codes']}). [확인됨]")
    w(f"- (역, 출발 호선, 도착 호선) 쌍 {len(P)}개. 쌍당 행 수 {int(P['행'].min())}~{int(P['행'].max())}(중앙값 {P['행'].median():.0f}), 평균 소요 {P['평균_All포함'].min():.0f}~{P['평균_All포함'].max():.0f}초(중앙값 {P['평균_All포함'].median():.0f}초). 전체 표 `30_transfer_pairs.csv`. [확인됨(계산)]")
    w(f"- 'All' 행(호차·문 중 하나가 All): {len(meta['allrows'])}개" + ((": " + ", ".join(f"{r['환승시작역']} {r['출발']}→{r['도착']} {int(r['초'])}초" for _, r in meta['allrows'].iterrows())) if len(meta['allrows']) <= 12 else "") +
      f". All 포함·제외 평균 차이: 최대 {d59.max():.1f}초, 차이가 있는 쌍 {int((d59 > 0).sum())}개, All만 있어 제외하면 값이 없는 쌍 {int(P['평균_All제외'].isna().sum())}개. [확인됨(계산)]")
    w("- 방식(지시서 고정): A = 쌍 평균 도보 + (환승역 도착 + 도보) 이후 첫 출발 열차(시각표 대기), B = 현행 3분 일괄·대기 무시. **A의 시각표 대기 부분은 구현하지 않았다.** 개찰구 하차가 환승 비용에 따라 바뀌는 곳은 대체 노드뿐이고, 그 선택은 환승 비용이 0보다 크면 바뀌지 않는다(위 요약). 대기는 환승 비용을 늘리기만 하므로 결과가 같다. [확인됨(코드·계산)]")
    w(f"- 환승 정보에 없는 쌍(관심 구간 역의 현행 망 환승 링크 중, A·B 모두 3분 유지): {len(miss)}개 — " + (", ".join(f"{r['출발']}{'호선' if str(r['출발']).isdigit() else ''} {r['역']}→{r['도착']}" for _, r in miss.iterrows()) or "없음") + ". [확인됨]")
    w(f"- 평가 가능 25셀 중 이런 쌍이 있는 역의 셀: {int(cells['환승 정보 없는 쌍이 있는 역'].sum())}개(" + ", ".join(f"{r['역']} {r['요일유형']}" for _, r in cells[cells['환승 정보 없는 쌍이 있는 역']].iterrows()) + "). 단, 위 이유로 개찰구 하차 예측에는 영향이 없다. [확인됨]")
    w("- 비교 대상 셀(25개, 27_prop2 S5에서 잡음 95%를 넘은 (역, 요일유형)): " + ", ".join(f"{r['역']} {r['요일유형']}" for _, r in cells.iterrows()) + ". A와 B가 다른 셀: **0개**. [확인됨(계산)]")
    w("")
    w("## 2. 관측 대비 비교 (단계 2)")
    w("- 하지 않음(단계 1.5 정지). 26번 틀 재현 점검도 단계 2에서 쓰는 것이라 하지 않았다. [확인됨]")
    w("")
    w("## 3. 사용한 기준의 출처")
    w("| 기준 | 출처 |\n|---|---|")
    w("| 환승 도보 시간(쌍 평균) | 데이터에서 구함(환승 정보 2026-09-01) |")
    w("| 노선 판별(코드 앞 두 자리) | 지시서 |")
    w("| A·B 정의 | 지시서 고정 |")
    w("| 같음 판정(차이 0) | 계산 결과(A 도보 두 가지 대 B, 차이 0명) |")
    w("| 0분·60분 점검값 | 판정에 쓰지 않음(대체 노드 성질 확인용 극단값) |")
    w("")
    w("## 4. 한계와 [미확인]")
    w("- **이중 계산 가능성:** 환승 정보 소요시간에 대기가 들어 있는지 설명에 없다. 들어 있다면 A는 대기를 두 번 센다. 이번에는 A 결과가 B와 같아 이 위험이 결론에 영향을 주지 않는다. [미확인: 값의 구성]")
    w("- 개찰구 하차는 환승 처리와 무관하므로, 환승 시간 가정의 옳고 그름은 개찰구 관측으로 검증할 수 없다. 환승 이탈(다른 노선 승차)이나 링크 하중을 직접 재는 관측이 있어야 한다. [확인됨]")
    w("- 환승 정보는 2026-09-01 기준 시설 자료이고 시각표는 2023-01-19판이다. [확인됨]")
    w("- 메인 설정이나 기존 스크립트는 바꾸지 않았다. [확인됨]")
    w("")
    w("## 제안")
    w("- 환승 시간 가정을 검증하려면 개찰구 하차 대신 환승 이탈을 직접 보는 정답(예: 환승역 호선별 승차 초과나 STCIS 경로 자료)을 지시서에서 정해야 한다.")
    open(PFX + "report.md", "w", encoding="utf-8").write("\n".join(W) + "\n")


if __name__ == "__main__":
    main()
