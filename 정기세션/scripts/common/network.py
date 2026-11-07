# -*- coding: utf-8 -*-
"""
열차운행시각표(서울교통공사 20230119판)로 만든 수도권 도시철도 망과 최단 시간 경로 배정.

- 노드 = (시각표 호선, 정규화 역명). 역명은 괄호 부분을 지워 맞춘다(예: '올림픽공원(한국체대)' → '올림픽공원').
- 인접 관계 = 같은 열차코드의 연속 정차. 9호선 토요일판 급행처럼 역을 건너뛰는 행은 '건너뛰기 링크'로 넣고,
  부하를 셀 때는 완행 인접 관계를 따라 사이 역 링크로 펼친다.
- 신분당선·인천1·2호선·경전철처럼 같은 열차코드에 여러 열차가 섞인 노선은 역사코드 순서로 잇고 역간 CHAIN_HOP_MIN분(가정)을 쓴다.
- 연속 정차 쌍이 MIN_TRAINS회 미만인 것(열차코드 재사용 등으로 생긴 가짜 연결)은 버린다.
- 링크 시간 = 열차 종류(급행여부)별 소요 시간 중앙값 중 최솟값(차내 시간만, 대기 시간 무시).
- 환승 = 같은 정규화 역명의 다른 호선 노드끼리 TRANSFER_MIN분(가정).
"""
import re
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

TRANSFER_MIN = 3.0
MIN_TRAINS = 3          # 연속 정차 쌍이 이 횟수 미만이면 링크로 보지 않음
CHAIN_HOP_MIN = 2.5     # 사슬 노선(열차코드로 열차를 구분할 수 없는 노선)의 역간 시간 가정(분)
MAX_HOP_SEC = 20 * 60  # 연속 정차 간격이 이보다 길면 같은 열차의 이어진 운행으로 보지 않음
# 역별 OD '호선' 표기 → 시각표 '호선' 표기. 시각표에 없는 노선(신림선, 별내선, 수도권 광역급행철도)은 None.
OD_LINE_TO_TT = {
    "1호선": "1", "2호선": "2", "3호선": "3", "4호선": "4", "5호선": "5", "6호선": "6", "7호선": "7", "8호선": "8", "9호선": "9",
    "분당선": "수인분당선", "수인선": "수인분당선", "인천1호선": "인천1", "인천2호선": "인천2", "경의중앙선": "경의선",
    "경춘선": "경춘선", "공항철도1호선": "공항철도", "신분당선": "신분당선", "신분당선(연장2)": "신분당선",
    "에버라인선": "용인경전철", "김포골드라인": "김포도시철도", "의정부선": "의정부경전철", "경강선": "경강선",
    "서해선": "서해선", "우이신설선": "우이신설선", "진접선": "4", "7호선(인천)": "7",
    "신림선": None, "별내선": None, "수도권 광역급행철도": None,
}
# 같은 역인데 노선마다 이름이 다른 경우 (정규화 후)
NAME_ALIAS = {"서울": "서울역", "이수": "총신대입구"}


def norm_name(s):
    s = re.sub(r"\(.*?\)", "", str(s)).strip()
    return NAME_ALIAS.get(s, s)


def _secs(x):
    if not isinstance(x, str) or not re.match(r"^\d{1,2}:\d{2}:\d{2}$", x):
        return np.nan
    h, m, s = map(int, x.split(":"))
    return h * 3600 + m * 60 + s


def load_timetable(path, enc="utf-8-sig"):
    t = pd.read_csv(path, encoding=enc, dtype=str)
    t.columns = [c.replace("﻿", "").strip() for c in t.columns]
    for c in t.columns:
        t[c] = t[c].astype(str).str.strip().replace({"nan": np.nan})
    t = t[t["역사코드"].notna()].copy()   # 역사코드 없는 행(예: 1호선 '마전' 신호장)은 승객 역이 아님
    t["역명"] = t["역사명"].map(norm_name)
    t["dep"] = t["열차출발시간"].map(_secs)
    t["arr"] = t["열차도착시간"].map(_secs)
    t["t"] = t["dep"].fillna(t["arr"])
    return t


class Network:
    """daycode: 시각표 '주중주말' 값(DAY/SAT). origin_no_transfer: 이 역명에서는 환승 링크를 만들지 않는다(승차 호선 고정용)."""

    def __init__(self, tt, daycode, origin_no_transfer=()):
        x = tt[(tt["주중주말"] == daycode) & tt["t"].notna()].sort_values(["호선", "열차코드", "방향", "t"])
        nodes = sorted(set(zip(x["호선"], x["역명"])))
        self.nodes = nodes
        self.idx = {n: i for i, n in enumerate(nodes)}
        self.by_name = defaultdict(list)
        for n in nodes:
            self.by_name[n[1]].append(n)
        times = defaultdict(lambda: defaultdict(list))   # (a, b) → 급행여부 → [초]
        local_n = defaultdict(int)
        # 열차코드가 열차 하나를 가리키지 않는 노선(같은 코드에 여러 열차가 섞임) → 역사코드 순서 사슬로 대체
        clean = defaultdict(bool)
        for (line, code, d), g in x.groupby(["호선", "열차코드", "방향"], sort=False):
            if not clean[line] and g["역명"].is_unique and g["t"].diff().dropna().between(1, 900).all():
                clean[line] = True
        self.chain_lines = sorted(l for l in x["호선"].unique() if not clean[l])
        for (line, code, d), g in x.groupby(["호선", "열차코드", "방향"], sort=False):
            if line in self.chain_lines:
                continue
            st, tt_, ex = g["역명"].to_numpy(), g["t"].to_numpy(), g["급행여부"].to_numpy()
            arr = g["arr"].fillna(g["dep"]).to_numpy()
            for i in range(len(st) - 1):
                if st[i] == st[i + 1]:
                    continue
                dt = arr[i + 1] - tt_[i]
                if dt < 0:
                    dt += 86400
                if dt <= 0 or dt > MAX_HOP_SEC:
                    continue
                times[((line, st[i]), (line, st[i + 1]))][ex[i]].append(dt)
                if ex[i] == "0":
                    local_n[(line, st[i], st[i + 1])] += 1
        for line in self.chain_lines:
            s = x[x["호선"] == line].drop_duplicates("역명")
            s = s.assign(c=s["역사코드"].astype(int)).sort_values("c")["역명"].tolist()
            for a, b in zip(s[:-1], s[1:]):
                for u, v in [(a, b), (b, a)]:
                    times[((line, u), (line, v))]["0"] = [CHAIN_HOP_MIN * 60] * MIN_TRAINS
                    local_n[(line, u, v)] = MIN_TRAINS
        local_adj = defaultdict(set)                       # 호선 → {(a, b)} 완행 인접
        for (line, a, b), cnt in local_n.items():
            if cnt >= MIN_TRAINS:
                local_adj[line].add((a, b))
        self.local_adj = local_adj
        self.edges = {}
        for (a, b), byx in times.items():
            if sum(len(v) for v in byx.values()) < MIN_TRAINS:   # 열차코드 재사용 등으로 생긴 드문 가짜 연결 제거
                continue
            self.edges[(a, b)] = min(np.median(v) for v in byx.values()) / 60.0
        for name, ns in self.by_name.items():
            if name in origin_no_transfer:
                continue
            for a in ns:
                for b in ns:
                    if a != b:
                        self.edges[(a, b)] = TRANSFER_MIN
        r = [self.idx[a] for a, b in self.edges]
        c = [self.idx[b] for a, b in self.edges]
        w = list(self.edges.values())
        self.mat = csr_matrix((w, (r, c)), shape=(len(nodes), len(nodes)))
        self._expand_cache = {}

    def shortest(self, src):
        dist, pred = dijkstra(self.mat, indices=self.idx[src], return_predecessors=True)
        return dist, pred

    def path(self, pred, src, dst):
        i, j = self.idx[src], self.idx[dst]
        out = [j]
        while out[-1] != i:
            p = pred[out[-1]]
            if p < 0:
                return None
            out.append(p)
        return [self.nodes[k] for k in out[::-1]]

    def expand(self, a, b):
        """같은 호선 a→b 링크를 완행 인접 역 순서로 펼친다(건너뛰기 링크용). 인접이면 그대로."""
        line = a[0]
        if (a[1], b[1]) in self.local_adj[line]:
            return [(a, b)]
        key = (a, b)
        if key not in self._expand_cache:
            adj = defaultdict(list)
            for u, v in self.local_adj[line]:
                adj[u].append(v)
            prev, q, seen = {a[1]: None}, [a[1]], {a[1]}
            while q:
                u = q.pop(0)
                if u == b[1]:
                    break
                for v in adj[u]:
                    if v not in seen:
                        seen.add(v); prev[v] = u; q.append(v)
            if b[1] not in prev:
                self._expand_cache[key] = [(a, b)]
            else:
                seq, u = [], b[1]
                while u is not None:
                    seq.append(u); u = prev[u]
                seq = seq[::-1]
                self._expand_cache[key] = [((line, seq[i]), (line, seq[i + 1])) for i in range(len(seq) - 1)]
        return self._expand_cache[key]

    def dest_node(self, od_line, name, dist):
        """OD 하차 (호선, 역)에 해당하는 노드. 그 호선 노드가 없으면 같은 역명의 가장 가까운 노드, 그것도 없으면 None."""
        nm = norm_name(name)
        tl = OD_LINE_TO_TT.get(od_line)
        if tl is not None and (tl, nm) in self.idx:
            return (tl, nm)
        cands = self.by_name.get(nm, [])
        if not cands:
            return None
        return min(cands, key=lambda n: dist[self.idx[n]])

    def assign(self, src, demand, sp=None):
        """src 노드에서 demand {도착 노드: 인원}(음수 허용)를 최단 시간 경로 나무로 배정.
        반환: (links {(a, b): 인원} — 같은 호선 링크는 완행 인접 링크로 펼침, transfers {(a, b): 인원} — 같은 역 환승,
               gate {노드: 인원} — 그 노드 개찰구 하차, unreachable 인원)"""
        dist, pred = sp if sp is not None else self.shortest(src)
        acc = np.zeros(len(self.nodes))
        unreachable = 0.0
        for node, v in demand.items():
            i = self.idx[node]
            if not np.isfinite(dist[i]):
                unreachable += v
                continue
            acc[i] += v
        gate = {self.nodes[i]: acc[i] for i in np.nonzero(acc)[0]}
        order = np.argsort(-np.where(np.isfinite(dist), dist, -1))
        links, transfers = defaultdict(float), defaultdict(float)
        for i in order:
            p = pred[i]
            if p < 0 or acc[i] == 0 or not np.isfinite(dist[i]):
                continue
            a, b = self.nodes[p], self.nodes[i]
            if a[0] == b[0]:
                for e in self.expand(a, b):
                    links[e] += acc[i]
            else:
                transfers[(a, b)] += acc[i]
            acc[p] += acc[i]
        return dict(links), dict(transfers), gate, unreachable
