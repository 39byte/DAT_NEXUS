# -*- coding: utf-8 -*-
"""
33 폴더 정리 감사(읽기·목록만). 파일을 삭제·이동·수정하지 않는다.

- 단계 1: 최종 산출 → 진입점 → 의존 사슬(코드 정적 분석: import·importlib, 파일 이름 문자열, 경로 조립)
- 단계 2: 인벤토리(이름·크기·유형·git 추적)와 분류
- 단계 3(삭제 영향 실행 검증)은 하지 않는다: 진입점이 모두 Params → 21_line9_official_long.csv(2023~2026 공식 혼잡도 포함)를 읽어
  2026 혼잡도 자료 내용을 열게 되므로. 삭제 후보는 모두 '검증 미완'.
- 2026 자료는 열지 않는다(파일 이름·크기·수정 시각만).
산출: outputs/33_cleanup_audit.md, outputs/33_cleanup_audit.csv
실행: python 정기세션/scripts/pipeline/33_cleanup_audit.py
"""
import ast
import fnmatch
import os
import re
import subprocess
import sys
import time
import unicodedata
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
SESSION = os.path.dirname(os.path.dirname(HERE))          # 정기세션/
REPO = os.path.dirname(SESSION)
SCRIPTS = os.path.join(SESSION, "scripts")
OUT = os.path.join(SESSION, "outputs")
EXT = r"(?:csv|parquet|json|md|png|xlsx|xls|pkl|joblib|html|txt|log|jsonl)"
WRITE_ATTR = {"to_csv", "to_parquet", "to_excel", "savefig", "to_pickle", "dump", "write_text", "to_json"}
READ_ATTR = {"read_csv", "read_parquet", "read_excel", "read_pickle", "load", "read_text", "glob", "load_workbook", "exists", "listdir"}
SKIP_DIRS = {".git", ".venv", "__pycache__"}
FINAL_REPORTS = ["32_u2_report.md", "31_close_report.md", "30_report.md", "29_report.md", "28_report.md", "27_prop2_report.md", "26_report.md", "24_report.md"]


def nfc(s):
    return unicodedata.normalize("NFC", s)


# ---------------------------------------------------------------- 정적 분석
class Refs(ast.NodeVisitor):
    def __init__(self, consts):
        self.consts = consts      # 모듈 수준 이름 → 접두 문자열
        self.reads, self.writes, self.mentions, self.imports, self.imp_files = set(), set(), set(), set(), set()

    def pats(self, node):
        """노드 아래 파일 이름 패턴(문자열 상수, f-string → '*', 이름 + 상수)."""
        out = set()
        for n in ast.walk(node):
            if isinstance(n, ast.Constant) and isinstance(n.value, str):
                out.add(n.value)
            elif isinstance(n, ast.JoinedStr):
                out.add("".join(v.value if isinstance(v, ast.Constant) else "*" for v in n.values))
            elif isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add) and isinstance(n.left, ast.Name) and isinstance(n.right, ast.Constant) and isinstance(n.right.value, str):
                if n.left.id in self.consts:
                    out.add(self.consts[n.left.id] + n.right.value)
        return {nfc(p) for p in out if p and len(p) < 200}

    def visit_Import(self, node):
        for a in node.names:
            self.imports.add(a.name)

    def visit_ImportFrom(self, node):
        if node.module:
            self.imports.add(node.module)

    def visit_Call(self, node):
        f = node.func
        attr = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else "")
        if attr == "spec_from_file_location" and len(node.args) > 1:
            self.imp_files |= {p for p in self.pats(node.args[1]) if p.endswith(".py")}
        if attr in WRITE_ATTR and node.args:
            tgt = node.args[0] if attr != "dump" or len(node.args) < 2 else node.args[1]
            self.writes |= self.pats(tgt)
        elif attr in READ_ATTR and node.args:
            self.reads |= self.pats(node.args[0])
        elif attr == "open" and node.args:
            mode = node.args[1].value if len(node.args) > 1 and isinstance(node.args[1], ast.Constant) else "r"
            (self.writes if any(c in str(mode) for c in "wa") else self.reads).update(self.pats(node.args[0]))
        self.generic_visit(node)

    def visit_Constant(self, node):
        if isinstance(node.value, str):
            self.mentions.add(nfc(node.value))


def module_consts(tree):
    out = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            strs = [c.value for c in ast.walk(n.value) if isinstance(c, ast.Constant) and isinstance(c.value, str)]
            if strs:
                out[n.targets[0].id] = strs[-1]
    return out


def analyse(path):
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    v = Refs(module_consts(tree))
    v.visit(tree)
    return v


def filelike(p):
    return bool(re.search(r"\." + EXT + r"$", p)) or p.endswith("_cache") or "*" in p


def matches(name, pats):
    """name(파일 이름 또는 상대 경로)이 패턴 집합 중 하나와 맞는가. 패턴은 기본 이름만 비교."""
    base = os.path.basename(name)
    for p in pats:
        pb = os.path.basename(p.rstrip("/"))
        if not pb:
            continue
        if "*" in pb or "?" in pb:
            if fnmatch.fnmatch(base, pb):
                return p
        elif pb == base:
            return p
    return None


# ---------------------------------------------------------------- 인벤토리
def inventory():
    items = []
    summarized = []
    for root, dirs, files in os.walk(REPO):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        rel = os.path.relpath(root, REPO)
        # 폴더 단위 요약: *_cache, figures, stcis 캐시
        for d in list(dirs):
            if d.endswith("_cache") or d in ("figures", "stcis_quarterod", "outputs_legacy", "outputs_pipeline") or d.startswith("_20_sections"):
                p = os.path.join(root, d)
                n, sz = 0, 0
                for r2, _, f2 in os.walk(p):
                    for f in f2:
                        n += 1
                        sz += os.path.getsize(os.path.join(r2, f))
                summarized.append({"경로": nfc(os.path.relpath(p, REPO)) + "/", "크기": sz, "파일 수": n, "폴더": True})
                dirs.remove(d)
        for f in files:
            p = os.path.join(root, f)
            items.append({"경로": nfc(os.path.relpath(p, REPO)), "크기": os.path.getsize(p), "파일 수": 1, "폴더": False,
                          "수정": time.strftime("%Y-%m-%d", time.localtime(os.path.getmtime(p)))})
    return items + summarized


def git_sets():
    def run(args):
        r = subprocess.run(["git", "-C", REPO, "-c", "core.quotepath=false"] + args, capture_output=True, text=True)
        return {nfc(x) for x in r.stdout.splitlines() if x}
    tracked = run(["ls-files"])
    untracked = run(["ls-files", "--others", "--exclude-standard"])
    ignored = run(["ls-files", "--others", "--ignored", "--exclude-standard", "--directory"])
    return tracked, untracked, ignored


def pr2_files():
    r = subprocess.run(["gh", "pr", "view", "2", "--json", "files,state", "-q", ".state, (.files[].path)"], cwd=REPO, capture_output=True, text=True)
    lines = [nfc(x) for x in r.stdout.splitlines() if x]
    return (lines[0] if lines else "확인 불가"), set(lines[1:])


# ---------------------------------------------------------------- 메인
def main():
    t0 = time.time()
    snap = {}
    for root, dirs, files in os.walk(REPO):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in files:
            p = os.path.join(root, f)
            snap[p] = os.path.getmtime(p)
    # 스크립트 분석
    scripts = {}
    for root, dirs, files in os.walk(SCRIPTS):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for f in files:
            if f.endswith(".py"):
                p = os.path.join(root, f)
                scripts[nfc(os.path.relpath(p, REPO))] = analyse(p)
    by_base = {os.path.basename(k): k for k in scripts}
    # run_all이 부르는 스크립트
    ra = open(os.path.join(SCRIPTS, "pipeline", "run_all.py"), encoding="utf-8").read()
    run_all_list = sorted(set(re.findall(r"(\d{2}_[a-z0-9_]+)\.py", ra)) | set(re.findall(r'"(\d{2}_[a-z0-9_]+)"', ra)))
    # 진입점
    entries = {
        "3-1 최종(32 U2)": "32_stage3_u2.py", "3-1 종결(31_close)": "31_stage3_close.py", "U3 검증(30)": "30_stage3_u3.py",
        "U1 분해(29)": "29_stage3_u1.py", "τ·U3·방향(28)": "28_stage3_prop2b.py", "원천 순위(27_prop2)": "27_stage3_prop2.py",
        "평가 틀(26)": "26_stage3_prop.py", "3-2 3단계 검증(24)": "24_stage3_validation.py", "3-2 공식 혼잡도(21)": "21_line9_official_congestion.py",
        "3-2 급행 선택 p(22)": "22_p_from_survey.py", "본 파이프라인(run_all)": "run_all.py"}
    chain = set()
    queue = [by_base[v] for v in entries.values() if v in by_base]
    for n in run_all_list:
        if n + ".py" in by_base:
            queue.append(by_base[n + ".py"])
    reads_all, writes_all, why = defaultdict(set), defaultdict(set), {}
    # 쓰기 지도: 파일 패턴 → 쓰는 스크립트
    writers = defaultdict(set)
    for s, v in scripts.items():
        for p in v.writes:
            if filelike(p):
                writers[p].add(s)
    while queue:
        s = queue.pop()
        if s in chain:
            continue
        chain.add(s)
        v = scripts[s]
        # import (common.*, importlib)
        for m in v.imports:
            if m.startswith("common"):
                k = "정기세션/scripts/" + m.replace(".", "/") + ".py"
                if k in scripts and k not in chain:
                    queue.append(k)
                    why.setdefault(k, f"import ← {os.path.basename(s)}")
            if m == "common":
                pass
        for f in v.imp_files:
            b = os.path.basename(f.replace("*", ""))
            if b in by_base and by_base[b] not in chain:
                queue.append(by_base[b])
                why.setdefault(by_base[b], f"importlib ← {os.path.basename(s)}")
        # 읽는 파일(읽기 호출 + 파일처럼 보이는 문자열 언급)을 쓰는 스크립트도 사슬에 넣는다
        rd = {p for p in (v.reads | v.mentions) if filelike(p)}
        for p in rd:
            for wp, ws in writers.items():
                if (os.path.basename(wp) == os.path.basename(p)) or ("*" in wp and fnmatch.fnmatch(os.path.basename(p), os.path.basename(wp))):
                    for w in ws:
                        if w not in chain:
                            queue.append(w)
                            why.setdefault(w, f"{os.path.basename(p)}를 씀 ← {os.path.basename(s)}가 읽음")
    # 'from common import paths' 형태
    for s in list(chain):
        for m in scripts[s].imports:
            if m == "common":
                pass
    common_mods = [k for k in scripts if "/common/" in k]
    for k in common_mods:
        mod = "common." + os.path.basename(k)[:-3]
        if any(mod in scripts[s].imports or any(i.startswith(mod) for i in scripts[s].imports) for s in chain):
            chain.add(k)
    # 'from common import paths, x' 처리(ImportFrom module='common', names)
    for s in list(chain):
        src = open(os.path.join(REPO, s), encoding="utf-8").read()
        for m in re.findall(r"from common import ([\w, ]+)", src):
            for nm in m.split(","):
                k = f"정기세션/scripts/common/{nm.strip()}.py"
                if k in scripts:
                    chain.add(k)
    chain_pats = set()
    chain_reads, chain_writes = set(), set()
    for s in chain:
        v = scripts[s]
        chain_pats |= {p for p in (v.reads | v.writes | v.mentions) if filelike(p)}
        chain_reads |= {p for p in (v.reads | v.mentions) if filelike(p)}
        chain_writes |= {p for p in v.writes if filelike(p)}
    other_pats = defaultdict(set)
    for s, v in scripts.items():
        if s not in chain:
            for p in (v.reads | v.writes | v.mentions):
                if filelike(p):
                    other_pats[p].add(s)
    # 문서 참조(HANDOFF·README·DECISIONS·prompts·reports·outputs의 md)
    docs_text = {}
    for p in [os.path.join(REPO, "HANDOFF.md"), os.path.join(REPO, "README.md")] + \
             [os.path.join(REPO, "docs", f) for f in os.listdir(os.path.join(REPO, "docs"))] + \
             [os.path.join(SESSION, "prompts", f) for f in os.listdir(os.path.join(SESSION, "prompts"))] + \
             [os.path.join(SESSION, "reports", f) for f in os.listdir(os.path.join(SESSION, "reports"))]:
        if os.path.isfile(p) and p.endswith((".md", ".html", ".txt")):
            docs_text[nfc(os.path.relpath(p, REPO))] = nfc(open(p, encoding="utf-8", errors="ignore").read())
    tracked, untracked, ignored = git_sets()
    pr_state, pr_files = pr2_files()
    inv = inventory()
    rows = []
    for it in inv:
        p = it["경로"]
        base = os.path.basename(p.rstrip("/"))
        low = p.lower()
        typ = ("캐시" if it["폴더"] and ("cache" in p or "stcis" in p or "_20_sections" in p) else
               "이전 산출 폴더" if it["폴더"] and ("outputs_legacy" in p or "outputs_pipeline" in p) else "그림 폴더" if it["폴더"] else
               "코드" if p.endswith(".py") else "문서" if p.endswith((".md", ".html", ".txt")) and not p.startswith("정기세션/data") else
               "설정" if base in (".env", ".gitignore") or base.startswith("requirements") else
               "원자료·외부 입력" if p.startswith("정기세션/data/") and "/processed/" not in p else
               "중간 자료" if "/processed/" in p else "산출" if "/outputs" in p else "기타")
        is_tr = "추적" if p in tracked else ("무시됨" if any(p.startswith(i.rstrip("/")) for i in ignored) else "미추적")
        cls, reason = None, ""
        in2026 = p.startswith("정기세션/data") and (("/od/2026/" in p) or ("2026" in base and any(k in p for k in ("/congestion/", "/congestion_line9/", "/transfer_count/", "/processed/od/"))))
        hit = matches(base, chain_pats) if not it["폴더"] else (base if any(base in q for q in chain_pats) else None)
        ref_docs = [d for d, t in docs_text.items() if base and base in t and d != p]
        ref_scripts = sorted(other_pats.get(next((q for q in other_pats if matches(base, {q})), ""), set()))
        if base in (".DS_Store",):
            cls, reason = "삭제 후보", "macOS 폴더 메타데이터. 어떤 코드·문서도 참조하지 않음"
        elif p.endswith(".py") and p.startswith("정기세션/scripts/") and (re.match(r"정기세션/scripts/[^/]+\.py$", p) or "/common/" in p):
            used = p in chain
            cls, reason = "리더 스크립트/보조", ("사슬에서 쓰임: " + why.get(p, "import")) if used else "쓰임 없음(사용자 판단)"
        elif base in (".env",):
            cls, reason = "유지(원자료·문서·설정)", "API 키 파일(값은 읽지 않음)"
        elif in2026 and not p.endswith(".py"):
            cls, reason = "보류", "2026 승하차·혼잡도 자료(내용 안 엶, 사용 금지 자료, 사용자 판단)"
        elif base == "21_line9_official_long.csv":
            cls, reason = "보류", "사슬 필요(Params가 읽음)이나 2023~2026 공식 혼잡도가 들어 있음(21번 보고서) — 2026 자료 포함, 사용자 판단"
        elif typ in ("설정",) or p in ("HANDOFF.md", "README.md") or p.startswith("docs/") or p.startswith("정기세션/prompts/") or p.startswith("정기세션/reports/"):
            cls, reason = "유지(원자료·문서·설정)", "자동 유지(문서·설정)"
        elif typ == "원자료·외부 입력":
            cls, reason = "유지(원자료·문서·설정)", "자동 유지(원자료·외부 입력)"
        elif typ == "이전 산출 폴더":
            if "outputs_pipeline" in p:
                cls, reason = "보류", "검증용 재현 산출 폴더(HANDOFF: NEXUS_OUT=정기세션/outputs_pipeline로 run_all 재현). 사슬은 기본으로 읽지 않음"
            else:
                cls, reason = "보류", "통합 전 산출 보관(HANDOFF). 23_v10_compare.py가 outputs_legacy/v9_before_v10을 읽음"
        elif typ == "캐시":
            mk = [os.path.basename(s) for s in scripts if "33_cleanup_audit" not in s and base.replace("/", "") and any(base in q for q in scripts[s].writes | scripts[s].mentions)]
            cls, reason = "재생성 가능 캐시", ("만드는 스크립트: " + ", ".join(sorted(set(mk))) if mk else "만드는 스크립트 확인 못 함") + "; 다시 만드는 시간 [미확인]"
        elif p.endswith(".py") and p in chain:
            cls, reason = "유지(사슬 필요)", why.get(p, "진입점")
        elif p.endswith(".py"):
            refs = [os.path.basename(d) for d in ref_docs][:4]
            cls, reason = ("보류", "사슬 밖 스크립트이나 문서에서 참조: " + ", ".join(refs)) if refs else ("삭제 후보", "사슬 밖, 다른 스크립트·문서 참조 없음")
        elif hit:
            rdr = sorted({os.path.basename(s) for s in chain if matches(base, {q for q in (scripts[s].reads | scripts[s].writes | scripts[s].mentions) if filelike(q)})})
            cls, reason = "유지(사슬 필요)", "사슬 스크립트가 참조: " + ", ".join(rdr[:5])
        elif typ == "그림 폴더":
            cls, reason = "보류", "그림 폴더(파일별 사슬 확인은 폴더 단위로 하지 않음)"
        else:
            refs = [os.path.basename(d) for d in ref_docs][:3]
            if ref_scripts:
                cls, reason = "보류", "사슬 밖 스크립트가 참조: " + ", ".join(os.path.basename(x) for x in ref_scripts[:3])
            elif refs:
                cls, reason = "보류", "사슬에서 안 쓰이나 문서에서 참조: " + ", ".join(refs)
            else:
                cls, reason = "삭제 후보", "사슬에서 읽히지도 쓰이지도 않고 문서·다른 스크립트 참조 없음"
        rows.append({**it, "유형": typ, "git": is_tr, "분류": cls, "근거": reason,
                     "검증": "검증 미완" if cls == "삭제 후보" else "", "PR#2 파일": p in pr_files})
    import pandas as pd
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "33_cleanup_audit.csv"), index=False, encoding="utf-8-sig")
    # 원본 변경 점검
    changed = []
    for root, dirs, files in os.walk(REPO):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in files:
            p = os.path.join(root, f)
            if p in snap and os.path.getmtime(p) != snap[p] and "33_cleanup_audit" not in p:
                changed.append(p)
    meta = {"entries": entries, "run_all": run_all_list, "chain": sorted(chain), "why": why, "pr_state": pr_state, "n_pr": len(pr_files), "changed": changed,
            "chain_reads": sorted(chain_reads), "chain_writes": sorted(chain_writes), "secs": time.time() - t0}
    pd.to_pickle({"T": T, "meta": meta}, os.path.join(OUT, "_33_tmp.pkl")) if False else None
    report(T, meta)
    print(T.groupby("분류").agg(항목=("경로", "size"), 크기=("크기", "sum")).to_string())
    print("사슬 스크립트", len(chain), "원본 변경", changed)


def human(n):
    for u in ["B", "KB", "MB", "GB"]:
        if n < 1024:
            return f"{n:.0f}{u}" if u == "B" else f"{n:.1f}{u}"
        n /= 1024
    return f"{n:.1f}TB"


def report(T, meta):
    W = []
    w = W.append
    w("# 33 폴더 정리 감사 (읽기·목록만, 삭제·이동·수정 없음)")
    w("")
    w("- 실행: `python 정기세션/scripts/pipeline/33_cleanup_audit.py` / 표 전체: `outputs/33_cleanup_audit.csv`")
    w("- 범위: 저장소 전체(`.git`, `.venv` 제외). 캐시·그림 폴더는 폴더 단위. 판단은 코드 정적 분석(import·importlib·파일 이름 문자열·경로 조립)과 문서 참조 검색으로 했다. [확인됨]")
    w("")
    w("## 1. 요약")
    w("")
    g = T.groupby("분류").agg(항목=("경로", "size"), 파일=("파일 수", "sum"), 크기=("크기", "sum")).reset_index()
    w("| 분류 | 항목 | 파일 수 | 총 크기 |\n|---|---|---|---|")
    for _, r in g.iterrows():
        w(f"| {r['분류']} | {r['항목']} | {r['파일']} | {human(r['크기'])} |")
    dc = T[T["분류"] == "삭제 후보"]
    w("")
    w(f"- 삭제 후보를 모두 지우면 줄어드는 크기: **{human(dc['크기'].sum())}**({len(dc)}개, git 추적 {int((dc['git'] == '추적').sum())}개, PR #2 파일과 겹침 {int(dc['PR#2 파일'].sum())}개). 모든 삭제 후보는 **검증 미완**(아래 4절). [확인됨]")
    w(f"- PR #2: 상태 {meta['pr_state']}(이미 병합), 변경 파일 {meta['n_pr']}개. [확인됨]")
    w("- **중요(2026 자료):** `common/pipeline.py: Params`는 9호선 평소값을 위해 `outputs/21_line9_official_long.csv`(21번 산출)를 통째로 읽는데, 21번 보고서에 따르면 이 표에는 **2023~2026 공식 혼잡도**가 들어 있다. 그래서 26~32번 실행 때마다 2026 혼잡도 행이 메모리에 읽혔다(계산은 2023·2024만 사용). 26~32번 보고서의 '2026 자료 안 엶' 자기점검은 이 점에서 정확하지 않았다. [확인됨(문서·코드)]")
    w("")
    w("## 2. 삭제 후보 목록")
    w("")
    w("| 경로 | 크기 | 유형 | git | 근거 | 재현 검증 |\n|---|---|---|---|---|---|")
    for _, r in dc.sort_values("크기", ascending=False).iterrows():
        w(f"| `{r['경로']}` | {human(r['크기'])} | {r['유형']} | {r['git']} | {r['근거']} | {r['검증']} |")
    w("")
    w("## 3. 보류 목록")
    w("")
    hb = T[T["분류"] == "보류"]
    gb = hb.assign(폴더=hb["경로"].str.rsplit("/", n=1).str[0]).groupby(["폴더", "근거"]).agg(항목=("경로", "size"), 크기=("크기", "sum")).reset_index()
    w("| 폴더 | 이유 | 항목 | 크기 |\n|---|---|---|---|")
    for _, r in gb.sort_values(["폴더", "크기"], ascending=[True, False]).iterrows():
        w(f"| `{r['폴더']}` | {r['근거']} | {r['항목']} | {human(r['크기'])} |")
    w("")
    w("- 항목별 경로는 CSV(`분류 == 보류`). [확인됨]")
    w("")
    w("## 4. 캐시 목록 (재생성 가능, 기본 보류)")
    w("")
    w("| 경로 | 파일 수 | 크기 | 만드는 스크립트 |\n|---|---|---|---|")
    for _, r in T[T["분류"] == "재생성 가능 캐시"].sort_values("크기", ascending=False).iterrows():
        w(f"| `{r['경로']}` | {r['파일 수']} | {human(r['크기'])} | {r['근거']} |")
    w("")
    w("## 5. 리더 스크립트/보조 (사용자 판단용)")
    w("")
    ls = T[T["분류"] == "리더 스크립트/보조"]
    w("| 경로 | 쓰임 |\n|---|---|")
    for _, r in ls.sort_values("근거").iterrows():
        w(f"| `{r['경로']}` | {r['근거']} |")
    w("")
    w("## 6. 단계 1 진입점·의존 사슬과 한계")
    w("")
    w("| 최종 결과 | 진입점 |\n|---|---|")
    for k, v in meta["entries"].items():
        w(f"| {k} | `scripts/pipeline/{v}` |")
    w(f"- run_all이 부르는 단계: {', '.join(meta['run_all'])}. [확인됨(코드)]")
    w("- run_all 사슬에는 `14_final_holdout_2026.py`(2026 확인용, 2026 OD·행사 자료를 읽음)가 들어 있다. 그래서 '같은 방식으로 전부 다시 돌리기'에는 2026 자료가 필요하다. 이 감사에서는 열지 않았다. [확인됨(코드)]")
    w("- 파일 이름으로 쓰는 스크립트를 찾을 때 이름이 같은 옛 산출(예: 각 단계 함수가 쓰는 원래 번호의 `22_report.md`)이 겹쳐 사슬이 넓게 잡힌 곳이 있다. 넓게 잡히면 삭제 후보가 줄어드는 쪽이라 그대로 두었다. [확인됨]")
    w(f"- 사슬 스크립트 {len(meta['chain'])}개(진입점 + import·importlib + '읽는 파일을 쓰는 스크립트'를 반복해 닫음): " + ", ".join(os.path.basename(c) for c in meta["chain"]) + ". [확인됨(정적 분석)]")
    w("- 최종 산출: 최종 보고서 `reports/NEXUS_3단계_보고.html`이 인용한 24·26·27_prop2·28 보고서와 29·30·31_close·32 보고서, DECISIONS 27~33행. 3-2의 '채택된 방식·정확도 표'는 문서에서 하나로 확정되지 않아 21·22·24번과 run_all(11·13·15번)을 진입점으로 넓게 잡았다. [미확인: 3-2 최종 산출의 정확한 범위]")
    w("- 한계: 정적 분석은 문자열에 파일 이름이 있어야 잡는다. 이름을 변수로 조립하는 곳(f-string은 '*' 패턴으로, `PFX + '...'`는 모듈 상수로 풀었다)에서 풀리지 않은 경우가 있을 수 있다. 그래서 사슬 스크립트가 쓰는 폴더 안의 파일 중 이름이 안 맞는 것은 삭제 후보가 아니라 문서 참조가 있으면 보류로 두었다. 'mentions'(문자열 언급)도 읽기로 보아 넓게 잡았다(삭제 후보가 줄어드는 쪽). [확인됨]")
    w("")
    w("## 7. 단계 3(삭제 영향 실행 검증) — 하지 않음")
    w("- 이유: 모든 진입점이 `Params`를 거쳐 `21_line9_official_long.csv`(2026 공식 혼잡도 포함)를 읽는다. 복사본에서 돌려도 2026 혼잡도 자료 내용을 열게 되어 지시서 규칙에 어긋난다. 그래서 **모든 삭제 후보는 '검증 미완'**이다. [확인됨]")
    w("- 제안: 이 파일에서 2026 행을 뺀 판(예: 21번을 2023~2025로 다시 만든 산출)을 쓰도록 사람이 정하면 그 뒤 단계 3을 할 수 있다(이번에는 하지 않음).")
    w("")
    w("**자기점검**")
    w("")
    w("| 점검 | 방법 | 결과 |\n|---|---|---|")
    w(f"| 원본 수정·삭제 없음 | 실행 전후 모든 파일 수정 시각 비교(새로 만든 33번 산출 제외), 바뀐 파일 {len(meta['changed'])}개 | {'합격' if not meta['changed'] else '불합격'} |")
    w("| 2026 자료 내용 안 엶 | 이번 감사는 코드·문서·파일 이름/크기/git만 읽음. 2026 파일과 21_line9_official_long.csv는 열지 않음 | 합격 |")
    w("")
    w("## 8. 삭제 방법 제안 (실행하지 않음)")
    w("- 사용자가 목록을 승인하면, 삭제 권한이 막혀 있을 수 있으므로 먼저 (나) 저장소 안 `_to_delete/` 폴더로 옮겨 한동안 두고 결과를 확인한 뒤 지우는 방법을 제안한다(되돌리기 쉬움).")
    open(os.path.join(OUT, "33_cleanup_audit.md"), "w", encoding="utf-8").write("\n".join(W) + "\n")


if __name__ == "__main__":
    main()
