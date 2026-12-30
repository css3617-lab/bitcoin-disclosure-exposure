#!/usr/bin/env python3
"""통제군: 정적 분석 도구를 같은 입력에 돌린다 (논문 5.3절).

중요. 컴파일이나 파싱에 실패한 항목을 '결함 없음'으로 기록하면
"정적 도구는 아무것도 못 찾았다"는 가짜 결과가 된다. 실제로는
분석 자체가 수행되지 않은 것이다. 여기서는 세 상태를 구분한다.

    analyzed        도구가 파일을 실제로 분석했다
    not_analyzable  파싱/컴파일 실패. 통제군 비율 계산에서 제외한다
    error           도구 실행 자체가 실패

Bitcoin Core 의 .cpp 는 생성 헤더와 외부 의존성이 필요해 격리 상태로는
분석되지 않는다. 제대로 하려면 각 과거 커밋에서 빌드를 구성해야 하고,
그 비용이 통제군의 실제 비용이다. --worktree 로 체크아웃 경로를 주면
인클루드를 걸어 시도한다.

사용:
    python scripts/run_static.py --tool clang --entries data/entries.json
    python scripts/run_static.py --tool semgrep --rules rules/cpp-resource.yml
"""
from __future__ import annotations
import argparse, json, re, shutil, subprocess, sys, tempfile
from pathlib import Path

def tool_version(cmd: str) -> str:
    if not shutil.which(cmd): return "MISSING"
    r = subprocess.run([cmd, "--version"], capture_output=True, text=True)
    return ((r.stdout or r.stderr).strip().splitlines() or ["?"])[0]

PARSE_FAIL = re.compile(r"fatal error|file not found|could not be parsed|syntax error",
                        re.IGNORECASE)

def run_clang(path: Path, includes: list[str]) -> dict:
    cmd = ["clang", "--analyze", "-Xanalyzer", "-analyzer-output=text", "-std=c++20"]
    for inc in includes: cmd += ["-I", inc]
    cmd.append(str(path))
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        return {"status": "error", "findings": [], "detail": "timeout"}
    err = r.stderr
    if PARSE_FAIL.search(err):
        first = next((l for l in err.splitlines() if PARSE_FAIL.search(l)), "")
        return {"status": "not_analyzable", "findings": [], "detail": first[:200]}
    findings = [l for l in err.splitlines()
                if ": warning:" in l and "command-line" not in l]
    return {"status": "analyzed", "findings": [{"raw": f} for f in findings]}

def run_semgrep(path: Path, rules: str | None) -> dict:
    cfg = rules or "auto"
    cmd = ["semgrep", "--config", cfg, "--json", "--quiet",
           "--metrics", "off", "--disable-version-check", str(path)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return {"status": "error", "findings": [], "detail": "timeout"}
    try:
        out = json.loads(r.stdout or "{}")
    except json.JSONDecodeError:
        return {"status": "error", "findings": [], "detail": (r.stderr or "")[:200]}
    errs = out.get("errors", [])
    if errs and not out.get("results"):
        return {"status": "not_analyzable", "findings": [],
                "detail": str(errs[0])[:200]}
    return {"status": "analyzed", "findings": out.get("results", [])}

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tool", choices=("clang", "semgrep"), required=True)
    ap.add_argument("--entries", type=Path, default=Path("data/entries.json"))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--rules", default=None, help="semgrep 로컬 룰 파일")
    ap.add_argument("--worktree", type=Path, default=None,
                    help="인클루드를 걸 체크아웃 경로 (예: data/bitcoin)")
    args = ap.parse_args()

    version = tool_version(args.tool)
    if version == "MISSING":
        print(f"{args.tool} 미설치", file=sys.stderr); return 1
    print(f"{args.tool}  {version}")

    includes = []
    if args.worktree:
        for sub in ("src", "src/univalue/include", "."):
            p = args.worktree / sub
            if p.is_dir(): includes.append(str(p))
        print(f"include paths: {includes or '(none found)'}")
    else:
        print("include paths: none  (.cpp 는 대부분 not_analyzable 로 기록됩니다)")

    entries = [e for e in json.loads(args.entries.read_text(encoding="utf-8"))
               if e["context_level"] == "files" and e["variant"] == "plain"]
    print(f"entries: {len(entries)}")

    out_path = args.out or Path(f"data/raw/static_{args.tool}.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tally = {"analyzed": 0, "not_analyzable": 0, "error": 0}
    with out_path.open("w", encoding="utf-8") as fh, tempfile.TemporaryDirectory() as td:
        for n, e in enumerate(entries, 1):
            src = Path(td) / Path(e["path"]).name
            src.write_text(e["code"], encoding="utf-8")
            res = (run_clang(src, includes) if args.tool == "clang"
                   else run_semgrep(src, args.rules))
            tally[res["status"]] += 1
            flagged = res["status"] == "analyzed" and bool(res["findings"])
            fh.write(json.dumps({
                "entry_id": e["id"], "label": e["label"],
                "arm": f"static_{args.tool}", "context_level": e["context_level"],
                "tool_version": version, "analysis_status": res["status"],
                "detail": res.get("detail"),
                "n_findings": len(res["findings"]),
                # 분석되지 않은 항목은 runs 를 비워 채점에서 제외되게 한다
                "runs": ([{"run": 0, "flagged": flagged, "parse_ok": True,
                           "file": e["path"]}] if res["status"] == "analyzed" else []),
                "findings": res["findings"][:20],
            }, ensure_ascii=False) + "\n")
            if n % 25 == 0: print(f"  {n}/{len(entries)}")

    cov = tally["analyzed"] / max(1, len(entries))
    print(f"\n  analyzed       {tally['analyzed']}")
    print(f"  not_analyzable {tally['not_analyzable']}")
    print(f"  error          {tally['error']}")
    print(f"  coverage       {cov:.1%}")
    print(f"  -> {out_path}")
    if cov < 0.5:
        print("\n  통제군 적용률이 절반 미만입니다. 논문 5.3절에 이 수치를")
        print("  반드시 보고하세요. 분석되지 않은 항목을 '결함 없음'으로")
        print("  세면 통제군이 인위적으로 약해집니다.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
