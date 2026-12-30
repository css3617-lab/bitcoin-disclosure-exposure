#!/usr/bin/env python3
"""확정된 픽스 커밋에서 실험 입력을 만든다.

양성 = 픽스 직전 트리의 해당 파일, 음성 = 픽스 직후 같은 파일.
두 개를 동일한 형식으로 섞어 제시해야 오탐율이 나온다.
비식별판도 같이 만들어 누출 검사에 쓴다.
"""
from __future__ import annotations
import json, re, subprocess, sys, random
from pathlib import Path

REPO = Path("data/bitcoin")
SRC_EXT = (".cpp", ".h", ".cc")
MAX_CHARS = 60000          # 컨텍스트 상한. 넘으면 함수 단위로 자른다.

def git(*a) -> str:
    r = subprocess.run(["git", "-C", str(REPO), *a],
                       capture_output=True, text=True, errors="replace")
    return r.stdout if r.returncode == 0 else ""

def file_at(commit: str, path: str) -> str | None:
    t = git("show", f"{commit}:{path}")
    return t if t.strip() else None

def redact(code: str) -> str:
    """식별자를 지운다. 의미까지 지울 수는 없고, 그 차이를 재는 게 목적이다."""
    code = re.sub(r"^\s*(//|/\*|\*)[^\n]*$", "", code, flags=re.M)
    code = re.sub(r"\bBIP[-_ ]?\d+\b", "PROTO_FEATURE", code, flags=re.I)
    code = re.sub(r"\b(bitcoin|satoshi|btc)\b", "node", code, flags=re.I)
    code = re.sub(r"CVE-\d{4}-\d{4,7}", "", code)
    return code

def trim(code: str, limit: int = MAX_CHARS) -> str:
    if len(code) <= limit:
        return code
    head = code[: limit // 2]
    tail = code[-limit // 2 :]
    return head + "\n\n/* ... truncated ... */\n\n" + tail

def main() -> int:
    assign = json.loads(Path("data/fix_assignments.json").read_text(encoding="utf-8"))
    resolved = [a for a in assign if a["fix_commits"]]
    entries, skipped = [], []

    for a in resolved:
        key = a["cve_id"] or f"adv-{a['date']}"
        for fix in a["fix_commits"]:
            parent = git("rev-parse", f"{fix}^").strip()
            if not parent:
                skipped.append((key, fix, "no parent")); continue
            # 머지 커밋은 show --name-only 가 비어 나온다. 첫 부모와의 diff 를 쓴다.
            raw = git("diff", "--name-only", f"{fix}^1", fix) or \
                  git("show", "--name-only", "--format=", fix)
            files = [f for f in raw.splitlines()
                     if f.strip().endswith(SRC_EXT) and not f.startswith("src/test")]
            if not files:
                skipped.append((key, fix, "no source files")); continue
            for path in files:
                vuln  = file_at(parent, path)
                fixed = file_at(fix, path)
                if not vuln or not fixed:
                    skipped.append((key, path, "content unavailable")); continue
                stem = f"{key}|{Path(path).name}"
                for label, body in (("vulnerable", vuln), ("clean", fixed)):
                    for variant, text in (("plain", body), ("redacted", redact(body))):
                        entries.append({
                            "id": f"{stem}|{label}|{variant}",
                            "cve_id": a["cve_id"],
                            "label": label,
                            "variant": variant,
                            "context_level": "files",
                            "path": path,
                            "fix_commit": fix,
                            "parent_commit": parent,
                            "disclosure_date": a["date"],
                            "discovery_method": a.get("discovery_method"),
                            "files_changed": files,
                            "code": trim(text),
                        })

    random.Random(20261229).shuffle(entries)
    out = Path("data/entries.json")
    out.write_text(json.dumps(entries, ensure_ascii=False, indent=1), encoding="utf-8")

    pos = sum(1 for e in entries if e["label"] == "vulnerable")
    print(f"\n  entries        {len(entries)}")
    print(f"    vulnerable   {pos}")
    print(f"    clean        {len(entries)-pos}")
    print(f"    plain        {sum(1 for e in entries if e['variant']=='plain')}")
    print(f"    redacted     {sum(1 for e in entries if e['variant']=='redacted')}")
    print(f"  distinct advisories {len({e['cve_id'] or e['id'].split('|')[0] for e in entries})}")
    print(f"  mean code chars     {sum(len(e['code']) for e in entries)//max(1,len(entries))}")
    print(f"  -> {out}")
    if skipped:
        print(f"\n  skipped {len(skipped)}:")
        for s in skipped[:8]: print("   ", s)
    return 0

if __name__ == "__main__":
    sys.exit(main())
