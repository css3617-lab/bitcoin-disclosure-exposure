#!/usr/bin/env python3
"""권고를 픽스 커밋에 매핑한다 — 릴리스 창 방식 (논문 4.1절 개정).

왜 이 방식인가. CVE 번호로 커밋 메시지를 검색하는 통상적 방법은
Bitcoin Core에서 거의 작동하지 않는다. 실측 결과 공개 권고 31건 중
정확히 한 커밋으로 해소된 것은 2건뿐이고, 25건은 어떤 커밋 메시지에도
CVE 번호가 없다. 프로젝트가 결함을 조용히 고친 뒤 나중에 공개하는
엠바고 관행 때문이며, 이 사실 자체가 논문 2.2절의 근거가 된다.

대신 권고가 밝힌 수정 버전을 이용한다. 메인터넌스 릴리스
(x.y.Z, Z>0)는 창이 좁아 — 실측 중앙값 32개 코드 커밋 — 권고
본문이 지목하는 서브시스템과 맞추면 사람이 픽스를 고를 수 있다.

이 스크립트는 후보를 좁혀 줄 뿐 픽스를 확정하지 않는다. 잘못 고른
커밋은 코퍼스 전체를 오염시키므로 마지막 판단은 사람이 한다.

사용:
    python scripts/map_fixes.py --repo data/bitcoin \
        --seed data/advisories_seed.json --out data/fix_candidates.json
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

# 릴리스 기계류. 픽스일 수 없는 커밋을 후보에서 뺀다.
NOISE = re.compile(
    r"^(doc|ci|build|test|qa|depends|gui|contrib|Merge)\b"
    r"|release note|bump version|manual page|translation",
    re.IGNORECASE,
)

# 권고 제목의 낱말 -> 소스 경로 조각. 후보 정렬에만 쓴다.
SUBSYSTEM_HINTS = {
    "net_processing": ("peer", "announce", "inv", "getdata", "headers",
                       "block propagation", "addr", "orphan", "stall",
                       "blocktxn", "tx download"),
    "net.cpp": ("connection", "socket", "tor", "whitelist", "banlist",
                "self connection", "urgent data", "socks"),
    "validation": ("block processing", "reorg", "undo", "consensus",
                   "invalid block", "witness"),
    "script": ("script interpreter", "interpreter"),
    "node/miner": ("block template",),
    "txmempool": ("mempool", "unconfirmed transaction", "truc"),
}

VERSION = re.compile(r"v?(\d+)\.(\d+)(?:\.(\d+))?")


def git(repo: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(repo), *args],
                       capture_output=True, text=True, check=False)
    return r.stdout.strip() if r.returncode == 0 else ""


def parse_version(text: str | None) -> tuple[int, ...] | None:
    if not text:
        return None
    m = VERSION.search(text)
    if not m:
        return None
    major, minor, patch = m.group(1), m.group(2), m.group(3)
    return (int(major), int(minor), int(patch) if patch else 0)


def all_tags(repo: Path) -> list[tuple[tuple[int, ...], str]]:
    out = []
    for t in git(repo, "tag").splitlines():
        if re.fullmatch(r"v\d+\.\d+(\.\d+)?", t):
            parts = [int(x) for x in t[1:].split(".")]
            while len(parts) < 3:
                parts.append(0)
            out.append((tuple(parts), t))
    out.sort()
    return out


def window_for(tags, fixed: tuple[int, ...]) -> tuple[str, str] | None:
    """수정 버전 직전 태그와 그 태그 사이를 돌려준다."""
    names = {v: n for v, n in tags}
    if fixed not in names:
        return None
    same_series = [v for v, _ in tags if v[:2] == fixed[:2] and v < fixed]
    if same_series:
        return names[max(same_series)], names[fixed]
    earlier = [v for v, _ in tags if v < fixed]
    return (names[max(earlier)], names[fixed]) if earlier else None


def rank(subject: str, title: str) -> int:
    """권고 제목이 가리키는 서브시스템과 겹치면 점수를 올린다."""
    score = 0
    low_t = title.lower()
    low_s = subject.lower()
    for path, words in SUBSYSTEM_HINTS.items():
        if any(w in low_t for w in words):
            if path.split("/")[-1].split(".")[0] in low_s:
                score += 3
    title_words = set(re.findall(r"[a-z]{5,}", low_t))
    subject_words = set(re.findall(r"[a-z]{5,}", low_s))
    score += len(title_words & subject_words)
    return score


def candidates(repo: Path, win: tuple[str, str], title: str) -> list[dict]:
    a, b = win
    raw = git(repo, "log", "--format=%H%x1f%s", f"{a}..{b}")
    out = []
    for line in raw.splitlines():
        if "\x1f" not in line:
            continue
        sha, subject = line.split("\x1f", 1)
        if NOISE.search(subject):
            continue
        files = git(repo, "show", "--name-only", "--format=", sha)
        paths = [f for f in files.splitlines()
                 if f.startswith("src/") and not f.startswith("src/test")]
        if not paths:
            continue
        out.append({
            "commit": sha,
            "subject": subject,
            "src_files": paths[:10],
            "score": rank(subject, title),
        })
    out.sort(key=lambda c: -c["score"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, default=Path("data/bitcoin"))
    ap.add_argument("--seed", type=Path,
                    default=Path("data/advisories_seed.json"))
    ap.add_argument("--out", type=Path,
                    default=Path("data/fix_candidates.json"))
    ap.add_argument("--top", type=int, default=5)
    args = ap.parse_args()

    tags = all_tags(args.repo)
    advisories = json.loads(args.seed.read_text(encoding="utf-8"))

    results, resolved, no_window = [], 0, 0
    for adv in advisories:
        fixed = parse_version(adv.get("fixed"))
        win = window_for(tags, fixed) if fixed else None
        if not win:
            no_window += 1
            results.append({**adv, "window": None, "candidates": [],
                            "note": "수정 버전 미기재 또는 태그 없음. "
                                    "권고 본문에서 버전을 확인할 것"})
            continue
        cands = candidates(args.repo, win, adv["title"])[: args.top]
        if cands:
            resolved += 1
        results.append({**adv, "window": list(win), "candidates": cands,
                        "note": "사람이 1건을 확정할 것"})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False),
                        encoding="utf-8")

    print(f"\n  권고            {len(advisories)}")
    print(f"  창 확보         {len(advisories) - no_window}")
    print(f"  후보 제시       {resolved}")
    print(f"  버전 미상       {no_window}")
    print(f"  -> {args.out}\n")
    print("  각 항목의 candidates 에서 픽스 1건을 사람이 고르고,")
    print("  fix_commit 필드에 적어 build_entries.py 로 넘기세요.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
