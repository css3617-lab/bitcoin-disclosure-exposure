#!/usr/bin/env python3
"""Bitcoin Core 보안 권고를 수집해 픽스 커밋에 매핑한다 (논문 4.1절).

권고문 원문과 NVD 레코드를 1차 자료로 쓰고, 릴리스 노트는 보조로 쓴다.
픽스 커밋 해시로 해소되지 않는 항목은 제외하고 로그에 남긴다.
커밋 직전 트리 상태가 실험 입력이기 때문이다.

사용:
    python scripts/collect_corpus.py --repo /path/to/bitcoin --out data/advisories.json
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import subprocess
import sys
from dataclasses import dataclass, asdict, field
from pathlib import Path

import requests

log = logging.getLogger("collect")

NVD_API = "https://services.nvd.nist.gov/rest/json/cves/2.0"
ADVISORY_INDEX = "https://bitcoincore.org/en/security-advisories/"

# 권고문·커밋 메시지에서 보안 수정을 가려내는 표현.
# 과포함 쪽으로 기울여 두고, 사람이 걸러낸다. 놓친 항목은 복구할 수 없다.
SECURITY_HINTS = re.compile(
    r"\b(CVE-\d{4}-\d{4,7}|security|vulnerab|exploit|overflow|underflow"
    r"|out[- ]of[- ]bounds|use[- ]after[- ]free|denial[- ]of[- ]service"
    r"|\bDoS\b|crash|memory exhaustion|remote|malicious peer|sanitiz)",
    re.IGNORECASE,
)

VULN_CLASSES = (
    "denial-of-service",
    "memory-exhaustion",
    "remote-crash",
    "consensus",
    "resource-leak",
    "other",
)


@dataclass
class Advisory:
    """권고 하나. 논문 4.2절의 레코드 구조와 일치시킨다."""

    cve_id: str | None = None
    title: str = ""
    disclosure_date: str | None = None
    severity: str | None = None
    vuln_class: str = "other"
    affected_versions: list[str] = field(default_factory=list)
    fixed_versions: list[str] = field(default_factory=list)
    fix_commit: str | None = None
    parent_commit: str | None = None
    fix_date: str | None = None
    files_changed: list[str] = field(default_factory=list)
    discovery_method: str = "unspecified"
    source_url: str | None = None
    notes: str = ""

    @property
    def usable(self) -> bool:
        """실험 입력으로 쓸 수 있는가. 부모 커밋이 없으면 쓸 수 없다."""
        return bool(self.fix_commit and self.parent_commit)


def git(repo: Path, *args: str) -> str:
    """리포지토리에서 git 명령을 돌리고 stdout을 돌려준다."""
    out = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True, text=True, check=False,
    )
    if out.returncode != 0:
        log.debug("git %s failed: %s", " ".join(args), out.stderr.strip())
        return ""
    return out.stdout.strip()


def fetch_nvd(keyword: str = "bitcoin core", api_key: str | None = None) -> list[dict]:
    """NVD에서 Bitcoin Core 관련 CVE를 받아온다."""
    headers = {"apiKey": api_key} if api_key else {}
    params = {"keywordSearch": keyword, "resultsPerPage": 200}
    try:
        r = requests.get(NVD_API, params=params, headers=headers, timeout=60)
        r.raise_for_status()
    except requests.RequestException as exc:
        log.error("NVD 조회 실패: %s", exc)
        return []
    return r.json().get("vulnerabilities", [])


def parse_nvd(items: list[dict]) -> list[Advisory]:
    """NVD 응답을 Advisory로 옮긴다."""
    out: list[Advisory] = []
    for item in items:
        cve = item.get("cve", {})
        cid = cve.get("id")
        if not cid:
            continue
        descs = [d["value"] for d in cve.get("descriptions", [])
                 if d.get("lang") == "en"]
        desc = descs[0] if descs else ""
        sev = None
        metrics = cve.get("metrics", {})
        for key in ("cvssMetricV31", "cvssMetricV30", "cvssMetricV2"):
            if metrics.get(key):
                sev = metrics[key][0].get("cvssData", {}).get("baseSeverity")
                break
        out.append(Advisory(
            cve_id=cid,
            title=desc[:200],
            disclosure_date=(cve.get("published") or "")[:10] or None,
            severity=sev,
            vuln_class=classify(desc),
            source_url=f"https://nvd.nist.gov/vuln/detail/{cid}",
        ))
    return out


def classify(text: str) -> str:
    """설명 문구로 취약점 종류를 1차 분류한다. 사람이 반드시 재확인할 것."""
    t = text.lower()
    if "consensus" in t or "fork" in t:
        return "consensus"
    if "memory" in t and ("exhaust" in t or "leak" in t):
        return "memory-exhaustion"
    if "crash" in t and "remote" in t:
        return "remote-crash"
    if "leak" in t:
        return "resource-leak"
    if "denial" in t or "dos" in t or "stall" in t or "hang" in t:
        return "denial-of-service"
    return "other"


def find_fix_commit(repo: Path, adv: Advisory) -> None:
    """권고에 대응하는 픽스 커밋을 git 로그에서 찾는다.

    CVE 번호로 먼저 찾고, 없으면 제목 핵심어로 찾는다.
    후보가 여러 개면 비워 두고 사람이 고르게 한다. 잘못 고른 커밋은
    코퍼스 전체를 오염시키므로 추측하지 않는다.
    """
    needles: list[str] = []
    if adv.cve_id:
        needles.append(adv.cve_id)

    hits: list[str] = []
    for needle in needles:
        raw = git(repo, "log", "--all", "--format=%H", f"--grep={needle}",
                  "--regexp-ignore-case")
        hits += [h for h in raw.splitlines() if h]

    hits = list(dict.fromkeys(hits))
    if len(hits) != 1:
        adv.notes = (f"{len(hits)} candidate commits; resolve by hand"
                     if hits else "no commit matched; resolve by hand")
        return

    sha = hits[0]
    adv.fix_commit = sha
    adv.parent_commit = git(repo, "rev-parse", f"{sha}^") or None
    adv.fix_date = git(repo, "show", "-s", "--format=%as", sha) or None
    files = git(repo, "show", "--name-only", "--format=", sha)
    adv.files_changed = [f for f in files.splitlines() if f.strip()]


def scan_security_commits(repo: Path, since: str) -> list[dict]:
    """권고문에 없는 보안 수정 후보를 커밋 메시지에서 찾아낸다.

    Bitcoin Core의 공개 권고는 수가 적다. 4.6절에서 표본 부족이
    문제가 되면 여기서 나온 후보를 사람이 심사해 보강한다.
    """
    raw = git(repo, "log", "--all", f"--since={since}",
              "--format=%H%x1f%as%x1f%s")
    out = []
    for line in raw.splitlines():
        parts = line.split("\x1f")
        if len(parts) != 3:
            continue
        sha, date, subject = parts
        if SECURITY_HINTS.search(subject):
            out.append({"commit": sha, "date": date, "subject": subject})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, default=Path("data/bitcoin"),
                    help="bitcoin/bitcoin 클론 경로")
    ap.add_argument("--out", type=Path, default=Path("data/advisories.json"))
    ap.add_argument("--since", default="2015-01-01",
                    help="커밋 스캔 시작일")
    ap.add_argument("--nvd-key", default=None, help="NVD API 키 (선택)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(message)s",
    )

    if not (args.repo / ".git").is_dir():
        log.error("git 리포지토리가 없습니다: %s", args.repo)
        log.error("먼저: git clone https://github.com/bitcoin/bitcoin %s",
                  args.repo)
        return 1

    log.info("NVD 조회 중")
    advisories = parse_nvd(fetch_nvd(api_key=args.nvd_key))
    log.info("CVE %d건", len(advisories))

    log.info("픽스 커밋 매핑 중")
    for adv in advisories:
        find_fix_commit(args.repo, adv)

    usable = [a for a in advisories if a.usable]
    unresolved = [a for a in advisories if not a.usable]

    candidates = scan_security_commits(args.repo, args.since)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "advisories": [asdict(a) for a in advisories],
        "commit_candidates": candidates,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    print()
    print(f"  CVE 수집          {len(advisories)}")
    print(f"  커밋 매핑 성공    {len(usable)}")
    print(f"  수작업 필요       {len(unresolved)}")
    print(f"  추가 후보 커밋    {len(candidates)}")
    print(f"  저장              {args.out}")
    print()
    if len(usable) < 40:
        print("  표본이 40건 미만입니다. 논문 4.6절대로 Lightning과")
        print("  지갑 라이브러리로 코퍼스를 넓힐지 먼저 결정하세요.")
        print()
    if unresolved:
        print("  수작업으로 해소할 항목:")
        for a in unresolved[:15]:
            print(f"    {a.cve_id or '(no CVE)':20s} {a.notes}")
        if len(unresolved) > 15:
            print(f"    ... 외 {len(unresolved) - 15}건")

    return 0


if __name__ == "__main__":
    sys.exit(main())
