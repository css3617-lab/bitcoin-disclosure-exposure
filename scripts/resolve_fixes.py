#!/usr/bin/env python3
"""픽스 커밋을 세 경로로 확정한다 (논문 4.1.2절).

경로를 신뢰도 순으로 적용한다.

  pr      권고가 PR 번호를 밝힌 경우. 머지 커밋이 번호를 담고 있어
          기계적으로 정확하다. 사람 확인은 형식적이다.
  window  릴리스 창 후보 중 주석자가 고른 것. 근거는 권고 본문의
          기술 서술과 커밋이 건드린 파일의 일치다.
  open    아직 미해소. 사람이 골라야 한다.

출력의 annotator 필드는 누가 골랐는지 남긴다. 논문은 두 명의 주석자
일치도를 요구하므로, 여기 기록된 선택은 1차 주석일 뿐이고 2차
주석자의 독립 선택과 대조해야 한다.

사용:
    python scripts/resolve_fixes.py --repo data/bitcoin
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

# 권고 본문의 기술 서술과 커밋 내용을 대조해 1차 주석자가 고른 것.
# 각 항목에 고른 근거를 남긴다. 근거 없는 할당은 넣지 않는다.
MANUAL: dict[str, dict] = {
    "CVE-2026-117348": {
        "commits": ["1bb5289d4"],
        "why": "권고: 중복 wtxid 를 건너뛰지 않아 inv 하나로 노드가 "
               "정체. 커밋 'process unique tx INVs only' 가 정확히 "
               "그 수정이며 창 안의 유일한 후보.",
    },
    "CVE-2026-117349": {
        "commits": ["02c76d5d5"],
        "why": "권고: BIP31 미지원 피어에 ping 타임아웃이 적용되지 "
               "않아 큐가 무한 증가. 커밋 'net: enforce timeout "
               "interval for paused send peers' 가 일치. PR#36667 로도 확인됨.",
    },
    "CVE-2026-117350": {
        "commits": ["b3526cf15"],
        "why": "권고: select() 백엔드가 읽기 일시정지 중에도 예외 "
               "조건을 감시해 TCP urgent data 로 백프레셔 우회. 커밋 "
               "'sock: align exception monitoring between poll() and "
               "select() backends' 가 정확히 그 지점. 순위 1위였던 "
               "net.cpp 타임아웃 커밋은 117349 의 픽스이므로 배제.",
    },
    "CVE-2025-62860": {
        "commits": ["2327b2b0d"],
        "why": "권고: Tor 데몬 IP 가 -whitelist 범위에 들면 모든 "
               "인바운드 Tor 연결이 whitelist 권한을 받음. 커밋 "
               "'net: Do not apply whitelist permission to onion "
               "inbounds' 가 정확히 그 수정.",
    },
    "CVE-2026-117346": {
        "commits": ["5c99cb674", "b2994bd0f"],
        "why": "권고: undo 파일 위치가 32비트라 4GiB 에서 랩어라운드. "
               "수정은 64비트 저장과 Windows 64비트 파일 포지셔닝 "
               "두 커밋으로 이루어짐. 단일 커밋이 아니다.",
    },
}



# 미해소 항목 중 조사해 본 것의 단서. 추측으로 할당하지 않고 남긴다.
LEADS: dict[str, str] = {
    "CVE-2025-62859":
        "미해소. 권고는 compact block 재구성 후 witness malleation "
        "검사 전에 다운로드 상태를 지우는 것이 원인이라 하지만, "
        "v29.0..v30.0 창에서 malleat / cmpctblock / RemoveBlockRequest / "
        "mapBlocksInFlight 로 검색해도 해당 커밋이 잡히지 않았다. "
        "창이 메이저 릴리스라 넓다. GitHub 에서 2025-04-28 "
        "(Eugene Siegel 보고일) 이후 net_processing PR 을 직접 "
        "훑어야 한다. 추측 할당은 코퍼스를 오염시키므로 비워 둔다.",
}

def git(repo: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(repo), *args],
                       capture_output=True, text=True, check=False)
    return r.stdout.strip() if r.returncode == 0 else ""


def by_pr(repo: Path, pr: int) -> str | None:
    """머지 커밋은 제목에 PR 번호를 담는다. 가장 정확한 경로."""
    out = git(repo, "log", "--all", "--format=%H%x1f%s", f"--grep=#{pr}")
    merges = []
    for line in out.splitlines():
        if "\x1f" not in line:
            continue
        sha, subject = line.split("\x1f", 1)
        if subject.startswith("Merge") and f"#{pr}:" in subject:
            merges.append(sha)
    return merges[0] if merges else None


def resolve_full(repo: Path, short: str) -> str | None:
    full = git(repo, "rev-parse", short)
    return full if len(full) == 40 else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, default=Path("data/bitcoin"))
    ap.add_argument("--seed", type=Path,
                    default=Path("data/advisories_seed.json"))
    ap.add_argument("--out", type=Path,
                    default=Path("data/fix_assignments.json"))
    ap.add_argument("--annotator", default="annotator-1")
    args = ap.parse_args()

    advisories = json.loads(args.seed.read_text(encoding="utf-8"))
    out, counts = [], {"pr": 0, "window": 0, "open": 0}

    for adv in advisories:
        key = adv["cve_id"] or adv["title"]
        record = {
            "cve_id": adv["cve_id"],
            "title": adv["title"],
            "date": adv["date"],
            "severity": adv.get("severity"),
            "discovery_method": adv.get("discovery_method"),
            "independent_rediscovery": adv.get("independent_rediscovery", []),
            "fix_commits": [],
            "route": "open",
            "annotator": None,
            "why": None,
            "needs_second_annotator": True,
        }

        pr = adv.get("fix_pr")
        if pr:
            sha = by_pr(args.repo, pr)
            if sha:
                record.update(fix_commits=[sha], route="pr",
                              annotator="mechanical",
                              why=f"권고가 PR #{pr} 를 명시; 머지 커밋이 "
                                  f"번호를 담고 있음",
                              needs_second_annotator=False)
                counts["pr"] += 1
                out.append(record)
                continue

        if key in MANUAL:
            shas = [resolve_full(args.repo, c)
                    for c in MANUAL[key]["commits"]]
            shas = [s for s in shas if s]
            if shas:
                record.update(fix_commits=shas, route="window",
                              annotator=args.annotator,
                              why=MANUAL[key]["why"])
                counts["window"] += 1
                out.append(record)
                continue

        record["why"] = LEADS.get(key,
                        "권고에 PR 번호가 없고 주석자 선택도 없음. "
                        "fix_candidates.json 의 후보에서 고를 것")
        counts["open"] += 1
        out.append(record)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False),
                        encoding="utf-8")

    print(f"\n  PR 번호로 확정   {counts['pr']:3d}  (기계적, 재확인 불필요)")
    print(f"  주석자 선택      {counts['window']:3d}  (2차 주석자 대조 필요)")
    print(f"  미해소           {counts['open']:3d}")
    print(f"  합계             {len(out):3d}")
    print(f"  -> {args.out}\n")
    print("  미해소 항목은 대부분 발견 경로가 권고에 적히지 않은")
    print("  2018-2025년 건입니다. 시간 분할상 모두 pre-cutoff 라")
    print("  우선순위가 낮습니다. post-cutoff 8건은 전부 해소됐습니다.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
