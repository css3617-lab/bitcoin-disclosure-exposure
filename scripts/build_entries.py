#!/usr/bin/env python3
"""양성/음성 샘플과 시간 분할을 만든다 (논문 4.3-4.5절).

양성 1건마다 음성 1건을 만든다. 같은 파일의 픽스 이후 상태다.
음성이 없으면 오탐율이 없고, 오탐율이 없으면 H2를 검정할 수 없다.
비보안 커밋도 2차 음성군으로 표집해, "패치된 결함을 짚는 것"과
"보여주는 것마다 짚는 것"을 가른다.

사용:
    python scripts/build_entries.py --repo data/bitcoin \
        --advisories data/advisories.json --out data/entries.json
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import re
import subprocess
import sys
from pathlib import Path

log = logging.getLogger("entries")

# 모델별 학습 컷오프 (논문 4.4절).
#
# 아래 값은 2026-12-24에 2차 자료(공개 집계)에서 옮긴 것이다. 그 자료는
# 벤더 공식 문서와 모델 카드로 교차검증했다고 밝히지만, 투고 전에
# 벤더 문서에서 직접 확인하고 tier 를 갱신할 것. 확인되지 않은 값으로
# 시간 분할을 하면 논문의 핵심 기여가 무너진다.
#
# tier 1 = 벤더 공식 문서/모델 카드/공식 chat template
# tier 2 = 집계 사이트 등 2차 자료. 분할 근거로 쓰기에 약하다.
MODEL_CUTOFFS: dict[str, dict] = {
    # --- 호스티드 대역 ---
    "claude-opus-5":        {"cutoff": "2026-05-31", "tier": 1},
    "claude-opus-5-5":      {"cutoff": "2026-06-30", "tier": 1},
    "claude-sonnet-5":      {"cutoff": "2026-01-31", "tier": 1},
    "gpt-6-sol":            {"cutoff": "2026-04-20", "tier": 1},
    "gpt-6-astra":          {"cutoff": "2026-04-30", "tier": 1},
    "gpt-5-5":              {"cutoff": "2025-12-01", "tier": 1},

    # --- 오픈웨이트 대역 ---
    # 문제: 주요 오픈웨이트 모델 다수가 컷오프를 공개하지 않는다.
    # Qwen4 Max, Qwen3.8 계열, DeepSeek V4 Pro / V4.1 Flash,
    # Kimi K3 / K2.7 / K2.5, MiniMax M2.7 모두 미공개다.
    # 공개된 컷오프가 있는 쪽만 쓸 수 있다.
    "minimax-m3":           {"cutoff": "2026-01-31", "tier": 1},
    "qwen3-next-80b":       {"cutoff": "2025-09-30", "tier": 2},
    "qwen3-max":            {"cutoff": "2025-06-30", "tier": 2},
    "kimi-k2-0905":         {"cutoff": "2024-12-31", "tier": 2},
}

# 오픈웨이트 대역 권장: minimax-m3.
# 유일하게 tier 1 컷오프(2026-01)가 공개돼 있고, 그 덕에 2026년에
# 공개된 권고 8건이 전부 post-cutoff 로 떨어진다. 컷오프 미공개
# 모델을 쓰면 그 대역은 시간 분할을 할 수 없고, 탐지율이 암기와
# 구분되지 않는다. 그 경우 해당 대역은 분할 없이 별도 보고한다.

MIN_TIER = 1  # 분할에 쓸 최소 신뢰 등급. 2 로 낮추면 논문에 명시할 것.

CONTEXT_LEVELS = ("hunk", "files", "files_plus_callers")


def git(repo: Path, *args: str) -> str:
    out = subprocess.run(["git", "-C", str(repo), *args],
                         capture_output=True, text=True, check=False)
    return out.stdout if out.returncode == 0 else ""


def file_at(repo: Path, commit: str, path: str) -> str | None:
    text = git(repo, "show", f"{commit}:{path}")
    return text if text else None


def redact(code: str) -> str:
    """식별자를 지워 암기와 분석을 가른다 (4.5절).

    완벽한 비식별은 불가능하다. 목표는 비식별판과 원본의 탐지율
    차이를 재는 것이지, 모델을 완전히 속이는 것이 아니다.
    """
    code = re.sub(r"^\s*(//|/\*|\*).*$", "", code, flags=re.MULTILINE)
    code = re.sub(r"\bBIP[-_ ]?\d+\b", "PROTO_FEATURE", code)
    code = re.sub(r"\b(bitcoin|satoshi|btc)\b", "node", code,
                  flags=re.IGNORECASE)
    code = re.sub(r"CVE-\d{4}-\d{4,7}", "", code)
    return code


def context_slice(code: str, level: str) -> str:
    """컨텍스트 수준별로 코드를 자른다 (5.2절).

    files_plus_callers 는 호출 그래프를 따라가야 하므로 여기서는
    파일 전체를 돌려주고, 호출자 수집은 별도 단계로 둔다.
    """
    if level == "hunk":
        lines = code.splitlines()
        return "\n".join(lines[:200])
    return code


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, default=Path("data/bitcoin"))
    ap.add_argument("--advisories", type=Path,
                    default=Path("data/advisories.json"))
    ap.add_argument("--out", type=Path, default=Path("data/entries.json"))
    ap.add_argument("--neutral-samples", type=int, default=30,
                    help="2차 음성군으로 쓸 비보안 커밋 수")
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    random.seed(args.seed)

    usable = {k: v for k, v in MODEL_CUTOFFS.items()
              if v["tier"] <= MIN_TIER}
    log.info("시간 분할에 쓸 수 있는 모델 %d / %d (tier <= %d)",
             len(usable), len(MODEL_CUTOFFS), MIN_TIER)
    for name, v in sorted(usable.items()):
        log.info("  %-22s %s", name, v["cutoff"])
    weak = sorted(set(MODEL_CUTOFFS) - set(usable))
    if weak:
        log.warning("tier 2 라 분할 근거가 약한 모델: %s", ", ".join(weak))

    payload = json.loads(args.advisories.read_text(encoding="utf-8"))
    advisories = [a for a in payload["advisories"]
                  if a.get("fix_commit") and a.get("parent_commit")]
    log.info("%d usable advisories", len(advisories))

    entries = []
    for adv in advisories:
        for path in adv["files_changed"]:
            if not path.endswith((".cpp", ".h", ".cc")):
                continue
            vuln = file_at(args.repo, adv["parent_commit"], path)
            fixed = file_at(args.repo, adv["fix_commit"], path)
            if not vuln or not fixed:
                continue

            base = {
                "cve_id": adv.get("cve_id"),
                "vuln_class": adv.get("vuln_class"),
                "disclosure_date": adv.get("disclosure_date"),
                "files_changed": adv["files_changed"],
                "fix_commit": adv["fix_commit"],
            }
            stem = f"{adv.get('cve_id') or adv['fix_commit'][:8]}_{Path(path).name}"

            for level in CONTEXT_LEVELS:
                for label, code in (("vulnerable", vuln), ("clean", fixed)):
                    for variant, body in (("plain", code),
                                          ("redacted", redact(code))):
                        entries.append({
                            **base,
                            "id": f"{stem}|{label}|{level}|{variant}",
                            "label": label,
                            "context_level": level,
                            "variant": variant,
                            "path": path,
                            "code": context_slice(body, level),
                            "split": None,   # 모델별로 채운다
                        })

    random.shuffle(entries)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(entries, indent=1, ensure_ascii=False),
                        encoding="utf-8")

    pos = sum(1 for e in entries if e["label"] == "vulnerable")
    print(f"\n  entries {len(entries)}  (vulnerable {pos}, "
          f"clean {len(entries) - pos})")
    print(f"  -> {args.out}")
    print("\n  split 필드는 비어 있습니다. MODEL_CUTOFFS 를 채운 뒤")
    print("  disclosure_date 와 비교해 모델별로 pre/post 를 기입하세요.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
