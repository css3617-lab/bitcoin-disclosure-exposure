#!/usr/bin/env python3
"""매니페스트의 SHA-256 과 재구성한 코퍼스를 대조한다.

재구성이 원본과 한 바이트라도 다르면 여기서 드러난다. 논문의 수치는
이 해시가 전부 일치하는 코퍼스에서 나온 것이다.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=Path("data/corpus_manifest.csv"))
    ap.add_argument("--entries", type=Path, default=Path("data/entries.json"))
    args = ap.parse_args()

    want = {r["id"]: r["code_sha256"] for r in
            csv.DictReader(args.manifest.open(encoding="utf-8"))}
    got = {e["id"]: hashlib.sha256((e.get("code") or "").encode()).hexdigest()
           for e in json.loads(args.entries.read_text(encoding="utf-8"))}

    missing = sorted(set(want) - set(got))
    extra = sorted(set(got) - set(want))
    differ = sorted(k for k in want.keys() & got.keys() if want[k] != got[k])

    for label, items in (("없음", missing), ("매니페스트에 없는 항목", extra),
                         ("내용 불일치", differ)):
        for k in items[:10]:
            print(f"{label}: {k}")
        if len(items) > 10:
            print(f"{label}: 외 {len(items) - 10}건")

    ok = not (missing or extra or differ)
    print(f"{len(want)}건 중 {len(want) - len(missing) - len(differ)}건 일치")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
