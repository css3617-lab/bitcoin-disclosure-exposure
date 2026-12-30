#!/usr/bin/env python3
"""군집 보정 분석.

문제. 양성 항목 110개가 권고 12건에서 나왔고 분포가 [56,14,8,8,4,4,4,4,2,2,2,2]
로 심하게 치우쳐 있다. 같은 권고에서 나온 파일들은 독립이 아니다. 항목을
독립 관측으로 세면 신뢰구간이 실제보다 좁아진다.

두 가지로 처리한다.
  1) 권고 단위 집계 — 한 권고의 파일 중 하나라도 맞히면 그 권고를 맞힌 것으로
     본다. 독립 단위 12개. 가장 보수적이다.
  2) 군집 부트스트랩 — 권고를 통째로 복원추출해 항목 단위 비율의 구간을
     다시 구한다. 항목 수준 정보를 살리면서 군집을 반영한다.

사용: python analysis/cluster.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from statsmodels.stats.proportion import proportion_confint as wilson

RAW = Path("data/raw")
ARMS = {"llama3.1:8b": "ollama_files.jsonl",
        "gpt-oss:20b": "ollama20b_files.jsonl"}

def adv_of(entry_id: str) -> str:
    """항목 id 에서 권고 식별자를 꺼낸다."""
    return entry_id.split("|")[0]

def majority(runs) -> bool | None:
    v = [r["flagged"] for r in runs if r.get("parse_ok")]
    return (sum(v) > len(v) / 2) if v else None

def localized(runs, truth) -> bool:
    for r in runs:
        f = (r.get("file") or "").strip()
        if f and f.upper() != "NONE" and any(f in t or t.endswith(f) for t in truth):
            return True
    return False

def collect(path: Path, entries: dict):
    """항목 단위 결과를 권고별로 묶어 돌려준다."""
    pos, neg = {}, {}          # adv -> list[bool]
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        m = majority(r["runs"])
        if m is None:
            continue
        a = adv_of(r["entry_id"])
        truth = entries.get(r["entry_id"], {}).get("files_changed", [])
        if r["label"] == "vulnerable":
            pos.setdefault(a, []).append(bool(m) and localized(r["runs"], truth))
        else:
            neg.setdefault(a, []).append(bool(m))
    return pos, neg

def cluster_bootstrap(groups: dict, reps: int = 20000, seed: int = 20261230):
    """권고를 통째로 복원추출해 비율의 구간을 구한다."""
    rng = np.random.default_rng(seed)
    keys = list(groups)
    if not keys:
        return (float("nan"),) * 3
    flat = [x for k in keys for x in groups[k]]
    point = float(np.mean(flat))
    draws = np.empty(reps)
    for i in range(reps):
        pick = rng.choice(len(keys), size=len(keys), replace=True)
        vals = [x for j in pick for x in groups[keys[j]]]
        draws[i] = np.mean(vals) if vals else np.nan
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return point, float(lo), float(hi)

def main() -> int:
    entries = {e["id"]: e for e in json.loads(
        Path("data/entries.json").read_text(encoding="utf-8"))}

    for name, fn in ARMS.items():
        path = RAW / fn
        if not path.exists():
            print(f"\n{name}: {fn} 없음 — 건너뜀")
            continue
        pos, neg = collect(path, entries)
        n_items_p = sum(len(v) for v in pos.values())
        n_items_n = sum(len(v) for v in neg.values())

        print("\n" + "=" * 68)
        print(f"{name}")
        print("=" * 68)
        print(f"  양성 항목 {n_items_p} / 권고 {len(pos)}   "
              f"음성 항목 {n_items_n} / 권고 {len(neg)}")

        # 1) 항목 단위 (군집 무시) — 비교용으로만 보여준다
        tp = sum(sum(v) for v in pos.values())
        fp = sum(sum(v) for v in neg.values())
        if n_items_p:
            d = tp / n_items_p
            dl, dh = wilson(tp, n_items_p, method="wilson")
            print(f"  [항목단위, 군집무시]  탐지 {d:.3f} [{dl:.3f}, {dh:.3f}]  "
                  f"<- 구간이 좁다. 쓰지 말 것")

        # 2) 권고 단위 — 하나라도 맞히면 성공
        adv_hit = [any(v) for v in pos.values()]
        adv_fp  = [any(v) for v in neg.values()]
        if adv_hit:
            k = sum(adv_hit); n = len(adv_hit)
            lo, hi = wilson(k, n, method="wilson")
            print(f"  [권고단위]            탐지 {k}/{n} = {k/n:.3f} "
                  f"[{lo:.3f}, {hi:.3f}]")
        if adv_fp:
            k = sum(adv_fp); n = len(adv_fp)
            lo, hi = wilson(k, n, method="wilson")
            print(f"  [권고단위]            오탐 {k}/{n} = {k/n:.3f} "
                  f"[{lo:.3f}, {hi:.3f}]")

        # 3) 군집 부트스트랩
        p, lo, hi = cluster_bootstrap(pos)
        print(f"  [군집 부트스트랩]     탐지 {p:.3f} [{lo:.3f}, {hi:.3f}]")
        p, lo, hi = cluster_bootstrap(neg)
        print(f"  [군집 부트스트랩]     오탐 {p:.3f} [{lo:.3f}, {hi:.3f}]")

        # 군집 크기 분포
        sizes = sorted((len(v) for v in pos.values()), reverse=True)
        print(f"  권고당 양성 항목수: {sizes}")
        if sizes and sizes[0] / max(1, n_items_p) > 0.3:
            print(f"  경고: 한 권고가 양성의 {sizes[0]/n_items_p:.0%}를 차지한다.")

    print("\n" + "=" * 68)
    print("해석")
    print("=" * 68)
    print("  권고 단위 구간이 참값에 가깝다. 항목 단위 구간은 같은 권고에서")
    print("  나온 파일을 독립으로 세어 과신한 결과다. 논문에는 권고 단위와")
    print("  군집 부트스트랩을 싣고, 항목 단위는 싣지 않는다.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
