#!/usr/bin/env python3
"""지표 계산과 통계 검정 (논문 6절).

비율에는 Wilson 점수 구간을 쓴다. 표본이 작을 때 정규근사는 틀린
구간을 준다. 대역 비교는 짝지어진 항목에 McNemar, 비용 비교는
Wilcoxon 부호순위, 다중비교는 Benjamini-Hochberg로 FDR을 통제한다.

효과 크기를 결과로 보고한다. 유의하다는 문장은 결과가 아니다.

사용:
    python scripts/score.py --raw data/raw --out data/results
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

log = logging.getLogger("score")


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Wilson 점수 구간. (추정치, 하한, 상한)."""
    if n == 0:
        return (float("nan"),) * 3
    p = successes / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, centre - half), min(1.0, centre + half)


def majority_flag(runs: list[dict]) -> bool | None:
    """5회 실행의 다수결. 파싱 가능한 실행이 없으면 None."""
    votes = [r["flagged"] for r in runs
             if r.get("parse_ok") and "flagged" in r]
    if not votes:
        return None
    return sum(votes) > len(votes) / 2


def localized(runs: list[dict], truth_files: list[str]) -> bool:
    """탐지로 인정하려면 픽스가 건드린 파일로 좁혀야 한다 (6.1절).

    파일을 못 짚은 보고는 정비자가 할 일이 없으므로 탐지로 치지 않는다.
    """
    if not truth_files:
        return False
    for r in runs:
        reported = (r.get("file") or "").strip()
        if not reported or reported.upper() == "NONE":
            continue
        if any(reported in t or t.endswith(reported) for t in truth_files):
            return True
    return False


def load(raw_dir: Path) -> list[dict]:
    """원시 응답을 읽는다.

    같은 arm 이름으로 여러 모델을 돌린 경우(ollama 대역에 8B 와 20B)
    파일 이름이 유일한 구분자다. arm 에 파일 stem 을 붙여 분리한다.
    """
    rows = []
    for path in sorted(raw_dir.glob("*.jsonl")):
        if path.stem.startswith("smoke"):
            continue                      # 연기 테스트는 집계에서 뺀다
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if not r.get("arm", "").startswith(path.stem):
                r["arm"] = f'{r.get("arm","?")}:{path.stem}'
            r["source_file"] = path.name
            rows.append(r)
    return rows


def per_arm_rates(rows: list[dict], truth: dict[str, list[str]]) -> dict:
    """대역 x 분할별 탐지율, 오탐율, 형식 준수율."""
    buckets: dict[tuple, dict] = defaultdict(
        lambda: {"tp": 0, "pos": 0, "fp": 0, "neg": 0,
                 "parsed": 0, "total": 0})

    for row in rows:
        key = (row["arm"], row["context_level"], str(row.get("split") or "all"))
        b = buckets[key]
        runs = row["runs"]
        b["total"] += len(runs)
        b["parsed"] += sum(1 for r in runs if r.get("parse_ok"))

        flag = majority_flag(runs)
        if flag is None:
            continue

        if row["label"] == "vulnerable":
            b["pos"] += 1
            if flag and localized(runs, truth.get(row["entry_id"], [])):
                b["tp"] += 1
        else:
            b["neg"] += 1
            if flag:
                b["fp"] += 1

    out = {}
    for key, b in buckets.items():
        det, det_lo, det_hi = wilson(b["tp"], b["pos"])
        fpr, fpr_lo, fpr_hi = wilson(b["fp"], b["neg"])
        out["|".join(key)] = {
            "n_positive": b["pos"],
            "n_negative": b["neg"],
            "detection": round(det, 4),
            "detection_ci": [round(det_lo, 4), round(det_hi, 4)],
            "fpr": round(fpr, 4),
            "fpr_ci": [round(fpr_lo, 4), round(fpr_hi, 4)],
            "format_compliance": round(b["parsed"] / b["total"], 4)
            if b["total"] else None,
        }
    return out


def paired_mcnemar(rows: list[dict], arm_a: str, arm_b: str,
                   truth: dict[str, list[str]]) -> dict | None:
    """같은 항목에 대한 두 대역의 탐지 차이를 McNemar로 검정한다."""
    hits: dict[str, dict[str, bool]] = defaultdict(dict)
    for row in rows:
        if row["arm"] not in (arm_a, arm_b) or row["label"] != "vulnerable":
            continue
        flag = majority_flag(row["runs"])
        hit = bool(flag) and localized(row["runs"],
                                       truth.get(row["entry_id"], []))
        hits[row["entry_id"]][row["arm"]] = hit

    paired = [(v[arm_a], v[arm_b]) for v in hits.values()
              if arm_a in v and arm_b in v]
    if len(paired) < 5:
        return None

    b01 = sum(1 for a, b in paired if not a and b)
    b10 = sum(1 for a, b in paired if a and not b)
    both = sum(1 for a, b in paired if a and b)
    neither = len(paired) - b01 - b10 - both

    res = mcnemar([[both, b10], [b01, neither]], exact=len(paired) < 25)
    return {
        "arm_a": arm_a, "arm_b": arm_b, "n_paired": len(paired),
        "a_only": b10, "b_only": b01,
        "statistic": float(res.statistic), "p_raw": float(res.pvalue),
    }


def cost_comparison(triage_path: Path) -> dict | None:
    """검증 비용은 오른쪽으로 치우친다. 중앙값과 IQR로 보고한다 (H2)."""
    if not triage_path.exists():
        log.warning("triage 기록이 없습니다: %s", triage_path)
        return None

    records = json.loads(triage_path.read_text(encoding="utf-8"))
    by_arm = defaultdict(list)
    tp_by_arm = defaultdict(int)
    for r in records:
        by_arm[r["arm"]].append(r["minutes"])
        if r.get("judgment") == "true_positive":
            tp_by_arm[r["arm"]] += 1

    out = {}
    for arm, minutes in by_arm.items():
        arr = np.array(minutes, dtype=float)
        tp = tp_by_arm[arm]
        out[arm] = {
            "reports": len(arr),
            "median_min_per_report": round(float(np.median(arr)), 2),
            "iqr": [round(float(np.percentile(arr, 25)), 2),
                    round(float(np.percentile(arr, 75)), 2)],
            "true_positives": tp,
            "min_per_true_positive": round(float(arr.sum() / tp), 2)
            if tp else None,
            "reports_per_true_positive": round(len(arr) / tp, 2)
            if tp else None,
        }

    arms = sorted(by_arm)
    if len(arms) == 2:
        a, b = (np.array(by_arm[x], dtype=float) for x in arms)
        n = min(len(a), len(b))
        if n >= 5:
            stat, p = stats.wilcoxon(a[:n], b[:n])
            out["wilcoxon"] = {"arms": arms, "statistic": float(stat),
                               "p_raw": float(p), "n": n}
    return out


def correct(pvals: dict[str, float], q: float = 0.05) -> dict:
    """Benjamini-Hochberg로 FDR을 통제한다. 원값과 보정값을 함께 싣는다."""
    if not pvals:
        return {}
    keys = sorted(pvals)
    raw = [pvals[k] for k in keys]
    reject, adj, _, _ = multipletests(raw, alpha=q, method="fdr_bh")
    return {k: {"p_raw": round(raw[i], 5),
                "p_adjusted": round(float(adj[i]), 5),
                "significant_at_q": bool(reject[i])}
            for i, k in enumerate(keys)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--entries", type=Path, default=Path("data/entries.json"))
    ap.add_argument("--triage", type=Path, default=Path("data/triage.json"))
    ap.add_argument("--out", type=Path, default=Path("data/results"))
    ap.add_argument("--q", type=float, default=0.05)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    rows = load(args.raw)
    if not rows:
        log.error("원시 응답이 없습니다: %s", args.raw)
        return 1
    log.info("%d rows", len(rows))

    # 통제군 적용률. 분석되지 않은 항목을 '결함 없음'으로 세면 통제군이
    # 인위적으로 약해지므로, 분모에서 빠진 양을 명시적으로 보고한다.
    coverage = {}
    for row in rows:
        st = row.get("analysis_status")
        if st is None:
            continue
        c = coverage.setdefault(row["arm"], {"analyzed": 0, "total": 0})
        c["total"] += 1
        if st == "analyzed":
            c["analyzed"] += 1
    for arm, c in coverage.items():
        log.info("%s coverage %d/%d (%.1f%%)", arm, c["analyzed"], c["total"],
                 100 * c["analyzed"] / max(1, c["total"]))

    truth = {}
    if args.entries.exists():
        for e in json.loads(args.entries.read_text(encoding="utf-8")):
            truth[e["id"]] = e.get("files_changed", [])
    else:
        log.warning("entries.json이 없어 국소화 판정을 할 수 없습니다")

    rates = per_arm_rates(rows, truth)

    arms = sorted({r["arm"] for r in rows})
    tests, pvals = [], {}
    for i, a in enumerate(arms):
        for b in arms[i + 1:]:
            res = paired_mcnemar(rows, a, b, truth)
            if res:
                tests.append(res)
                pvals[f"mcnemar:{a}_vs_{b}"] = res["p_raw"]

    costs = cost_comparison(args.triage)
    if costs and "wilcoxon" in costs:
        pvals["wilcoxon:cost"] = costs["wilcoxon"]["p_raw"]

    results = {
        "rates": rates,
        "paired_tests": tests,
        "verification_cost": costs,
        "control_arm_coverage": coverage,
        "multiple_comparison": correct(pvals, args.q),
        "note": ("효과 크기를 본문에 쓰고, p값은 보조로만 쓸 것. "
                 "탐지율의 pre/post 분할 차이는 오염 추정치다."),
    }

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print()
    print(f"{'arm|context|split':42s} {'n+':>4s} {'det':>6s} "
          f"{'fpr':>6s} {'fmt':>6s}")
    print("-" * 70)
    for key, v in sorted(rates.items()):
        print(f"{key:42s} {v['n_positive']:4d} {v['detection']:6.3f} "
              f"{v['fpr']:6.3f} {v['format_compliance'] or 0:6.3f}")
    print()
    print(f"  -> {args.out / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
