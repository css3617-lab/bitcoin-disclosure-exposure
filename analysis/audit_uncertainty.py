#!/usr/bin/env python3
"""검증비용 모수의 민감도와, 측정 불확실성의 전파.

5.7 절의 결론은 세 모수(tau_base, rho, tau_scan)와 두 측정값
(탐지율, 오탐률)에 걸려 있다. 앞의 셋에는 근거가 없었고 뒤의 둘에는
넓은 구간이 붙어 있는데 어느 쪽도 전파하지 않았다. 여기서 둘 다 한다.
"""
import json
import collections
import numpy as np
from verification import (E, NOM, precision_at, N_FILES, N_DEFECT_FILES,
                          PREV_DEPLOY)

U = "/mnt/user-data/uploads/Open-Source LLM/data"
RANGE = dict(tau_base=(15.0, 120.0), rho=(1.0, 20.0), tau_scan=(0.2, 5.0))
NOMV = dict(tau_base=45.0, rho=4.0, tau_scan=1.0)


def tau_patch(prec, rec, tau_base, rho, tau_scan):
    if prec <= 0:
        return np.inf
    hit = tau_scan + (1.0 / prec) / rho
    return rec * hit + (1.0 - rec) * (hit + tau_base)


def net(prec, rec, tau_base, rho, tau_scan, td=0.0):
    return E(tau_base, td) - E(tau_patch(prec, rec, tau_base, rho, tau_scan), td)


def gap_vs_random(rec, fpr, q, tb, rh, ts):
    """20B 순이익 - 같은 표시 비율 무작위 태거의 순이익."""
    nb = net(precision_at(rec, fpr, q), rec, tb, rh, ts)
    flag = rec * q + fpr * (1 - q)
    nr = net(precision_at(flag, flag, q), flag, tb, rh, ts)
    return nb - nr, nb, nr


def load_groups(path, lab):
    """권고별 판정 묶음. 군집 부트스트랩용."""
    E_ = {e["id"]: e for e in json.load(open(f"{U}/entries.json", encoding="utf-8"))}
    g = collections.defaultdict(list)
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        e = E_.get(r.get("entry_id") or r.get("id"), {})
        if e.get("label") != lab:
            continue
        v = [x.get("verdict") for x in r.get("runs", [])
             if not x.get("truncated") and x.get("verdict")]
        if v:
            g[e["cve_id"]].append(
                collections.Counter(v).most_common(1)[0][0] == "VULNERABLE")
    return g


if __name__ == "__main__":
    out = {}
    arm = f"{U}/raw/ollama20b_files.jsonl"
    print("=" * 74)
    print("1. 검증비용 모수에 대한 민감도 (20B, 유병률 0.084)")
    print(f"{'모수':>10} {'범위':>16} {'순이익 범위':>22} {'무작위 대비 격차':>20}")
    print("-" * 74)
    sens = []
    for k, (lo, hi) in RANGE.items():
        gs, ns = [], []
        for v in np.linspace(lo, hi, 11):
            p = dict(NOMV); p[k] = v
            g, nb, nr = gap_vs_random(0.375, 0.390, PREV_DEPLOY,
                                      p["tau_base"], p["rho"], p["tau_scan"])
            gs.append(g); ns.append(nb)
        flip = "부호 뒤집힘" if min(gs) * max(gs) < 0 else "부호 유지"
        print(f"{k:>10} {f'{lo:g} – {hi:g}':>16} "
              f"{f'{min(ns):+.1f} – {max(ns):+.1f}':>22} "
              f"{f'{min(gs):+.2f} – {max(gs):+.2f}':>16}  {flip}")
        sens.append(dict(param=k, lo=lo, hi=hi, net_min=min(ns),
                         net_max=max(ns), gap_min=min(gs), gap_max=max(gs),
                         sign_stable=bool(min(gs) * max(gs) > 0)))
    out["cost_sensitivity"] = sens

    print("=" * 74)
    print("2. 측정 불확실성 전파 (권고 단위 군집 부트스트랩 4000회)")
    print("-" * 74)
    gp = load_groups(arm, "vulnerable")
    gn = load_groups(arm, "clean")
    rng = np.random.default_rng(20261231)
    kp, kn = list(gp), list(gn)
    gaps, recs, fprs = [], [], []
    for _ in range(4000):
        a = [x for j in rng.choice(len(kp), len(kp), replace=True)
             for x in gp[kp[j]]]
        b = [x for j in rng.choice(len(kn), len(kn), replace=True)
             for x in gn[kn[j]]]
        if not a or not b:
            continue
        rec, fpr = float(np.mean(a)), float(np.mean(b))
        recs.append(rec); fprs.append(fpr)
        gaps.append(gap_vs_random(rec, fpr, PREV_DEPLOY, NOMV["tau_base"], NOMV["rho"], NOMV["tau_scan"])[0])
    gaps = np.array(gaps)
    lo, hi = np.percentile(gaps, [2.5, 97.5])
    pneg = float((gaps < 0).mean())
    print(f"  탐지율 {np.mean(recs):.3f} [{np.percentile(recs,2.5):.3f}, "
          f"{np.percentile(recs,97.5):.3f}]")
    print(f"  오탐률 {np.mean(fprs):.3f} [{np.percentile(fprs,2.5):.3f}, "
          f"{np.percentile(fprs,97.5):.3f}]")
    print(f"  무작위 대비 격차 {gaps.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] 노드-일")
    print(f"  격차가 음수일 확률 {pneg:.3f}")
    out["propagation"] = dict(n=len(gaps), gap_mean=float(gaps.mean()),
                              gap_lo=float(lo), gap_hi=float(hi),
                              p_negative=pneg)
    json.dump(out, open("audit_uncertainty_results.json", "w"), indent=1)
