#!/usr/bin/env python3
"""보안 LLM 의 동작점을 노출 모형으로 고른다.

탐지기를 쓰려면 신뢰도 문턱을 정해야 한다. 관행은 F1 을 최대로 하는
점을 쓰는 것이지만, 방어자가 실제로 줄이려는 양은 노출이다. 둘은
같지 않다. 유병률과 검토자 처리량이 들어가기 때문이다.
"""
import json
import numpy as np
from verification import (E, NOM, TAU_BASE, TAU_SCAN, RHO,
                          net_benefit, precision_at, PREV_DEPLOY)

U = "/mnt/user-data/uploads/Open-Source LLM/data"


def load(path):
    """항목별로 (라벨, 취약 판정 신뢰도) 를 모은다.

    5 회 실행의 평균 신뢰도를 점수로 쓴다. 깨끗하다고 본 실행은
    취약 쪽 점수 0 으로 환산한다.
    """
    import json as J
    rows = []
    E_ = {e["id"]: e for e in J.load(open(f"{U}/entries.json", encoding="utf-8"))}
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        r = J.loads(line)
        eid = r.get("entry_id") or r.get("id")
        lab = E_.get(eid, {}).get("label")
        if lab is None:
            continue
        sc = []
        for run in r.get("runs", []):
            if run.get("truncated"):
                continue
            v, c = run.get("verdict"), run.get("confidence")
            if v is None:
                continue
            sc.append(float(c) if (v == "VULNERABLE" and c is not None)
                      else (1.0 if v == "VULNERABLE" else 0.0))
        if sc:
            rows.append((1 if lab == "vulnerable" else 0, float(np.mean(sc))))
    return rows


def roc(rows):
    """문턱을 쓸면서 (문턱, 탐지율, 오탐률) 을 낸다."""
    y = np.array([r[0] for r in rows])
    s = np.array([r[1] for r in rows])
    out = []
    for th in np.unique(np.concatenate([[0.0], s, [1.01]])):
        pred = s >= th
        rec = pred[y == 1].mean() if (y == 1).any() else 0.0
        fpr = pred[y == 0].mean() if (y == 0).any() else 0.0
        out.append((float(th), float(rec), float(fpr)))
    return out


def f1_at(rec, fpr, q):
    pr = precision_at(rec, fpr, q)
    return 0.0 if (pr + rec) == 0 else 2 * pr * rec / (pr + rec)


if __name__ == "__main__":
    rows = load(f"{U}/raw/ollama20b_files.jsonl")
    pos = sum(r[0] for r in rows)
    print(f"gpt-oss:20b  항목 {len(rows)}  양성 {pos}  음성 {len(rows)-pos}")
    pts = roc(rows)
    auc = np.trapezoid(*zip(*sorted([(p[2], p[1]) for p in pts])))
    print(f"AUC = {auc:.3f}   (0.5 는 정보 없음)")
    print("=" * 76)
    print(f"{'유병률':>8} {'F1 최적 문턱':>13} {'노출 최적 문턱':>15} "
          f"{'F1점 순이익':>12} {'노출점 순이익':>13}")
    print("-" * 76)
    res = []
    for q in (0.5, 0.25, 0.084, 0.02, 0.005):
        best_f1 = max(pts, key=lambda p: f1_at(p[1], p[2], q))
        best_ex = max(pts, key=lambda p: net_benefit(
            precision_at(p[1], p[2], q), p[1]) if p[1] > 0 else -1e9)
        nb_f1 = net_benefit(precision_at(best_f1[1], best_f1[2], q), best_f1[1])
        nb_ex = net_benefit(precision_at(best_ex[1], best_ex[2], q), best_ex[1])
        print(f"{q:8.3f} {best_f1[0]:13.2f} {best_ex[0]:15.2f} "
              f"{nb_f1:12.1f} {nb_ex:13.1f}")
        res.append(dict(q=q, th_f1=best_f1[0], th_exposure=best_ex[0],
                        rec_f1=best_f1[1], fpr_f1=best_f1[2],
                        rec_ex=best_ex[1], fpr_ex=best_ex[2],
                        net_f1=nb_f1, net_exposure=nb_ex))
    print("-" * 76)
    print("F1 을 따르면 노출 기준으로 얼마를 잃는가 (노드-일):")
    for r in res:
        print(f"  유병률 {r['q']:.3f}  손실 {r['net_exposure']-r['net_f1']:+.2f}")
    json.dump(dict(auc=float(auc), n=len(rows), n_pos=pos,
                   roc=pts, operating=res),
              open("operating_point_results.json", "w"), indent=1)

    # --- 신호가 있는 탐지기로 일반화 ------------------------------------
    # 측정된 AUC 는 0.503 이라 문턱 최적화가 모서리로 퇴화한다. 장래의
    # 더 나은 탐지기까지 포괄하려면 ROC 를 모수로 두어야 한다. 이항정규
    # ROC 를 d' 로 쓸면 AUC 가 0.5 에서 0.95 까지 변한다.
    from math import erf, sqrt
    Phi = lambda z: 0.5 * (1 + erf(z / sqrt(2)))

    def binormal(dprime, k=400):
        """d' 가 주어진 이항정규 ROC. (문턱, 탐지율, 오탐률)."""
        zs = np.linspace(4.0, -4.0, k)
        return [(float(z), float(Phi(dprime - z)), float(Phi(-z))) for z in zs]

    print("=" * 76)
    print("탐지기 품질별: F1 최적 문턱을 따를 때 노출 기준 손실 (노드-일)")
    print(f"{'AUC':>6} {'d-prime':>9}" + "".join(f"{q:>12.3f}" for q in
          (0.5, 0.084, 0.02, 0.005)))
    print("-" * 76)
    gen = []
    for dp in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.3):
        auc_d = Phi(dp / sqrt(2))
        pts_d = binormal(dp)
        row = [f"{auc_d:6.3f} {dp:9.2f}"]
        rec = {"auc": auc_d, "dprime": dp, "loss": {}}
        for q in (0.5, 0.084, 0.02, 0.005):
            bf = max(pts_d, key=lambda p: f1_at(p[1], p[2], q))
            be = max(pts_d, key=lambda p: net_benefit(
                precision_at(p[1], p[2], q), p[1]) if p[1] > 0 else -1e9)
            loss = (net_benefit(precision_at(be[1], be[2], q), be[1])
                    - net_benefit(precision_at(bf[1], bf[2], q), bf[1]))
            row.append(f"{loss:12.2f}")
            rec["loss"][str(q)] = float(loss)
        print("".join(row))
        gen.append(rec)
    print("-" * 76)
    print("0 이면 두 기준이 같은 문턱을 고른다. 클수록 F1 이 잘못된 점을 고른다.")
    d = json.load(open("operating_point_results.json"))
    d["generalised"] = gen
    json.dump(d, open("operating_point_results.json", "w"), indent=1)
