#!/usr/bin/env python3
"""식 (4) 의 독립 가정을 모의로 검증하고 푼다.

격자를 쓰지 않는다. 공격자 획득 시각 t_a 가 주어지면 노출은 노드별
기여의 합이고, 업그레이드 시각을 정렬해 누적합을 두면 t_a 하나당
O(log n) 에 닫힌 형태로 구해진다. 이산화 오차가 0 이다.

결합 모형. 착취가 시작되어도 운영자는 바로 알지 못한다. 탐지 지연
delta 가 지나야 알고, 그 뒤 남은 업그레이드가 1/(1+kappa) 로 빨라진다.
지연이 없으면 노출이 1/(1+kappa) 로 균일하게 줄어 비율이 불변이므로
경계가 움직이지 않는다. 지연이 있어야 두 공개 시점이 다르게 반응한다.
"""
import json
import os
from multiprocessing import Pool

import numpy as np

NOM = dict(l1=2.0e-2, tp=10.0, Ui=0.92, tf=30.0, T=1200.0)
N_NODES = 200000
M_ADV = 20000


def upgrade_times(n, ts, tf, td, tp, Ui, rng):
    out = np.full(n, np.inf)
    adopt = rng.random(n) < Ui
    H = -np.log1p(-rng.random(adopt.sum()))
    d = max(0.0, td - tp)
    H_at_d = d / ts
    out[adopt] = np.where(H <= H_at_d, H * ts, d + (H - H_at_d) * tf) + tp
    return out


def acquire_times(m, l0, l1, td, rng):
    H = -np.log1p(-rng.random(m))
    return np.where(H <= l0 * td, H / l0, td + (H - l0 * td) / (l0 + l1))


def exposure(l0, ts, td, kappa=0.0, delta=30.0,
             n=N_NODES, m=M_ADV, seed=0, p=NOM):
    """기대 노출(노드-일). kappa=0 이 식 (4) 의 독립 가정."""
    rng = np.random.default_rng(seed)
    T = p["T"]
    x = np.sort(np.minimum(upgrade_times(n, ts, p["tf"], td, p["tp"],
                                         p["Ui"], rng), T))
    cs = np.concatenate([[0.0], np.cumsum(x)])          # 접두합
    a = acquire_times(m, l0, p["l1"], td, rng)

    def tail(th):
        """x > th 인 노드의 (개수, 합)."""
        i = np.searchsorted(x, th, side="right")
        return n - i, cs[n] - cs[i]

    if kappa <= 0:
        cnt, ssum = tail(a)
        return float((ssum - cnt * a).sum() / (m * n))

    b = a + delta
    c1, s1 = tail(a)                 # x > a
    c2, s2 = tail(b)                 # x > a+delta
    # a < x <= a+delta : (x - a)
    mid = (s1 - s2) - (c1 - c2) * a
    # x > a+delta : delta + (x - a - delta)/(1+kappa)
    late = c2 * delta + (s2 - c2 * b) / (1.0 + kappa)
    return float((mid + late).sum() / (m * n))


def _job(args):
    return exposure(*args)


def crit_tau_slow(l0, kappa, delta, pool, lo=35.0, hi=3000.0, tol=4.0):
    def gap(ts):
        a, b = pool.map(_job, [
            (l0, ts, 0.0, kappa, delta, N_NODES, M_ADV, 11),
            (l0, ts, 502.0, kappa, delta, N_NODES, M_ADV, 11)])
        return a - b
    if gap(lo) < 0:
        return lo
    if gap(hi) > 0:
        return float("nan")
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if gap(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    out = {"n_nodes": N_NODES, "m_adv": M_ADV, "nominal": NOM, "delta": 30.0}
    with Pool(4) as pool:
        print("=" * 60, flush=True)
        print("검증: 모의 vs 식 (4)", flush=True)
        ck = []
        for l0 in (5e-4, 1.5e-3, 5e-3, 2e-2):
            for ts in (90.0, 150.0):
                v = exposure(l0, ts, 502.0, 0.0, seed=7)
                ck.append(dict(l0=l0, ts=ts, sim=v))
                print(f"  lam0={l0:7.4f} ts={ts:5.0f} → {v:9.3f}", flush=True)
        out["validation"] = ck
        json.dump(out, open(f"{here}/simulate_results.json", "w"), indent=1)
        print("=" * 60, flush=True)
        print("독립 가정을 풀었을 때 (탐지지연 30일)", flush=True)
        sh = []
        for kappa in (0.0, 0.5, 1.0, 2.0):
            for l0 in (1e-3, 3e-3, 1e-2):
                c = crit_tau_slow(l0, kappa, 30.0, pool)
                sh.append(dict(kappa=kappa, l0=l0, crit_tau_slow=c))
                print(f"  kappa={kappa:4.1f} lam0={l0:7.4f} → {c:7.1f}일",
                      flush=True)
                out["coupling"] = sh
                json.dump(out, open(f"{here}/simulate_results.json", "w"), indent=1)
    print("done", flush=True)
