#!/usr/bin/env python3
"""무차원화. 일곱 모수를 여섯 무리로 줄이고 수치로 확인한다.

t = tau_slow * x 로 두면 노출은 tau_slow 에 선형으로 비례하고,
나머지는 여섯 개의 무차원 무리에만 의존한다.

    a = lam0 * tau_slow      b = lam1 * tau_slow
    th = t_d / tau_slow      p  = tau_p / tau_slow
    f  = tau_fast / tau_slow  U_inf

식 (5) 는 비율이므로 tau_slow 가 약분된다. 따라서 상경계는 이 여섯
무리의 곡면이고, 같은 무리를 갖는 서로 다른 차원 조합은 반드시
같은 답을 준다. 그것이 이 스크립트의 검사다.
"""
import json
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq


def E_dim(l0, l1, td, tp, Ui, ts, tf, T):
    """차원을 가진 식 (4)."""
    def P(t):
        return 1 - np.exp(-(l0 * t + l1 * max(0.0, t - td)))
    def U(t):
        s = max(0.0, t - tp)
        if s <= 0:
            return 0.0
        d = max(0.0, td - tp)
        return Ui * (1 - np.exp(-(min(s, d) / ts + max(0.0, s - d) / tf)))
    return quad(lambda t: P(t) * (1 - U(t)), 0, T, limit=400)[0]


def E_nd(a, b, th, p, f, Ui, X):
    """무차원 노출 g(a,b,th,p,f,Ui). 실제 노출 = tau_slow * g."""
    def P(x):
        return 1 - np.exp(-(a * x + b * max(0.0, x - th)))
    def U(x):
        s = max(0.0, x - p)
        if s <= 0:
            return 0.0
        d = max(0.0, th - p)
        return Ui * (1 - np.exp(-(min(s, d) + max(0.0, s - d) / f)))
    return quad(lambda x: P(x) * (1 - U(x)), 0, X, limit=400)[0]


def groups(l0, l1, td, tp, Ui, ts, tf, T):
    return dict(a=l0 * ts, b=l1 * ts, th=td / ts, p=tp / ts, f=tf / ts,
                Ui=Ui, X=T / ts)


def delta_policy_nd(a, b, th, p, f, Ui, X):
    """조기공개와 엠바고의 상대 차이. 무차원."""
    e0 = E_nd(a, b, 0.0, p, f, Ui, X)
    e1 = E_nd(a, b, th, p, f, Ui, X)
    return (e0 - e1) / e1


if __name__ == "__main__":
    out = {}
    print("=" * 72)
    print("1. 스케일 법칙: 노출 = tau_slow x g(무차원 무리)")
    print("-" * 72)
    base = dict(l0=3e-3, l1=2e-2, td=502.0, tp=10.0, Ui=0.92, ts=120.0,
                tf=30.0, T=1200.0)
    rows = []
    for k in (0.5, 1.0, 2.0, 4.0):
        # tau_slow 를 k 배 하면서 무차원 무리를 보존하려면
        # td, tp, tf, T, 1/l0, 1/l1 도 함께 k 배 해야 한다.
        d = dict(l0=base["l0"] / k, l1=base["l1"] / k, td=base["td"] * k,
                 tp=base["tp"] * k, Ui=base["Ui"], ts=base["ts"] * k,
                 tf=base["tf"] * k, T=base["T"] * k)
        e = E_dim(**d)
        g = groups(**d)
        gn = E_nd(g["a"], g["b"], g["th"], g["p"], g["f"], g["Ui"], g["X"])
        rows.append(dict(k=k, E=e, E_over_ts=e / d["ts"], g=gn))
        print(f"  k={k:4.1f}  tau_slow={d['ts']:6.1f}  E={e:9.3f}  "
              f"E/tau_slow={e/d['ts']:.6f}  g={gn:.6f}")
    sc = [r["E_over_ts"] for r in rows]
    print(f"  → E/tau_slow 의 변동폭 {max(sc)-min(sc):.2e} "
          f"(상대 {(max(sc)-min(sc))/np.mean(sc):.2e})")
    out["scaling"] = rows

    print("=" * 72)
    print("2. 서로 다른 차원 조합, 같은 무차원 무리 → 같은 경계")
    print("-" * 72)
    pairs = []
    for ts, scale in ((90.0, 90 / 120), (120.0, 1.0), (240.0, 2.0)):
        d = dict(l1=2e-2 / scale, td=502.0 * scale, tp=10.0 * scale,
                 Ui=0.92, ts=ts, tf=30.0 * scale, T=1200.0 * scale)
        g = groups(l0=1.0, **d)          # a 는 따로 푼다
        f = lambda a: delta_policy_nd(a, g["b"], g["th"], g["p"], g["f"],
                                      g["Ui"], g["X"])
        a_star = brentq(f, 1e-4, 50.0, xtol=1e-8)
        l0_star = a_star / ts
        pairs.append(dict(tau_slow=ts, a_star=a_star, l0_star=l0_star))
        print(f"  tau_slow={ts:6.1f}  임계 a*={a_star:.6f}  "
              f"→ lam0*={l0_star:.6f} /day")
    av = [p["a_star"] for p in pairs]
    print(f"  → a* 의 상대 변동 {(max(av)-min(av))/np.mean(av):.2e}  "
          f"(0 이면 무차원 무리만으로 결정된다)")
    out["collapse"] = pairs

    json.dump(out, open("dimensionless_results.json", "w"), indent=1)
