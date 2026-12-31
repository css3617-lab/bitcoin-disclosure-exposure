#!/usr/bin/env python3
"""무차원 무리에 대한 Sobol 전역 민감도와 수치 검증.

일변량 민감도는 상호작용을 보지 못한다. Saltelli 표본으로 1차와
전차 지수를 구해, 어느 무리가 경계를 움직이고 어디에 상호작용이
있는지 가린다. 출력은 임계 무차원 재발견 a* 다.
"""
import json
import sys
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

NAMES = ["b", "th", "p", "f", "Ui"]
BOUNDS = np.array([[0.6, 9.6],      # b  = lam1 * tau_slow
                   [0.75, 7.5],     # th = t_d / tau_slow
                   [0.01, 0.50],    # p  = tau_p / tau_slow
                   [0.06, 0.75],    # f  = tau_fast / tau_slow
                   [0.70, 0.99]])   # U_inf
X_HOR = 10.0


def E_nd(a, b, th, p, f, Ui, X=X_HOR, tol=1e-9, lim=400):
    def P(x):
        return 1 - np.exp(-(a * x + b * max(0.0, x - th)))
    def U(x):
        s = max(0.0, x - p)
        if s <= 0:
            return 0.0
        d = max(0.0, th - p)
        return Ui * (1 - np.exp(-(min(s, d) + max(0.0, s - d) / f)))
    return quad(lambda x: P(x) * (1 - U(x)), 0, X, limit=lim,
                epsabs=tol, epsrel=tol)[0]


def a_star(th_vec, tol=1e-9, lim=400, xtol=1e-9):
    b, th, p, f, Ui = th_vec
    def g(a):
        e0 = E_nd(a, b, 0.0, p, f, Ui, tol=tol, lim=lim)
        e1 = E_nd(a, b, th, p, f, Ui, tol=tol, lim=lim)
        return (e0 - e1) / e1
    try:
        if g(1e-4) * g(50.0) > 0:
            return np.nan
        return brentq(g, 1e-4, 50.0, xtol=xtol)
    except Exception:
        return np.nan


def sobol(n, seed=20261231):
    """Saltelli 표본으로 1차·전차 지수를 구한다."""
    rng = np.random.default_rng(seed)
    k = len(NAMES)
    lo, hi = BOUNDS[:, 0], BOUNDS[:, 1]
    A = lo + (hi - lo) * rng.random((n, k))
    B = lo + (hi - lo) * rng.random((n, k))
    yA = np.array([a_star(r) for r in A])
    yB = np.array([a_star(r) for r in B])
    S1, ST = {}, {}
    varY = np.nanvar(np.concatenate([yA, yB]))
    boot = rng_boot = np.random.default_rng(777)
    for i, nm in enumerate(NAMES):
        AB = A.copy()
        AB[:, i] = B[:, i]
        yAB = np.array([a_star(r) for r in AB])
        m = np.isfinite(yA) & np.isfinite(yB) & np.isfinite(yAB)
        a_, b_, ab_ = yA[m], yB[m], yAB[m]
        s1 = float(np.mean(b_ * (ab_ - a_)) / varY)
        st = float(np.mean((a_ - ab_) ** 2) / (2 * varY))
        # 표본을 복원추출해 지수의 구간을 낸다
        d1, dT = [], []
        nn = len(a_)
        for _ in range(2000):
            k = rng_boot.integers(0, nn, nn)
            v = np.nanvar(np.concatenate([a_[k], b_[k]]))
            if v <= 0:
                continue
            d1.append(np.mean(b_[k] * (ab_[k] - a_[k])) / v)
            dT.append(np.mean((a_[k] - ab_[k]) ** 2) / (2 * v))
        lo1, hi1 = np.percentile(d1, [2.5, 97.5])
        loT, hiT = np.percentile(dT, [2.5, 97.5])
        S1[nm] = dict(est=s1, lo=float(lo1), hi=float(hi1))
        ST[nm] = dict(est=st, lo=float(loT), hi=float(hiT))
        print(f"  {nm:>4}  S1={s1:+.3f} [{lo1:+.3f}, {hi1:+.3f}]   "
              f"ST={st:+.3f} [{loT:+.3f}, {hiT:+.3f}]", flush=True)
    return S1, ST, float(varY), float(np.nanmean(np.concatenate([yA, yB])))


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 256
    print("=" * 62)
    print("수치 검증: 구적 공차와 근찾기 정밀도에 대한 수렴")
    print("-" * 62)
    ref = a_star([2.4, 4.18, 0.083, 0.25, 0.92], tol=1e-12, lim=800, xtol=1e-12)
    print(f"  기준값 a* = {ref:.10f}")
    conv = []
    for tol, lim, xt in ((1e-6, 100, 1e-6), (1e-8, 200, 1e-8),
                         (1e-9, 400, 1e-9), (1e-10, 600, 1e-10)):
        v = a_star([2.4, 4.18, 0.083, 0.25, 0.92], tol=tol, lim=lim, xtol=xt)
        conv.append(dict(tol=tol, limit=lim, xtol=xt, a_star=v,
                         rel_err=abs(v - ref) / ref))
        print(f"  tol={tol:.0e} limit={lim:4d} xtol={xt:.0e} → "
              f"a*={v:.10f}  상대오차 {abs(v-ref)/ref:.2e}")
    print("=" * 62)
    print(f"Sobol 전역 민감도 (N={n}, 모형 호출 {n*(len(NAMES)+2)})")
    print("-" * 62)
    S1, ST, var, mean = sobol(n)
    print("-" * 62)
    print(f"  a* 평균 {mean:.4f}  분산 {var:.4e}")
    print(f"  1차 합계 {sum(v['est'] for v in S1.values()):.3f}  "
          f"(1 에 못 미치는 몫이 상호작용)")
    json.dump(dict(convergence=conv, S1=S1, ST=ST, var=var, mean=mean,
                   names=NAMES, bounds=BOUNDS.tolist(), n=n),
              open("global_sa_results.json", "w"), indent=1)
