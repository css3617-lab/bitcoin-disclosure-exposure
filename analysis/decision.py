#!/usr/bin/env python3
"""세 결과를 하나로 합친다: 조기 공개가 노출을 줄일 확률.

5.4 절은 재발견 위험률이 식별되지 않는다고, 5.8 절은 경계가 어느
무리에 좌우되는지를 말한다. 둘을 따로 보면 "모른다"에서 끝난다.
두 불확실성을 함께 흘리면 정책 질문에 확률로 답할 수 있다.

lam0 는 네 건의 재발견 사건에서 온 최대우도 분포에서, 나머지 다섯
무리는 표 2 의 범위에서 뽑는다.
"""
import json
import numpy as np
from scipy.integrate import quad

NDRAW = 20000
X_HOR = 10.0
GROUPS = dict(b=(0.6, 9.6), th=(0.75, 7.5), p=(0.01, 0.50),
              f=(0.06, 0.75), Ui=(0.70, 0.99))
TAU_SLOW = (90.0, 120.0, 150.0)


def E_nd(a, b, th, p, f, Ui, X=X_HOR):
    def P(x):
        return 1 - np.exp(-(a * x + b * max(0.0, x - th)))
    def U(x):
        s = max(0.0, x - p)
        if s <= 0:
            return 0.0
        d = max(0.0, th - p)
        return Ui * (1 - np.exp(-(min(s, d) + max(0.0, s - d) / f)))
    return quad(lambda x: P(x) * (1 - U(x)), 0, X, limit=300)[0]


def early_better(a, b, th, p, f, Ui):
    """조기 공개가 엠바고보다 노출이 작으면 True."""
    return E_nd(a, b, 0.0, p, f, Ui) < E_nd(a, b, th, p, f, Ui)


def lam0_draws(n, rng, n_events=4, lam_true=1.5e-3):
    """네 건의 사건에서 온 최대우도 추정량의 표본분포.

    지수 위험률의 MLE 는 n/sum(t_i) 이고, sum(t_i) ~ Gamma(n, 1/lam).
    따라서 추정량은 lam * n / Gamma(n,1) 로 뽑힌다.
    """
    g = rng.gamma(shape=n_events, scale=1.0, size=n)
    return lam_true * n_events / g


if __name__ == "__main__":
    rng = np.random.default_rng(20261231)
    out = {"n_draw": NDRAW, "n_events": 4}
    print("=" * 74)
    print("조기 공개가 노출을 줄일 확률, 참 재발견 위험률의 함수로")
    print("참값을 가정해 확률 하나를 내면 답을 가정하는 셈이므로 쓸어 본다.")
    print("=" * 74)
    LAM_TRUE = [3e-4, 7e-4, 1.5e-3, 3e-3, 5e-3, 8e-3, 1.5e-2, 3e-2]
    print(f"{'참 lam0':>10} {'평균 재발견':>12}" +
          "".join(f"{f'ts={t:.0f}d':>10}" for t in TAU_SLOW))
    print("-" * 74)
    curve = []
    N = 4000                     # 쓸기이므로 표본을 줄인다
    for lt in LAM_TRUE:
        lam = lam0_draws(N, rng, lam_true=lt)
        row = {"lam_true": lt, "p": {}}
        cells = []
        for ts in TAU_SLOW:
            a = lam * ts
            b, th, p_, f, Ui = [rng.uniform(lo, hi, N)
                                for lo, hi in GROUPS.values()]
            hit = sum(early_better(a[i], b[i], th[i], p_[i], f[i], Ui[i])
                      for i in range(N))
            pr = hit / N
            row["p"][str(ts)] = pr
            cells.append(f"{pr:10.3f}")
        print(f"{lt:10.4f} {1/lt:11.0f}d" + "".join(cells), flush=True)
        curve.append(row)
    out["curve"] = curve

    print("-" * 74)
    print("불확실성의 출처별 몫 (tau_slow=120일, 참 lam0=5e-3)")
    lt, ts = 5e-3, 120.0
    lam = lam0_draws(N, rng, lam_true=lt)
    # (i) 둘 다
    b, th, p_, f, Ui = [rng.uniform(lo, hi, N) for lo, hi in GROUPS.values()]
    both = sum(early_better(lam[i]*ts, b[i], th[i], p_[i], f[i], Ui[i])
               for i in range(N)) / N
    # (ii) 모수만 (lam0 고정)
    po = sum(early_better(lt*ts, b[i], th[i], p_[i], f[i], Ui[i])
             for i in range(N)) / N
    # (iii) 추정만 (무리 고정)
    g = dict(b=2.4, th=502.0/ts, p=10.0/ts, f=30.0/ts, Ui=0.92)
    lo_ = sum(early_better(lam[i]*ts, g["b"], g["th"], g["p"], g["f"], g["Ui"])
              for i in range(N)) / N
    print(f"  둘 다          P = {both:.3f}")
    print(f"  모수만         P = {po:.3f}")
    print(f"  추정 오차만    P = {lo_:.3f}")
    out["decomposition"] = dict(lam_true=lt, tau_slow=ts,
                                both=both, params_only=po, estimation_only=lo_)
    json.dump(out, open("decision_results.json", "w"), indent=1)
