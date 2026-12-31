#!/usr/bin/env python3
"""상평면 경계가 고정 모수에 얼마나 민감한가.

phase.py 는 (lam0, tau_slow) 두 축만 그리고 나머지는 고정한다.
그 고정값은 적합값이 아니라 명목값이므로, 경계 위치가 그 선택에
얼마나 좌우되는지 보여야 한다. 각 모수를 한 번에 하나씩 흔든다.
"""
import json
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

NOM = dict(l1=2.0e-2, tp=10.0, Ui=0.92, tf=30.0, td=502.0, T=1200.0)
RANGE = {
    "l1": (5.0e-3, 8.0e-2),    # 공개가 더하는 위험률
    "tp": (1.0, 60.0),         # 패치 생산 지연(일)
    "Ui": (0.70, 0.99),        # 채택 상한
    "tf": (7.0, 90.0),         # 공지 후 특성시간(일)
    "td": (90.0, 900.0),       # 엠바고 길이(일)
    "T":  (600.0, 2400.0),     # 적분 지평(일)
}
TAU_SLOW_OBS = (90.0, 120.0, 150.0)


def P(t, l0, l1, td):
    return 1 - np.exp(-(l0 * t + l1 * max(0.0, t - td)))


def U(t, Ui, ts, tf, td, tp):
    s = max(0.0, t - tp)
    if s <= 0:
        return 0.0
    d = max(0.0, td - tp)
    return Ui * (1 - np.exp(-(min(s, d) / ts + max(0.0, s - d) / tf)))


def E(l0, ts, p, td_override=None):
    td = p["td"] if td_override is None else td_override
    f = lambda t: P(t, l0, p["l1"], td) * (1 - U(t, p["Ui"], ts, p["tf"], td, p["tp"]))
    return quad(f, 0, p["T"], limit=400)[0]


def crit_lam0(ts, p):
    """주어진 tau_slow 에서 조기공개와 엠바고가 같아지는 lam0."""
    gap = lambda l0: E(l0, ts, p, td_override=0.0) - E(l0, ts, p)
    lo, hi = 1e-5, 1.0
    if gap(lo) * gap(hi) > 0:
        return np.nan
    return brentq(gap, lo, hi, xtol=1e-7)


if __name__ == "__main__":
    base = {ts: crit_lam0(ts, NOM) for ts in TAU_SLOW_OBS}
    print("=" * 78)
    print("명목 모수에서의 임계 재발견 위험률 (1/day)")
    for ts, v in base.items():
        print(f"  tau_slow={ts:5.0f}일 → lam0* = {v:.5f}  (평균 {1/v:.0f}일)")
    print("=" * 78)
    print(f"{'모수':>5} {'범위':>22} {'lam0* 범위 (ts=120)':>26} {'배율':>8}")
    print("-" * 78)
    out = {"nominal": NOM, "base_crit": {str(k): v for k, v in base.items()},
           "oat": []}
    for key, (lo, hi) in RANGE.items():
        vals = []
        for v in np.linspace(lo, hi, 9):
            p = dict(NOM); p[key] = v
            vals.append(crit_lam0(120.0, p))
        vals = np.array([x for x in vals if np.isfinite(x)])
        ratio = vals.max() / vals.min() if vals.min() > 0 else np.inf
        print(f"{key:>5} {f'{lo:g} – {hi:g}':>22} "
              f"{f'{vals.min():.5f} – {vals.max():.5f}':>26} {ratio:8.2f}x")
        out["oat"].append(dict(param=key, lo=lo, hi=hi,
                               crit_min=float(vals.min()),
                               crit_max=float(vals.max()),
                               ratio=float(ratio)))
    print("-" * 78)
    print("해석: 배율이 클수록 그 모수가 경계 위치를 좌우한다.")
    json.dump(out, open("sensitivity_results.json", "w"), indent=1)

    # --- 핵심 결론이 모수 변동을 견디는가 ------------------------------
    # 재발견 위험률의 90% 구간은 [0, 0.0047]. 임계값이 그 안에 들어가면
    # "자료가 어느 쪽도 가리지 못한다"는 결론이 유지된다.
    CI_HI = 0.0047
    print("=" * 78)
    print(f"식별 불가 결론의 견고성: 임계 lam0 가 90% 구간 상한 {CI_HI} 안에 드는가")
    print("-" * 78)
    flips = []
    for key, (lo, hi) in RANGE.items():
        for v in np.linspace(lo, hi, 13):
            p = dict(NOM); p[key] = v
            c = crit_lam0(120.0, p)
            if np.isfinite(c) and c > CI_HI:
                flips.append((key, v, c))
    if not flips:
        print("  모든 설정에서 유지된다.")
    else:
        seen = set()
        for key, v, c in flips:
            if key in seen:
                continue
            seen.add(key)
            lo_v = min(x[1] for x in flips if x[0] == key)
            hi_v = max(x[1] for x in flips if x[0] == key)
            print(f"  {key}: {lo_v:g}–{hi_v:g} 구간에서 임계값이 상한을 넘는다 "
                  f"(결론이 '엠바고 유리'로 확정됨)")
        print(f"  그 외 {len(RANGE) - len(seen)} 개 모수에서는 결론이 유지된다.")
    out["straddle_ci_hi"] = CI_HI
    out["flipping"] = [dict(param=k, value=float(v), crit=float(c)) for k, v, c in flips]
    json.dump(out, open("sensitivity_results.json", "w"), indent=1)
