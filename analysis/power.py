#!/usr/bin/env python3
"""검정력 분석 (리뷰 지적 5). n=7 로 H1 을 검정할 수 있는가."""
import numpy as np
from scipy import stats
from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

rng = np.random.default_rng(20261229)

print("="*66)
print("1. post-cutoff n=7 에서 Wilson 구간의 폭")
print("="*66)
print(f"{'관측 탐지수':>10} {'비율':>7} {'Wilson 95% CI':>22} {'폭':>7}")
for k in range(8):
    lo, hi = proportion_confint(k, 7, alpha=0.05, method='wilson')
    print(f"{k:>10} {k/7:>7.3f}   [{lo:.3f}, {hi:.3f}]{'':>6} {hi-lo:>6.3f}")

print()
print("="*66)
print("2. McNemar 로 LLM vs 정적도구 차이를 잡으려면 몇 쌍이 필요한가")
print("="*66)
def mcnemar_power(n, p_llm, p_static, rho=0.3, alpha=0.05, sims=20000):
    """상관 rho 인 두 이항 결과의 짝지은 비교. 정확검정 기준 검정력."""
    hits = 0
    for _ in range(sims):
        z = rng.normal(size=n)
        a = (stats.norm.cdf(rho*z + np.sqrt(1-rho**2)*rng.normal(size=n)) < p_llm)
        b = (stats.norm.cdf(rho*z + np.sqrt(1-rho**2)*rng.normal(size=n)) < p_static)
        b01 = int(np.sum(~a & b)); b10 = int(np.sum(a & ~b))
        nd = b01 + b10
        if nd == 0: continue
        p = stats.binomtest(b10, nd, 0.5).pvalue
        if p < alpha: hits += 1
    return hits/sims

print(f"{'n(쌍)':>7} {'p_LLM=.60/p_SA=.30':>20} {'.55/.35':>10} {'.50/.40':>10}")
for n in (7, 12, 20, 30, 50, 80, 120):
    r1 = mcnemar_power(n, .60, .30, sims=4000)
    r2 = mcnemar_power(n, .55, .35, sims=4000)
    r3 = mcnemar_power(n, .50, .40, sims=4000)
    print(f"{n:>7} {r1:>20.2f} {r2:>10.2f} {r3:>10.2f}")

print()
print("="*66)
print("3. 80% 검정력에 필요한 최소 표본 (짝짓지 않은 근사, 참고용)")
print("="*66)
pw = NormalIndPower()
for pa, pb in ((.60,.30), (.55,.35), (.50,.40), (.45,.40)):
    es = proportion_effectsize(pa, pb)
    try:
        n = pw.solve_power(effect_size=es, alpha=0.05, power=0.80,
                           ratio=1, alternative='two-sided')
        print(f"  p={pa:.2f} vs {pb:.2f}   h={es:.3f}   군당 n ≈ {np.ceil(n):.0f}")
    except Exception as e:
        print(f"  p={pa:.2f} vs {pb:.2f}   계산 실패 {e}")
