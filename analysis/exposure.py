#!/usr/bin/env python3
"""노출 모델: 교락 분리판 + 식별가능성 검정 (리뷰 지적 3, 4).

원안의 D 는 τ_p 와 t_d 를 동시에 바꿔 버려서 LLM 효과와 공개정책 효과를
구분하지 못했다. 여기서는 둘을 분리해 각각 정의하고, λ 를 n=4 로
추정할 수 있는지 시뮬레이션으로 확인한다.
"""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize
from scipy import stats

rng = np.random.default_rng(20261229)

# ---------- 모델 ----------
def P_attacker(t, lam0, lam1, t_d):
    """공격자가 t 까지 트리거를 확보할 누적확률. 공개 시점에 해저드가 뛴다."""
    H = lam0 * t + lam1 * max(0.0, t - t_d)
    return 1.0 - np.exp(-H)

def U_fleet(t, U_inf, tau_u, tau_p):
    """패치 생산 지연 tau_p 만큼 밀린 업그레이드 곡선."""
    s = max(0.0, t - tau_p)
    return U_inf * (1.0 - np.exp(-s / tau_u))

def exposure(lam0, lam1, t_d, tau_p, U_inf, tau_u, T):
    f = lambda t: P_attacker(t, lam0, lam1, t_d) * (1.0 - U_fleet(t, U_inf, tau_u, tau_p))
    val, _ = quad(f, 0.0, T, limit=200)
    return val

# ---------- 분리된 두 지표 ----------
def D_audit(lam0, lam1, t_d, tau_p_llm, tau_p_base, U_inf, tau_u, T):
    """감사 효과만. t_d 를 양쪽에 똑같이 고정한다."""
    e1 = exposure(lam0, lam1, t_d, tau_p_llm,  U_inf, tau_u, T)
    e0 = exposure(lam0, lam1, t_d, tau_p_base, U_inf, tau_u, T)
    return 1.0 - e1/e0

def D_policy(lam0, lam1, t_d_new, t_d_old, tau_p, U_inf, tau_u, T):
    """공개정책 효과만. tau_p 를 양쪽에 똑같이 고정한다."""
    e1 = exposure(lam0, lam1, t_d_new, tau_p, U_inf, tau_u, T)
    e0 = exposure(lam0, lam1, t_d_old, tau_p, U_inf, tau_u, T)
    return 1.0 - e1/e0

# ---------- 원안이 왜 틀렸는지 수치로 ----------
base = dict(lam0=0.0015, lam1=0.02, U_inf=0.92, tau_u=95.0, T=600.0)
tp_llm, tp_base = 3.0, 21.0
td_llm, td_base = 0.0, 502.0

e_orig_llm  = exposure(base['lam0'], base['lam1'], td_llm,  tp_llm,  base['U_inf'], base['tau_u'], base['T'])
e_orig_base = exposure(base['lam0'], base['lam1'], td_base, tp_base, base['U_inf'], base['tau_u'], base['T'])
D_orig = 1 - e_orig_llm/e_orig_base

da = D_audit(base['lam0'], base['lam1'], td_base, tp_llm, tp_base, base['U_inf'], base['tau_u'], base['T'])
dp = D_policy(base['lam0'], base['lam1'], td_llm, td_base, tp_base, base['U_inf'], base['tau_u'], base['T'])

print("="*68)
print("원안 D 가 무엇을 재고 있었는가")
print("="*68)
print(f"  원안 D (τ_p 와 t_d 동시 변화)        {D_orig:+.4f}")
print(f"  그 중 감사 효과  D_audit             {da:+.4f}   ({abs(da)/abs(D_orig)*100:5.1f}%)")
print(f"  그 중 정책 효과  D_policy            {dp:+.4f}   ({abs(dp)/abs(D_orig)*100:5.1f}%)")
print()
print("  → 원안 D 의 거의 전부가 공개정책 변경에서 나온다.")
print("    LLM 감사의 기여는 그 그늘에 묻힌다. 리뷰 지적 3 이 정확하다.")

# ---------- 식별가능성: n=4 로 λ 를 복원할 수 있는가 ----------
print()
print("="*68)
print("λ0, λ1 식별가능성 검정 (리뷰 지적 4)")
print("="*68)

TRUE0, TRUE1 = 0.0015, 0.02

def simulate_rediscovery(n, lam0, lam1, t_d, horizon=600.0, size=1):
    """재발견까지 걸린 시간을 해저드 모형에서 뽑는다 (역변환)."""
    u = rng.uniform(size=(size, n))
    H_target = -np.log(1-u)
    t = np.where(H_target <= lam0*t_d,
                 H_target/lam0,
                 t_d + (H_target - lam0*t_d)/(lam0+lam1))
    return np.minimum(t, horizon)

def fit(times, t_d, horizon=600.0):
    def nll(p):
        l0, l1 = np.exp(p)
        H = l0*times + l1*np.clip(times-t_d, 0, None)
        h = np.where(times < t_d, l0, l0+l1)
        return -np.sum(np.log(h) - H)
    r = minimize(nll, np.log([0.002, 0.02]), method='Nelder-Mead')
    return np.exp(r.x)

for n in (4, 10, 30, 100):
    ests = np.array([fit(simulate_rediscovery(n, TRUE0, TRUE1, 300.0, size=1)[0], 300.0)
                     for _ in range(400)])
    l0, l1 = ests[:,0], ests[:,1]
    print(f"  n={n:<4}  λ0 참값 {TRUE0:.4f} → 중앙값 {np.median(l0):.4f}, "
          f"90% 구간 [{np.percentile(l0,5):.4f}, {np.percentile(l0,95):.4f}]")
    print(f"  {'':8}λ1 참값 {TRUE1:.4f} → 중앙값 {np.median(l1):.4f}, "
          f"90% 구간 [{np.percentile(l1,5):.4f}, {np.percentile(l1,95):.4f}]")
    print(f"  {'':8}λ0 추정의 변동계수 {np.std(l0)/np.mean(l0):.2f}")
    print()
