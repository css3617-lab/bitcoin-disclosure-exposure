#!/usr/bin/env python3
"""수정된 노출 모델.

앞선 판은 공개가 공격자 해저드만 올리고 방어 측에는 아무 이득이 없어서
'지연 공개가 항상 유리'라는 자명한 답만 냈다. 빠진 메커니즘은 공개가
업그레이드를 가속한다는 것이다. 운영자는 보안 문제를 알아야 서두른다.

공개 전후로 업그레이드 해저드가 다르다:
    u(s) = 1/tau_slow   (s < t_d)      일상적 업그레이드
           1/tau_fast   (s >= t_d)     보안 공지에 반응
이제 조기 공개는 공격자 해저드를 올리는 대신 함대를 빨리 올린다.
둘의 균형점이 임계값을 만든다.
"""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

def P(t, l0, l1, td):
    return 1 - np.exp(-(l0*t + l1*max(0., t-td)))

def U(t, Ui, tau_slow, tau_fast, td, tp):
    """패치 출시(tp) 후부터 누적. 공개(td) 이후 해저드가 올라간다."""
    s = max(0., t - tp)
    if s <= 0: return 0.0
    d = max(0., td - tp)                      # 출시~공개 구간(패치 시점 기준)
    H = min(s, d)/tau_slow + max(0., s - d)/tau_fast
    return Ui * (1 - np.exp(-H))

def E(l0, l1, td, tp, Ui, ts, tf, T=1200.):
    return quad(lambda t: P(t,l0,l1,td)*(1-U(t,Ui,ts,tf,td,tp)), 0, T, limit=300)[0]

BASE = dict(l1=0.02, tp=10., Ui=0.92, tf=30.)   # 공개 후 특성시간 30일

print("="*74)
print("임계 일상-업그레이드 시간 tau_slow*  (이보다 느리면 조기 공개가 유리)")
print("="*74)
print(f"{'lam0':>8} {'엠바고':>8} {'tau_slow*':>11}   해석")
print("-"*74)
def gap(ts, l0, td):
    """조기공개 - 지연공개. 음수면 조기공개 유리."""
    return (E(l0, BASE['l1'], 0.,  BASE['tp'], BASE['Ui'], ts, BASE['tf'])
          - E(l0, BASE['l1'], td,  BASE['tp'], BASE['Ui'], ts, BASE['tf']))

found = []
for l0 in (0.0005, 0.0015, 0.005, 0.015, 0.05):
    for td in (180., 502.):
        lo, hi = 35., 3000.
        try:
            if gap(lo,l0,td)*gap(hi,l0,td) > 0:
                star=None
                v = "조기공개 유리" if gap(hi,l0,td)<0 else "지연공개 유리"
            else:
                star = brentq(gap, lo, hi, args=(l0,td), xtol=0.5); v=""
        except Exception as e:
            star=None; v=f"({e})"
        found.append((l0,td,star))
        print(f"{l0:>8.4f} {int(td):>7}일 {('%.0f일'%star) if star else '   —':>11}   {v}")

print()
print("="*74)
print("실제 파라미터 대입")
print("="*74)
l0r, tdr, tsr = 0.0015, 502., 150.
e_early = E(l0r, BASE['l1'], 0.,  BASE['tp'], BASE['Ui'], tsr, BASE['tf'])
e_late  = E(l0r, BASE['l1'], tdr, BASE['tp'], BASE['Ui'], tsr, BASE['tf'])
print(f"  lam0={l0r}, 일상 tau_slow={tsr:.0f}일, 공개후 tau_fast={BASE['tf']:.0f}일, 엠바고={int(tdr)}일")
print(f"    조기 공개 노출 E = {e_early:8.2f} node-days")
print(f"    지연 공개 노출 E = {e_late:8.2f} node-days")
print(f"    D_policy = {1-e_early/e_late:+.4f}  ({'조기 공개 유리' if e_early<e_late else '지연 공개 유리'})")
