#!/usr/bin/env python3
"""상평면도: 어떤 (lam0, tau_slow) 에서 조기 공개가 노출을 줄이는가."""
import numpy as np, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.optimize import brentq

def P(t,l0,l1,td): return 1-np.exp(-(l0*t+l1*max(0.,t-td)))
def U(t,Ui,ts,tf,td,tp):
    s=max(0.,t-tp)
    if s<=0: return 0.
    d=max(0.,td-tp)
    return Ui*(1-np.exp(-(min(s,d)/ts + max(0.,s-d)/tf)))
def E(l0,l1,td,tp,Ui,ts,tf,T=1200.):
    return quad(lambda t:P(t,l0,l1,td)*(1-U(t,Ui,ts,tf,td,tp)),0,T,limit=300)[0]

L1,TP,UI,TF,TD = 0.02,10.,0.92,30.,502.
def gap(ts,l0): return E(l0,L1,0.,TP,UI,ts,TF)-E(l0,L1,TD,TP,UI,ts,TF)

lam = np.logspace(np.log10(3e-4), np.log10(8e-2), 46)
star=[]
for l0 in lam:
    try:
        if gap(35.,l0)<0: star.append(35.)          # 전 구간 조기공개 유리
        elif gap(3000.,l0)>0: star.append(np.nan)   # 전 구간 지연공개 유리
        else: star.append(brentq(gap,35.,3000.,args=(l0,),xtol=0.5))
    except Exception: star.append(np.nan)
star=np.array(star)

plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,
                     "axes.spines.top":False,"axes.spines.right":False})
fig,ax=plt.subplots(figsize=(6.1,4.0))
BLUE,RED="#0072B2","#D55E00"

ok=~np.isnan(star)
ax.plot(lam[ok],star[ok],color=BLUE,lw=2.0,zorder=5)
ax.fill_between(lam[ok],star[ok],3000,color=BLUE,alpha=.13)
ax.fill_between(lam[ok],35,star[ok],color=RED,alpha=.10)
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlim(3e-4,8e-2); ax.set_ylim(35,3000)
ax.set_xlabel('Pre-disclosure rediscovery hazard  $\\lambda_0$  (per day)')
ax.set_ylabel('Routine upgrade time  $\\tau_{slow}$  (days)')

ax.text(9e-3,760,'Early disclosure\nreduces exposure',color=BLUE,fontsize=9.5,
        fontweight='bold',va='center')
ax.text(6.5e-4,52,'Embargo\nreduces exposure',color=RED,fontsize=9.5,
        fontweight='bold',va='center',ha='center')

# 관측 영역
ax.axhspan(90,150,color='k',alpha=.07,zorder=1)
ax.text(7.5e-2,168,'observed '+r'$\tau_{slow}$'+' band',fontsize=7.5,color='#444',va='bottom',ha='right')
# lam0 가 식별되지 않는 범위
for b in (3e-4, 4.7e-3):
    ax.axvline(b, color='#333', lw=1.0, ls=':', zorder=4)
ax.annotate('', xy=(3e-4,2300), xytext=(4.7e-3,2300),
            arrowprops=dict(arrowstyle='<->',color='#333',lw=1.1))
ax.text(1.2e-3,2520,'90% CI on $\\lambda_0$ from the n = 4 record',
        fontsize=7.5,color='#333',ha='center')

ax.set_title('Above the curve early disclosure wins; current evidence cannot say which side we are on',
             fontsize=9.0,loc='left')
plt.tight_layout(); plt.savefig('analysis/figure4.png',dpi=300,
                                bbox_inches='tight',facecolor='white')

cross=[(float(l),float(s)) for l,s in zip(lam,star) if not np.isnan(s)]
json.dump({"lambda0":[c[0] for c in cross],"tau_slow_star":[c[1] for c in cross]},
          open('analysis/phase.json','w'),indent=1)
# 관측 tau_slow 에서의 임계 lam0
from numpy import interp
inv=[(s,l) for l,s in cross]; inv.sort()
for ts in (90.,120.,150.):
    l=interp(ts,[a for a,_ in inv],[b for _,b in inv])
    print(f"  tau_slow={ts:5.0f}일 → 임계 lam0 = {l:.4f} /day  (1/{1/l:.0f}일)")
print("figure4.png written")
