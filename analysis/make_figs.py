#!/usr/bin/env python3
"""리뷰 대응 결과 3종 그림. 전부 analysis/ 의 실제 계산값."""
import numpy as np, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.optimize import minimize
from scipy import stats
from statsmodels.stats.proportion import proportion_confint

rng = np.random.default_rng(20261229)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,
                     "axes.spines.top":False,"axes.spines.right":False})
BLUE, RED, GREY = "#0072B2", "#D55E00", "#5E5E5E"

fig, ax = plt.subplots(1, 3, figsize=(11.6, 3.35))

# --- (a) 검정력 ---
def mcnemar_power(n, pa, pb, rho=0.3, sims=2500):
    hit=0
    for _ in range(sims):
        z=rng.normal(size=n)
        a=stats.norm.cdf(rho*z+np.sqrt(1-rho**2)*rng.normal(size=n))<pa
        b=stats.norm.cdf(rho*z+np.sqrt(1-rho**2)*rng.normal(size=n))<pb
        b01=int(np.sum(~a&b)); b10=int(np.sum(a&~b)); nd=b01+b10
        if nd==0: continue
        if stats.binomtest(b10,nd,0.5).pvalue<0.05: hit+=1
    return hit/sims

ns=[7,12,20,30,50,80,120]
for (pa,pb),c,ls,lab in ((( .60,.30),RED,'-','large: 0.60 vs 0.30'),
                         (( .55,.35),BLUE,'--','moderate: 0.55 vs 0.35'),
                         (( .50,.40),GREY,':','small: 0.50 vs 0.40')):
    ax[0].plot(ns,[mcnemar_power(n,pa,pb) for n in ns],ls,color=c,marker='o',ms=3.5,label=lab)
ax[0].axhline(0.8,color='k',lw=0.8,ls='--')
ax[0].text(120,0.82,'0.80',ha='right',fontsize=8)
ax[0].axvline(7,color=RED,lw=0.9,alpha=.6)
ax[0].annotate('available\npost-cutoff\nn = 7', xy=(7,0.02), xytext=(62,0.30),
               fontsize=7.5, color=RED,
               arrowprops=dict(arrowstyle='->', color=RED, lw=0.8))
ax[0].set_xlabel('Paired post-cutoff entries'); ax[0].set_ylabel('Power (McNemar, α = 0.05)')
ax[0].set_ylim(0,1.02); ax[0].legend(fontsize=7, frameon=False, loc='lower right')
ax[0].set_title('(a) The post-cutoff comparison is not testable at the available n', fontsize=9.5, loc='left')

# --- (b) 교락 분해 ---
def P(t,l0,l1,td): return 1-np.exp(-(l0*t+l1*max(0.,t-td)))
def U(t,Ui,tu,tp): return Ui*(1-np.exp(-max(0.,t-tp)/tu))
def E(l0,l1,td,tp,Ui,tu,T): return quad(lambda t:P(t,l0,l1,td)*(1-U(t,Ui,tu,tp)),0,T,limit=200)[0]
b=dict(l0=.0015,l1=.02,Ui=.92,tu=95.,T=600.)
tpL,tpB,tdL,tdB=3.,21.,0.,502.
D_naive=1-E(b['l0'],b['l1'],tdL,tpL,b['Ui'],b['tu'],b['T'])/E(b['l0'],b['l1'],tdB,tpB,b['Ui'],b['tu'],b['T'])
D_aud  =1-E(b['l0'],b['l1'],tdB,tpL,b['Ui'],b['tu'],b['T'])/E(b['l0'],b['l1'],tdB,tpB,b['Ui'],b['tu'],b['T'])
D_pol  =1-E(b['l0'],b['l1'],tdL,tpB,b['Ui'],b['tu'],b['T'])/E(b['l0'],b['l1'],tdB,tpB,b['Ui'],b['tu'],b['T'])
vals=[D_naive,D_pol,D_aud]
labs=['naive index\n(as first specified)','disclosure policy\nterm','audit term\n(the quantity of interest)']
cols=[GREY,RED,BLUE]
bars=ax[1].barh(range(3),vals,color=cols,height=.55)
ax[1].axvline(0,color='k',lw=.9)
ax[1].set_yticks(range(3)); ax[1].set_yticklabels(labs,fontsize=8)
ax[1].invert_yaxis()
for i,v in enumerate(vals):
    ax[1].text(v/2 if v<-0.5 else v+0.12, i, f'{v:+.3f}', va='center',
               ha='center' if v<-0.5 else 'left', fontsize=8.5,
               color='white' if v<-0.5 else 'black',
               fontweight='bold' if v<-0.5 else 'normal')
ax[1].set_xlim(-3.1,0.75); ax[1].set_xlabel('Exposure reduction index')
ax[1].set_title('(b) The naive index measures the policy change', fontsize=9.5, loc='left')

# --- (c) 식별가능성 ---
T0,T1=.0015,.02
def sim(n,td=300.,hz=600.):
    u=rng.uniform(size=n); H=-np.log(1-u)
    t=np.where(H<=T0*td,H/T0,td+(H-T0*td)/(T0+T1)); return np.minimum(t,hz)
def fit(x,td=300.):
    def nll(p):
        l0,l1=np.exp(p); H=l0*x+l1*np.clip(x-td,0,None)
        h=np.where(x<td,l0,l0+l1); return -np.sum(np.log(h)-H)
    return np.exp(minimize(nll,np.log([.002,.02]),method='Nelder-Mead').x)
Ns=[4,10,30,100]
data=[np.array([fit(sim(n))[0] for _ in range(400)]) for n in Ns]
bp=ax[2].boxplot(data,positions=range(len(Ns)),widths=.55,showfliers=False,patch_artist=True)
for p in bp['boxes']: p.set(facecolor=BLUE,alpha=.25,edgecolor=BLUE)
for k in ('medians','whiskers','caps'):
    for p in bp[k]: p.set(color=BLUE)
ax[2].axhline(T0,color=RED,lw=1.2,ls='--')
ax[2].text(3.35,T0*1.08,'true λ₀',color=RED,fontsize=8,ha='right')
ax[2].set_xticks(range(len(Ns))); ax[2].set_xticklabels([f'n={n}' for n in Ns])
ax[2].set_ylabel('Estimated λ₀'); ax[2].set_ylim(0,0.006)
ax[2].text(-0.3,0.0055,'n = 4 is what the rediscovery record gives',fontsize=7.5,color=RED)
ax[2].set_title('(c) λ₀ is not identifiable at n = 4', fontsize=9.5, loc='left')

plt.tight_layout()
plt.savefig('analysis/figure3.png', dpi=300, bbox_inches='tight', facecolor='white')
print("figure3.png written")
print(f"D_naive={D_naive:+.4f}  D_policy={D_pol:+.4f}  D_audit={D_aud:+.4f}")
