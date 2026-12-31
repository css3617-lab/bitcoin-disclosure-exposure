#!/usr/bin/env python3
"""실측 결과 그림. 전부 data/raw 의 실제 응답에서 계산."""
import json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.stats.proportion import proportion_confint as wilson

plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,
                     "axes.spines.top":False,"axes.spines.right":False})
BLUE,RED,GREY="#0072B2","#D55E00","#5E5E5E"

ent={e["id"]:e for e in json.load(open("data/entries.json"))}
def adv(i): return i.split("|")[0]
def maj(rs):
    v=[r["flagged"] for r in rs if r.get("parse_ok")]
    return (sum(v)>len(v)/2) if v else None
def loc(rs,t):
    for r in rs:
        f=(r.get("file") or "").strip()
        if f and f.upper()!="NONE" and any(f in x or x.endswith(f) for x in t): return True
    return False
def collect(fn):
    pos,neg={},{}
    for l in open(fn):
        if not l.strip(): continue
        r=json.loads(l); m=maj(r["runs"])
        if m is None: continue
        a=adv(r["entry_id"]); t=ent.get(r["entry_id"],{}).get("files_changed",[])
        (pos if r["label"]=="vulnerable" else neg).setdefault(a,[]).append(
            (bool(m) and loc(r["runs"],t)) if r["label"]=="vulnerable" else bool(m))
    return pos,neg
def boot(g,reps=20000,seed=20261230):
    rng=np.random.default_rng(seed); k=list(g)
    flat=[x for a in k for x in g[a]]
    d=np.array([np.mean([x for j in rng.choice(len(k),len(k),True) for x in g[k[j]]])
                for _ in range(reps)])
    return float(np.mean(flat)),*np.percentile(d,[2.5,97.5])

pos,neg=collect("data/raw/ollama_files.jsonl")

fig,ax=plt.subplots(1,3,figsize=(11.4,3.3))

# (a) 집계 단위에 따른 구간 폭
tp=sum(sum(v) for v in pos.values()); n=sum(len(v) for v in pos.values())
it=(tp/n,*wilson(tp,n,method="wilson"))
ah=[any(v) for v in pos.values()]; k=sum(ah)
ad=(k/len(ah),*wilson(k,len(ah),method="wilson"))
cb=boot(pos)
labs=["item level\n(n = %d scored files)"%n,"cluster bootstrap\n(12 advisories)","advisory level\n(n = 12)"]
vals=[it,cb,ad]; cols=[GREY,BLUE,RED]
for i,((p,lo,hi),c) in enumerate(zip(vals,cols)):
    ax[0].errorbar(p,i,xerr=[[max(0,p-lo)],[max(0,hi-p)]],fmt="o",color=c,
                   capsize=5,ms=7,lw=2)
    ax[0].text(hi+0.03,i,f"width {hi-lo:.2f}",va="center",fontsize=8,color=c)
ax[0].set_yticks(range(3)); ax[0].set_yticklabels(labs,fontsize=8); ax[0].invert_yaxis()
ax[0].set_xlim(0,1.25); ax[0].set_xlabel("Detection rate")
ax[0].set_title("(a) Ignoring clustering triples confidence",fontsize=9.5,loc="left")

# (b) 탐지 vs 오탐
tpv=[it[0],cb[0],ad[0]]
fpn=sum(len(v) for v in neg.values()); fpk=sum(sum(v) for v in neg.values())
fi=(fpk/fpn,*wilson(fpk,fpn,method="wilson")); fb=boot(neg)
fa=[any(v) for v in neg.values()]; fk=sum(fa)
fad=(fk/len(fa),*wilson(fk,len(fa),method="wilson"))
x=np.arange(2); w=0.26
for j,(nm,dd,ff,c) in enumerate([("item",it,fi,GREY),("cluster boot",cb,fb,BLUE),
                                  ("advisory",ad,fad,RED)]):
    ax[1].bar(x+(j-1)*w,[dd[0],ff[0]],w,color=c,label=nm,
              yerr=[[max(0,dd[0]-dd[1]),max(0,ff[0]-ff[1])],
                    [max(0,dd[2]-dd[0]),max(0,ff[2]-ff[0])]],
              capsize=3,error_kw=dict(lw=1))
ax[1].set_xticks(x); ax[1].set_xticklabels(["Detection","False positive"])
ax[1].set_ylim(0,1.15); ax[1].legend(fontsize=7.5,frameon=False,ncol=1,loc="upper left")
ax[1].axhline(1.0,color=RED,lw=0.8,ls=":")
ax[1].text(1.38,1.02,"every clean file flagged",fontsize=7.5,color=RED,ha="right")
ax[1].set_title("(b) llama3.1:8b flags everything",fontsize=9.5,loc="left")

# (c) 통제군 적용률
rows=[json.loads(l) for l in open("data/raw/static_clang.jsonl") if l.strip()]
an=sum(1 for r in rows if r["analysis_status"]=="analyzed")
na=len(rows)-an
h=sum(1 for r in rows if r["analysis_status"]=="analyzed" and r["entry_id"].split("|")[1].endswith(".h"))
ax[2].bar([0],[an],0.5,color=BLUE,label="analyzed (.h only)")
ax[2].bar([0],[na],0.5,bottom=[an],color=GREY,label="not analyzable (.cpp)")
ax[2].set_xlim(-0.7,1.9); ax[2].set_xticks([0]); ax[2].set_xticklabels(["clang --analyze"])
ax[2].set_ylabel("Entries"); ax[2].legend(fontsize=7.5,frameon=False,loc="upper right")
ax[2].text(0,an/2,f"{an}\n({an/len(rows):.0%})",ha="center",va="center",color="white",
           fontweight="bold",fontsize=9)
ax[2].text(0,an+na/2,f"{na}",ha="center",va="center",color="white",fontweight="bold",fontsize=9)
ax[2].text(0.42,len(rows)*0.45,"0 findings\non the analyzed\nsubset",fontsize=8,color=GREY)
ax[2].set_title("(c) The control arm cannot be applied",fontsize=9.5,loc="left")

plt.tight_layout(); plt.savefig("analysis/figure5.png",dpi=300,bbox_inches="tight",facecolor="white")
print(f"item {it}\ncluster {cb}\nadvisory {ad}")
print(f"fpr item {fi} boot {fb} adv {fad}")
print("figure5.png written")
