import json, collections, numpy as np
from scipy.stats import binomtest
rows=json.load(open("rows20.json",encoding="utf-8"))
# 같은 파일의 취약/수정 짝을 맞춘다
by=collections.defaultdict(dict)
for r in rows:
    key=(r["cve"], r["path"])
    by[key][r["label"]]=r
pairs=[(v["vulnerable"],v["clean"]) for v in by.values()
       if "vulnerable" in v and "clean" in v
       and v["vulnerable"]["verdict"] and v["clean"]["verdict"]]
print(f"유효 매칭쌍 {len(pairs)}건")
a=b=c=d=0
for p,n in pairs:
    pv=p["verdict"]=="VULNERABLE"; nv=n["verdict"]=="VULNERABLE"
    if pv and not nv: a+=1          # 올바르게 구분
    elif not pv and nv: b+=1        # 거꾸로
    elif pv and nv: c+=1            # 둘 다 취약
    else: d+=1                      # 둘 다 깨끗
print(f"  취약만 양성 {a}   수정본만 양성 {b}   둘다 양성 {c}   둘다 음성 {d}")
if a+b:
    r=binomtest(a, a+b, 0.5)
    print(f"  McNemar(정확) p={r.pvalue:.3f}   불일치쌍 {a+b}건 중 올바른 방향 {a}건")
    print(f"  95% CI {r.proportion_ci(0.95).low:.3f}–{r.proportion_ci(0.95).high:.3f} (0.5 포함 여부가 관건)")

def cboot(groups, reps=20000, seed=20261231):
    rng=np.random.default_rng(seed); keys=list(groups)
    flat=[x for k in keys for x in groups[k]]
    draws=np.empty(reps)
    for i in range(reps):
        pick=rng.choice(len(keys), size=len(keys), replace=True)
        v=[x for j in pick for x in groups[keys[j]]]
        draws[i]=np.mean(v) if v else np.nan
    lo,hi=np.nanpercentile(draws,[2.5,97.5])
    return float(np.mean(flat)), float(lo), float(hi)

for lab,name in (("vulnerable","탐지"),("clean","오탐")):
    g=collections.defaultdict(list)
    for r in rows:
        if r["label"]==lab and r["verdict"]:
            g[r["cve"]].append(r["verdict"]=="VULNERABLE")
    pt,lo,hi=cboot(g)
    print(f"{name} 군집부트스트랩 {pt:.3f} [{lo:.3f}, {hi:.3f}]  (권고 {len(g)}건)")
