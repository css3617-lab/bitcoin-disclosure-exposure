import json, collections, numpy as np
U="/mnt/user-data/uploads/Open-Source LLM"
E={e["id"]:e for e in json.load(open(f"{U}/data/entries.json",encoding="utf-8"))}
R=[]
for line in open(f"{U}/data/raw/ollama20b_files.jsonl",encoding="utf-8"):
    line=line.strip()
    if line: R.append(json.loads(line))

def majority(runs):
    """절단되지 않은 런의 다수결. 유효 런이 없으면 None."""
    v=[x.get("verdict") for x in runs if not x.get("truncated") and x.get("verdict")]
    if not v: return None
    return collections.Counter(v).most_common(1)[0][0]

rows=[]
for r in R:
    eid=r.get("entry_id") or r.get("id"); e=E.get(eid,{})
    runs=r.get("runs",[])
    ntr=sum(1 for x in runs if x.get("truncated"))
    rows.append(dict(id=eid, cve=e.get("cve_id"), label=e.get("label"),
                     path=e.get("path"), L=len(e.get("code","")),
                     ntr=ntr, n=len(runs), verdict=majority(runs),
                     hit=any((not x.get("truncated")) and x.get("verdict")=="VULNERABLE"
                             and (x.get("file") or "").split("-")[-1] in (e.get("path") or "")
                             for x in runs)))

print("=== 절단과 라벨의 관계 ===")
tab=collections.Counter((r["label"], r["ntr"]>r["n"]/2) for r in rows)
for lab in ("vulnerable","clean"):
    t=tab[(lab,True)]; f=tab[(lab,False)]
    print(f"  {lab:11s} 대부분절단 {t:3d}  정상 {f:3d}   절단비율 {t/(t+f):.3f}")

pos=[r for r in rows if r["label"]=="vulnerable"]
neg=[r for r in rows if r["label"]=="clean"]
def rate(sub, want):
    v=[r for r in sub if r["verdict"] is not None]
    if not v: return None
    return sum(1 for r in v if r["verdict"]==want)/len(v), len(v)

print("\n=== 유효 응답만으로 본 비율 ===")
for name, sub, want in (("탐지(양성)",pos,"VULNERABLE"), ("오탐(음성)",neg,"VULNERABLE")):
    res=rate(sub,want)
    print(f"  {name}: {res[0]:.3f}  (유효 {res[1]}건)")

print("\n=== 절단을 비탐지로 처리할 때 ===")
print(f"  탐지 {sum(1 for r in pos if r['verdict']=='VULNERABLE')/len(pos):.3f}")
print(f"  오탐 {sum(1 for r in neg if r['verdict']=='VULNERABLE')/len(neg):.3f}")

print("\n=== 권고 단위 (유효 응답 있는 항목만) ===")
adv=collections.defaultdict(list)
for r in pos:
    if r["verdict"] is not None: adv[r["cve"]].append(r["verdict"]=="VULNERABLE")
det=sum(1 for k,v in adv.items() if any(v))
print(f"  권고 {len(adv)}건 중 {det}건 탐지 = {det/len(adv):.3f}")
json.dump(rows, open("rows20.json","w"), ensure_ascii=False)
