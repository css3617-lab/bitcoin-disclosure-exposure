#!/usr/bin/env python3
"""검증 비용을 노출 모형에 넣는다.

기계 보조 감사는 패치 지연을 줄이지만, 오탐을 사람이 걸러야 하므로
분류 지연을 더한다. 정밀도가 낮을수록 이 지연이 커진다. 그래서
감사 도구의 순이익은 정밀도의 함수이고, 손익분기 정밀도가 존재한다.
이 스크립트가 그 경계를 계산한다.
"""
import json
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

# 명목 모수. 적합값이 아니라 가정값이며, sensitivity.py 가 폭을 준다.
NOM = dict(lam0=1.5e-3, lam1=2.0e-2, Ui=0.92, ts=120.0, tf=30.0, T=1200.0)
TAU_SCAN = 1.0      # 기계 주사 자체에 드는 시간(일)
TAU_BASE = 45.0     # 사람 감사만으로 결함을 찾아 패치가 나오기까지(일)
RHO = 4.0           # 검토자 처리량(보고서/일)

# 배치 유병률. 벤치마크는 양성:음성을 1:1 로 맞추지만 실제 코드베이스는
# 그렇지 않다. Bitcoin Core src 의 .cpp/.h 는 1450 개이고, 코퍼스가
# 담은 결함 보유 파일은 122 개다.
N_FILES = 1450
N_DEFECT_FILES = 122
PREV_DEPLOY = N_DEFECT_FILES / N_FILES
PREV_BENCH = 0.5


def precision_at(recall, fpr, prevalence):
    """유병률이 주어졌을 때의 정밀도. 벤치마크 정밀도와 다르다."""
    tp = recall * prevalence
    fp = fpr * (1.0 - prevalence)
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0


def P(t, l0, l1, td):
    return 1 - np.exp(-(l0 * t + l1 * max(0.0, t - td)))


def U(t, Ui, ts, tf, td, tp):
    s = max(0.0, t - tp)
    if s <= 0:
        return 0.0
    d = max(0.0, td - tp)
    return Ui * (1 - np.exp(-(min(s, d) / ts + max(0.0, s - d) / tf)))


def E(tp, td, p=NOM):
    """식 (4). 패치 지연 tp 아래의 기대 노출(노드-일)."""
    f = lambda t: P(t, p["lam0"], p["lam1"], td) * (
        1 - U(t, p["Ui"], p["ts"], p["tf"], td, tp))
    return quad(f, 0, p["T"], limit=400)[0]


def tau_patch(precision, recall, rho=RHO, tau_scan=TAU_SCAN, tau_base=TAU_BASE):
    """기계 보조 경로의 실효 패치 지연.

    참 결함 하나에 도달하려면 1/precision 건의 보고서를 읽어야 하고,
    그 분류에 (1/precision)/rho 일이 걸린다. 도구가 결함을 놓쳐도
    그 시간은 이미 쓰였으므로, 놓친 몫은 분류 시간에 더해 기존
    감사 시간을 다시 치른다. 검토자가 한 사람이라는 제약이 여기 들어간다.
    """
    if precision <= 0:
        return np.inf
    tau_triage = (1.0 / precision) / rho
    hit = tau_scan + tau_triage
    # 놓친 경우에도 분류 시간은 이미 쓰였고, 그 뒤에 기존 감사가 돈다.
    # 검토자는 한 사람이므로 두 경로를 동시에 갈 수 없다.
    miss = hit + tau_base
    return recall * hit + (1.0 - recall) * miss


def net_benefit(precision, recall, td=0.0, p=NOM):
    """감사 도구의 노출 감소분. 양수면 방어 측에 이득."""
    return E(TAU_BASE, td, p) - E(tau_patch(precision, recall), td, p)


def breakeven_precision(recall, td=0.0, p=NOM):
    """순이익이 0 이 되는 정밀도."""
    f = lambda x: net_benefit(x, recall, td, p)
    if f(0.999) < 0:
        return np.nan
    lo = 1e-4
    if f(lo) > 0:
        return lo
    return brentq(f, lo, 0.999, xtol=1e-5)


if __name__ == "__main__":
    print("=" * 70)
    print("검증 비용을 넣은 감사 도구의 순이익")
    print(f"명목: tau_base={TAU_BASE}일, 주사={TAU_SCAN}일, 처리량={RHO}건/일")
    print("=" * 70)
    print(f"배치 유병률 {PREV_DEPLOY:.4f}  (결함파일 {N_DEFECT_FILES} / 소스 {N_FILES})")
    print("=" * 70)
    arms = [("llama3.1:8b", 0.256, 1.000), ("gpt-oss:20b", 0.375, 0.390)]
    print(f"{'팔':14s} {'벤치 정밀도':>12} {'배치 정밀도':>12} {'배치 보고서/참':>14}")
    for name, rec, fpr in arms:
        pb = precision_at(rec, fpr, PREV_BENCH)
        pd = precision_at(rec, fpr, PREV_DEPLOY)
        print(f"{name:14s} {pb:12.3f} {pd:12.5f} {1/pd:14.0f}")
    print("-" * 70)
    meas = [(n, precision_at(r, f, PREV_DEPLOY), r) for n, r, f in arms]
    rows = []
    for name, prec, rec in meas:
        tp = tau_patch(prec, rec)
        nb = net_benefit(prec, rec)
        print(f"{name:14s} 정밀도 {prec:.3f} 재현율 {rec:.3f} "
              f"→ 실효지연 {tp:6.1f}일  순이익 {nb:+8.1f} 노드-일")
        rows.append(dict(arm=name, precision=prec, recall=rec,
                         tau_eff=tp, net=nb))
    print("-" * 70)
    print(f"{'재현율':>8} {'손익분기 정밀도':>18} {'필요 보고서/참결함':>20}")
    bes = []
    for rec in (0.2, 0.3, 0.4, 0.5, 0.7, 0.9):
        b = breakeven_precision(rec)
        print(f"{rec:8.2f} {b:18.3f} {1/b:20.1f}")
        bes.append(dict(recall=rec, breakeven=float(b)))
    json.dump(dict(nominal=NOM, tau_base=TAU_BASE, rho=RHO,
                   arms=rows, breakeven=bes),
              open("verification_results.json", "w"), indent=1)

    # --- 무작위 기준선과의 비교 ---------------------------------------
    # 탐지율과 오탐률이 같은 모델은 라벨 정보를 담지 않는다. 같은 비율로
    # 무작위 표시하는 태거와 견주어야 도구가 보탠 것이 보인다.
    print("-" * 70)
    print("유병률 스윕: 순이익 부호가 어디서 뒤집히는가 (노드-일)")
    print(f"{'유병률':>8} {'8B':>10} {'20B':>10} {'무작위(20B율)':>14}")
    sweep = []
    for prev in (0.5, 0.25, 0.10, 0.0841, 0.05, 0.02, 0.01, 0.005):
        row = {"prevalence": prev}
        out = []
        for name, rec, fpr in arms:
            pr = precision_at(rec, fpr, prev)
            nb = net_benefit(pr, rec)
            row[name] = nb
            out.append(nb)
        flag = 0.375 * prev + 0.390 * (1 - prev)   # 20B 와 같은 표시 비율
        nb_rand = net_benefit(precision_at(flag, flag, prev), flag)
        row["random"] = nb_rand
        print(f"{prev:8.4f} {out[0]:10.1f} {out[1]:10.1f} {nb_rand:14.1f}")
        sweep.append(row)
    print("-" * 70)
    print("20B 가 같은 표시 비율의 무작위 태거를 넘는가:")
    for r in sweep:
        d = r["gpt-oss:20b"] - r["random"]
        print(f"  유병률 {r['prevalence']:.4f}  차이 {d:+.2f} 노드-일")
    json.dump(dict(nominal=NOM, tau_base=TAU_BASE, rho=RHO,
                   n_files=N_FILES, n_defect_files=N_DEFECT_FILES,
                   prevalence_deploy=PREV_DEPLOY,
                   arms=rows, breakeven=bes, sweep=sweep),
              open("verification_results.json", "w"), indent=1)
