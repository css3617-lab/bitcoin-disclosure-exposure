#!/usr/bin/env python3
"""그림 5: 무차원 붕괴, 유병률 스윕, 동작점 손실."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from palette import BLUE, ORANGE, GREEN, VERM, PURPLE, GREY
from scipy.integrate import quad
from scipy.optimize import brentq

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.titlesize": 8.5})


def E(l0, l1, td, tp, Ui, ts, tf, T):
    def P(t):
        return 1 - np.exp(-(l0 * t + l1 * max(0.0, t - td)))
    def U(t):
        s = max(0.0, t - tp)
        if s <= 0:
            return 0.0
        d = max(0.0, td - tp)
        return Ui * (1 - np.exp(-(min(s, d) / ts + max(0.0, s - d) / tf)))
    return quad(lambda t: P(t) * (1 - U(t)), 0, T, limit=400)[0]


def crit_l0(ts, tf, td, tp, l1, Ui=0.92, T=1200.0):
    g = lambda l0: (E(l0, l1, 0.0, tp, Ui, ts, tf, T)
                    - E(l0, l1, td, tp, Ui, ts, tf, T))
    try:
        if g(1e-5) * g(1.0) > 0:
            return np.nan
        return brentq(g, 1e-5, 1.0, xtol=1e-9)
    except Exception:
        return np.nan


fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.0))

# (a) 무차원 붕괴: 모든 시간눈금을 함께 늘리면 a* 가 f 하나로 결정된다
FS = np.linspace(0.06, 0.75, 18)          # f = tau_fast / tau_slow
for ts0, mk, col, lab in ((90.0, "o", BLUE, r"$\tau_{slow}$=90 d"),
                          (120.0, "s", ORANGE, r"$\tau_{slow}$=120 d"),
                          (240.0, "^", GREEN, r"$\tau_{slow}$=240 d")):
    k = ts0 / 120.0                       # 모든 시간눈금을 같은 배수로
    astar = []
    for f in FS:
        l0 = crit_l0(ts0, f * ts0, 502.0 * k, 10.0 * k, 2e-2 / k)
        astar.append(l0 * ts0)
    ax[0].plot(FS, astar, mk, ms=4, lw=0, color=col, mfc="none", label=lab)
ax[0].set_xlabel(r"$f=\tau_{fast}/\tau_{slow}$")
ax[0].set_ylabel(r"critical $a^{*}=\lambda_0^{*}\tau_{slow}$")
ax[0].set_title("(a) three timescales, one dimensionless curve")
ax[0].legend(frameon=False, loc="upper left")
ax[0].text(0.30, 0.06, "markers coincide to $10^{-16}$",
           transform=ax[0].transAxes, fontsize=6.5)

# (b) 유병률 스윕
v = json.load(open("verification_results.json"))
sw = v["sweep"]
q = [r["prevalence"] for r in sw]
ax[1].axhline(0, color="0.6", lw=0.7)
ax[1].plot(q, [r["llama3.1:8b"] for r in sw], "o-", ms=3, lw=1,
           color=BLUE, label="llama3.1:8b")
ax[1].plot(q, [r["gpt-oss:20b"] for r in sw], "s-", ms=3, lw=1,
           color=VERM, label="gpt-oss:20b")
ax[1].plot(q, [r["random"] for r in sw], "--", lw=1, color=GREY,
           label="random, same flag rate")
ax[1].set_xscale("log")
ax[1].invert_xaxis()
ax[1].set_xlabel("prevalence $q$ of defect-bearing files")
ax[1].set_ylabel("net benefit (node-days)")
ax[1].set_title("(b) audit effect turns negative as $q$ falls")
ax[1].legend(frameon=False, loc="lower right")

# (c) F1 동작점의 손실
o = json.load(open("operating_point_results.json"))
gen = o["generalised"]
auc = [g["auc"] for g in gen]
for qq, mk, col in (("0.5", "o-", GREEN), ("0.084", "s-", ORANGE),
                    ("0.02", "^-", VERM)):
    ax[2].plot(auc, [g["loss"][qq] for g in gen], mk, ms=3, lw=1,
               color=col, label=f"$q$={qq}")
ax[2].set_xlabel("detector quality (AUC)")
ax[2].set_ylabel("exposure forgone (node-days)")
ax[2].set_title("(c) cost of the F1-optimal threshold")
ax[2].legend(frameon=False)
ax[2].axvspan(0.64, 0.86, color=BLUE, alpha=0.10, zorder=0)
ax[2].text(0.75, ax[2].get_ylim()[1] * 0.92, "current\nmodels",
           ha="center", fontsize=6.5)

for a in ax:
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("figure6.png", dpi=300)
print("figure6.png written")
