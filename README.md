# Rediscovery–Upgrade Trade-off in Bitcoin Core Disclosure Policy

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25815592.svg)](https://doi.org/10.5281/zenodo.25815592)

Replication package for:

> Cho S, Kong J. *A Competing-Hazard Model of the Rediscovery–Upgrade Trade-off in
> Bitcoin Core Disclosure Policy, with a Measured Audit Arm and an Identifiability
> Bound.* Submitted to Computer Modeling in Engineering & Sciences.

## What this contains

| Path | Contents |
|---|---|
| `scripts/` | Corpus collection, fix-commit resolution, entry construction, audit and scoring |
| `analysis/` | Exposure model, phase boundary, power analysis, clustering, figure generation |
| `prompts/` | The audit prompt, fixed before any run, and its redacted variant |
| `data/corpus_manifest.csv` | 244 entries: CVE, label, path, fix and parent commit, SHA-256 of the exact file content |
| `data/ollama_files.jsonl` | 1220 model responses (llama3.1:8b, 5 runs per entry) |
| `data/ollama20b_files.jsonl` | 1220 model responses (gpt-oss:20b, 5 runs per entry, 16384-token limit) |
| `data/static_clang.jsonl` | Static analysis control arm, with per-entry analysed / not-analysable status |
| `data/summary.json`, `data/analysis_results.json` | Scored rates and fitted model outputs |
| `figures/` | The five figures as published |
| `data/verification_results.json` | Audit effect from Eq. (10): precision by prevalence, break-even, random-tagger baseline |
| `data/decision_results.json` | Probability that early disclosure reduces exposure, swept over the true hazard |
| `data/sensitivity_results.json` | Critical rediscovery hazard across the nominal-parameter ranges |
| `data/simulate_results.json` | 200k-node discrete-event validation and the detection-lagged coupling sweep |
| `data/operating_point_results.json` | Measured ROC (AUC 0.503) and the exposure-optimal threshold family |
| `data/dimensionless_results.json` | Numerical confirmation of the scale law and of the boundary collapse |
| `data/global_sa_results.json` | Solver convergence study and Sobol indices with bootstrap intervals |
| `data/audit_uncertainty_results.json` | Triage-cost parameter sweep and the propagated gap against a random tagger |

## What this does not contain

Source files are **not** redistributed. The manifest gives the upstream repository,
the fix commit, the parent commit and a SHA-256 of the exact bytes that were presented
to each arm, so the corpus can be rebuilt from the public Bitcoin Core history and
verified byte-for-byte:

```bash
git clone https://github.com/bitcoin/bitcoin data/bitcoin
python scripts/build_entries.py --repo data/bitcoin \
       --advisories data/fix_assignments.json --out data/entries.json
python scripts/verify_manifest.py          # checks every SHA-256 against the manifest
```

Every defect in the corpus was publicly disclosed and patched before this work began.
No exploit code was written, requested or released. No experiment contacted a live network.

## Reproducing

```bash
pip install -r requirements.txt
ollama pull llama3.1:8b
OLLAMA_MODEL=llama3.1:8b python scripts/run_audit.py --arm ollama --max-tokens 4096
OLLAMA_MODEL=gpt-oss:20b python scripts/run_audit.py --arm ollama --max-tokens 16384
python scripts/run_static.py
python scripts/score.py
python analysis/cluster.py          # advisory-level and cluster bootstrap intervals
python analysis/score_20b.py        # gpt-oss:20b scoring and truncation diagnostics
python analysis/paired_20b.py       # matched-pair McNemar test
python analysis/phase.py            # phase boundary of Eq. (7)
python analysis/verification.py     # triage-cost term, prevalence sweep, random baseline
python analysis/sensitivity.py      # one-at-a-time sensitivity of the boundary
python analysis/simulate.py         # discrete-event validation and coupled-upgrade run (4 cores)
python analysis/operating_point.py  # ROC, exposure-optimal vs F1-optimal threshold
python analysis/dimensionless.py    # scale law and the six dimensionless groups
python analysis/global_sa.py 4096   # solver convergence and Sobol indices with bootstrap CIs
python analysis/audit_uncertainty.py # cost-parameter sweep and measurement-uncertainty propagation
python analysis/fig_model.py        # Figure 5: collapse, prevalence sweep, operating-point cost
python analysis/decision.py         # P(early disclosure helps) under joint uncertainty
python analysis/power.py            # McNemar power curve
python analysis/make_figs.py
```

Hardware used: 2 x NVIDIA RTX 3090 (24 GB), Ollama 0.40.26.

## Known limitations recorded here, not only in the paper

- The 122 positive entries come from 12 advisories; one advisory supplies 49% of them.
  Item-level intervals assume an independence that does not hold. Use the advisory-level
  or cluster-bootstrap figures in `analysis/cluster.py`.
- The static control arm parsed 52 of 122 entries (all `.h`); every `.cpp` failed for want
  of generated configuration headers. `run_static.py` records this as `not_analyzable`,
  never as a clean verdict.
- The gpt-oss:20b arm truncates 13.9% of responses, and truncation tracks input length
  (median 60027 vs 9330 characters, Mann-Whitney p = 1.6e-14). It is reported because the
  missingness is balanced across labels (15 of 122 on each side), so it cannot move detection
  and false positives in opposite directions. Scoring truncated responses as non-detections
  instead of excluding them changes detection 0.375 -> 0.369 and false positives 0.390 -> 0.377.
- The four nominal model parameters are assumed, not fitted. `analysis/sensitivity.py` sweeps
  every one of them; the post-advisory adoption time and the adoption ceiling move the boundary
  most, and the identifiability conclusion does not survive parts of their ranges.
- The gap between the 20B arm and a random tagger with the same flag rate is -0.63 node-days
  with a 95% interval of [-8.49, +6.56] once the measured rates are resampled by advisory.
  Read that as indistinguishable, not as worse than chance.
- A Sobol run at a base sample of 256 returned a negative first-order index, which is
  estimator noise. Use 4096 or above; the shipped results do.
- Neither model arm separates vulnerable from patched code. llama3.1:8b flags every clean
  file; gpt-oss:20b has a detection rate (0.375) statistically indistinguishable from its
  false positive rate (0.390), and on 51 matched pairs only 3 of 10 discordant pairs run in
  the correct direction. Do not read either detection rate as a capability figure without
  its matched false positive rate.

## Citation

Cite the concept DOI, which always resolves to the newest version:

```
Cho S, Kong J. Rediscovery-upgrade trade-off in Bitcoin Core disclosure policy:
replication package. Zenodo; 2026. doi:10.5281/zenodo.25815592
```

## License

Code in `scripts/` and `analysis/`: MIT (see `LICENSE`).
Data files in `data/`: CC BY 4.0. Advisory metadata is derived from the Bitcoin Core
published advisory index and the CVE record.
