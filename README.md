# Rediscovery–Upgrade Trade-off in Bitcoin Core Disclosure Policy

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
| `data/static_clang.jsonl` | Static analysis control arm, with per-entry analysed / not-analysable status |
| `data/summary.json`, `data/analysis_results.json` | Scored rates and fitted model outputs |
| `figures/` | The four figures as published |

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
python scripts/run_static.py
python scripts/score.py
python analysis/cluster.py          # advisory-level and cluster bootstrap intervals
python analysis/phase.py            # phase boundary of Eq. (7)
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
- A second model arm (gpt-oss:20b) is withheld: its responses truncate non-randomly with
  input length. It will be added when a non-truncated run completes.

## License

Code in `scripts/` and `analysis/`: MIT (see `LICENSE`).
Data files in `data/`: CC BY 4.0. Advisory metadata is derived from the Bitcoin Core
published advisory index and the CVE record.
