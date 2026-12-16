# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Research code for **DyG-MF** ("Revisiting Dynamic Graph Clustering via Matrix Factorization", WWW '25 / arXiv:2502.06117): dynamic-graph community detection via matrix factorization over snapshots. The repo has two parallel implementations:

- **MATLAB original** (`Algorithm/`) — the paper's reference code.
- **Python reproduction** (`reproduction/`) — a re-implementation used to reproduce results on synthetic datasets. Console output and the generated report are in Vietnamese (no diacritics).

## Commands

Python (needs numpy, scipy, scikit-learn, pandas; `tabulate` for the markdown report):

```bash
python reproduction/run_experiments.py --tune  # picks r/beta/alpha on validation seeds 100-102, writes results/config.json
python reproduction/run_experiments.py         # runs exp1-3 on test seeds 0-4 with that config, writes results/*.csv + summary_report.md
python reproduction/run_experiments.py --followup  # only TSMF vs full-matrix MF and the prev_seu ablation, then the report
python -m pytest tests -q                      # unit tests for reproduction/
```

Run from repo root or anywhere — the script adds the repo root to `sys.path` and imports `reproduction.*` as a package.

MATLAB (from the repo root; the script calls `addpath(genpath(pwd))`, so `Baselines/DYNMOGA/gen_syn2.m` must be reachable):

```matlab
run('Algorithm/run_experiments.m')
```

Tests for `reproduction/` live in `tests/`.

## Architecture

### Python (`reproduction/`)

Follows the paper, not the MATLAB code. Design, and the list of points the paper leaves open: `docs/superpowers/specs/2026-12-16-dygmf-faithful-reproduction-design.md`.

Model: `M_t ~ C_t H_t` with `C >= 0`, rows of `C` summing to 1, `H >= 0`. `C` and `H` are kept for every node across snapshots. Per snapshot (`dygmf.py`, `DyGMF.fit_predict`):

1. PPMI matrix (`models.compute_ppmi`, window 2).
2. Landmarks, 50% of nodes, re-selected every snapshot by K-means on current + previous PPMI (`landmarks.select_landmarks`, Eq. 6-7).
3. **SEU**: the 16% of nodes with the highest Eq. 14 score are updated, landmarks included; all others keep their embedding.
4. **TSMF**: factorize the landmark block, then `C^i = P^i Phi`, `H^i = Psi Q^i` per subset (`n_subsets`, 1 for SYN).
5. **BR**: `beta * Tr(F^T L F)` on the normalized bipartite Laplacian of `C`. Clusters are read from `C` (`read_clusters`).

`variant` selects the ablation: `full`, `no_tsmf`, `no_br`, `no_seu`, `random_seu`, `oracle_seu` (uses true labels, diagnostic only), `prev_seu` (ours, not Eq. 14: cluster-center shift against t-1 only).

Known result: without SEU the model matches the paper on SYN (NMI ~100); with SEU it reaches ~66-69, because Eq. 14 finds only 45-64% of the nodes that switch community. The structural term is mostly edge noise and the t+1 window also flags nodes that have not moved yet; `prev_seu` drops both and reaches ~100 / 97. Do not tune on test seeds to hide this, and do not report `prev_seu` as the paper's method.

`models.py` also has the `StandardMF` and spectral baselines. `metrics.py`: NMI, NF1 (cdlib definition), ARI, Macro-F1 (Hungarian), modularity. `report.py` builds the report from the CSVs.

### MATLAB (`Algorithm/`)

`esP.m` handles the first snapshot and `dyesP.m` the later ones. `PMI.m`, `standard_MF.m`, `run_experiments.m` and `Initialize3.m` were added by this repo, not by the paper's authors. `Initialization/*.p` are encrypted landmark-selection strategies.

Datasets: `reproduction/dataset.py` generates SYN-FIX (128 nodes, 4 communities) and SYN-VAR (256 nodes, 4 to 8 communities) per Appendix C. `real_dataset.py` loads the unlabeled Flickr sample. `Dirth-Death/` holds a birth-death benchmark (`*.edges`, `*.comm` per timestep). `Datasets/` is a placeholder for real-world data (not committed).

`Baselines/` holds DYNMOGA (mostly `.p` p-code, not editable) and NE2NMF MATLAB code; other baselines listed in README must be obtained from their authors/repos.

## Source of truth

Numbers come from running the current code (`results/*.csv`, `results/summary_report.md`). Slides in `presentation/` are derived and may be stale: never use them to check, justify or preserve a result.

## Presentation standards
- Slide text is Vietnamese.
- READ DESIGN_SYSTEM.md for presentation slide making rules
