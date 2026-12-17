# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Research code for **DyG-MF** ("Revisiting Dynamic Graph Clustering via Matrix Factorization", WWW '25 / arXiv:2502.06117): dynamic-graph community detection via matrix factorization over snapshots. The repo has two parallel implementations:

- **MATLAB original** (`Algorithm/`) — the paper's reference code.
- **Python reproduction** (`reproduction/`) — a re-implementation used to reproduce results on synthetic datasets. Console output and the generated report are in Vietnamese (no diacritics).

## Commands

Python (needs numpy, scipy, scikit-learn, pandas; `tabulate` for the markdown report):

```bash
python reproduction/run_experiments.py --tune  # picks r/beta/alpha (beta separately for gen_syn2 and Birth-Death) on validation data, writes results/config.json
python reproduction/run_experiments.py         # exp1-3 on test seeds 0-4, writes results/*.csv + summary_report.md (about 3h15 on a 4-core Kaggle CPU, mostly Birth-Death)
python reproduction/hypotheses.py              # hypotheses H1-H7 on seeds 200-209, writes results/hypotheses/ (--only seu|beta|speed|report)
python -m pytest tests -q                      # unit tests for reproduction/
python make_notebook.py                        # copies reproduction/ and the config into kaggle_dygmf_reproduction.ipynb; run after editing either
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
3. **SEU**: the 16% of nodes (`dynamic_frac`) with the highest Eq. 14 score are updated, landmarks included; all others keep their embedding.
4. **TSMF**: factorize the landmark block, then `C^i = P^i Phi`, `H^i = Psi Q^i` per subset (`n_subsets`, 1 for SYN, 10 for Birth-Death).
5. **BR**: `beta * Tr(F^T L F)` on the normalized bipartite Laplacian of each subset's node-landmark matrix `P^i` (`br="subset"`, from Tuan's version, as in `dyesP.m`); `br="full"` uses all of `C`. Clusters are read from `C` (`read_clusters`).

`variant` selects the ablation: `full`, `no_tsmf`, `no_br`, `no_seu`, `random_seu`, `oracle_seu` (uses true labels, diagnostic only), `prev_seu` (ours, not Eq. 14: cluster-center shift against t-1 only), `norm_seu` (Tuan's Eq. 14 with each term divided by its mean).

Nodes without edges are not landmarks, not counted in the SEU budget, and get label -1. Metrics ignore nodes whose true label is -1.

Main setup: 16% dynamic nodes as in the paper, with a 20% row next to it. SYN graphs keep the edges of nodes that do not move (`edges="keep"`); this was chosen after seeing validation results and confirmed on seeds 200-209. `(sinh lai canh)` datasets resample every edge and stay in the report for comparison.

Known result (seeds 0-4, NMI, 16% / 20% dynamic nodes / `no_seu`): SYN-FIX 90.6 / 99.6 / 99.9, SYN-VAR 76.8 / 85.0 / 99.5, Birth-Death sample 71.8 / 72.7 / 100.0. The paper reports 100, 100 and 99.9 (30K nodes), so only SYN-FIX at 20% matches. The loss comes from SEU, not from the factorization:

- On SYN, Eq. 14 scores nodes moving at t+1 as high as nodes moving at t, so the budget must cover both: 18.75% of nodes for SYN-FIX, 25% for SYN-VAR.
- On Birth-Death, Eq. 14 finds 19% of the changed nodes and scores below random selection (76.9); `norm_seu` reaches 81.6 and `prev_seu` 91.8.
- BR makes no visible difference: `no_br` equals `full` within noise. On Birth-Death every beta scores 100 on the validation snapshot, so beta=0 was picked by the tie rule and BR is off there.

SEU is faster but not more accurate than `no_seu`, unlike the paper. Do not tune on test seeds to hide this, and do not report `prev_seu` or `norm_seu` as the paper's method.

`models.py` also has the `StandardMF` and spectral baselines. `metrics.py`: NMI, NF1 (cdlib definition), ARI, Macro-F1 (Hungarian), modularity. `report.py` builds the report from the CSVs. `hypotheses.py` tests why results deviate, with a frozen config and thresholds fixed in `docs/superpowers/plans/2026-12-16-hypothesis-validation.md`.

### MATLAB (`Algorithm/`)

`esP.m` handles the first snapshot and `dyesP.m` the later ones. `PMI.m`, `standard_MF.m`, `run_experiments.m` and `Initialize3.m` were added by this repo, not by the paper's authors. `Initialization/*.p` are encrypted landmark-selection strategies.

Datasets: `reproduction/dataset.py` generates SYN-FIX (128 nodes, 4 communities) and SYN-VAR (256 nodes, 4 to 8 communities) per Appendix C. `load_birthdeath` reads the 2,394-node Birth-Death sample that `prepare_birthdeath.py` extracts from `Dirth-Death/`. `real_dataset.py` loads the unlabeled Flickr sample. `Dirth-Death/` holds a birth-death benchmark (`*.edges`, `*.comm` per timestep). `Datasets/` holds the two samples; the full Flickr files are not committed.

`Baselines/` holds DYNMOGA (mostly `.p` p-code, not editable) and NE2NMF MATLAB code; other baselines listed in README must be obtained from their authors/repos.

## Source of truth

Numbers come from running the current code (`results/*.csv`, `results/summary_report.md`). Slides in `presentation/` are derived and may be stale: never use them to check, justify or preserve a result.

## Presentation standards
- Slide text is Vietnamese.
- READ DESIGN_SYSTEM.md for presentation slide making rules
