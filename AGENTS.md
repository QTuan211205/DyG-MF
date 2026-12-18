# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Research code for **DyG-MF** ("Revisiting Dynamic Graph Clustering via Matrix Factorization", WWW '25 / arXiv:2502.06117): dynamic-graph community detection via matrix factorization over snapshots. The repo has two parallel implementations:

- **MATLAB original** (`matlab/Algorithm/`) — the paper's reference code.
- **Python reproduction** (`reproduction/`) — a re-implementation used to reproduce results on synthetic datasets. Console output and the generated report are in Vietnamese (no diacritics).

## Commands

Python (needs numpy, scipy, scikit-learn, pandas; `tabulate` for the markdown report):

```bash
python reproduction/run_experiments.py --tune  # picks r on validation seeds (tune.py; beta=20 and br="subset_c" follow the paper), writes results/config.json and tuning.csv
python reproduction/run_experiments.py         # exp1-3 on test seeds 0-4, writes results/*.csv + summary_report.md (about 3h15 on a 4-core Kaggle CPU, mostly Birth-Death)
python reproduction/noise.py                   # BR with 0-30% noisy edges (H8) on seeds 300-309, writes results/noise.csv (about 16 min on Kaggle)
python reproduction/improve.py                 # our SEU changes and BR vs readout (H9-H13), seeds 300-319, writes results/improve_*.csv (about 25 min SYN, 30 min Birth-Death on Kaggle; --only syn|readout|birthdeath)
python reproduction/hypotheses.py              # hypotheses H1-H7 on seeds 200-209, writes results/hypotheses/ (--only seu|beta|speed|report)
python -m pytest tests -q                      # unit tests for reproduction/
python scripts/make_notebook.py                # copies reproduction/ and the config into notebooks/kaggle_dygmf_reproduction.ipynb; run after editing either
python scripts/run_birthdeath_8k.py --generate DIR                # 8,000-node Birth-Death graph from the authors' generator (Linux only)
python scripts/run_birthdeath_8k.py --data DIR --method "DyG-MF"  # one-seed pilot on that graph, writes results/birthdeath_8k/
```

Run from repo root or anywhere — the script adds the repo root to `sys.path` and imports `reproduction.*` as a package.

MATLAB (from the repo root; the script calls `addpath(genpath(pwd))`, so `matlab/Baselines/DYNMOGA/gen_syn2.m` must be reachable):

```matlab
run('matlab/Algorithm/run_experiments.m')
```

Tests for `reproduction/` live in `tests/`.

## Running experiments: Kaggle MCP

Experiments run on Kaggle through the Kaggle MCP server (`mcp__kaggle__*`), not on the local machine. Run locally only unit tests, small smoke tests and timing probes.

Before every run:

1. **Estimate the run time.** Use `Step_s` in `results/runs.csv` for the closest N and method, or time a small probe, then multiply by snapshots x methods x seeds. Say what the estimate is based on. A Kaggle CPU session took about 4x as long as a probe on the local machine with the same number of parallel jobs. Cost grows about 8x when N doubles on dense matrices.
2. **Check the quota.** Call `get_accelerator_quota` for the weekly GPU/TPU hours used and left. It does not cover CPU sessions: for those, compare the estimate with the 12-hour session limit and count the notebooks already running.
3. **Compare the two and tell the user** the estimate, the quota left and the session limit. Start only if the estimate fits with about 30% to spare. If it does not, split the run by method or seed, reduce it, or ask the user.

The code is numpy/scipy and runs on CPU only, so keep `enableGpu` false: a GPU session would spend quota with no speedup.

When running:

- Keep notebooks private (`isPrivate: true`). Check that the code on Kaggle matches the local files, by hash, before a long run.
- Attach the output of another notebook with `kernelDataSources`; the `kernelDataSourcesSetter` field is ignored.
- Print scores after each snapshot: the log is empty while a session runs, but an interrupted run keeps what was printed.
- Afterwards download the CSVs and add the runs to `results/runs.csv` with `Where` = `Kaggle`.

## Architecture

### Python (`reproduction/`)

Follows the paper, not the MATLAB code. Design, and the list of points the paper leaves open: `docs/superpowers/specs/2026-12-16-dygmf-faithful-reproduction-design.md`.

Model: `M_t ~ C_t H_t` with `C >= 0`, rows of `C` summing to 1, `H >= 0`. `C` and `H` are kept for every node across snapshots. Per snapshot (`dygmf.py`, `DyGMF.fit_predict`):

1. PPMI matrix (`models.compute_ppmi`, window 2).
2. Landmarks, 50% of nodes, re-selected every snapshot by K-means on current + previous PPMI (`landmarks.select_landmarks`, Eq. 6-7).
3. **SEU**: the 16% of nodes (`dynamic_frac`) with the highest Eq. 14 score are updated, landmarks included; all others keep their embedding.
4. **TSMF**: factorize the landmark block, then `C^i = P^i Phi`, `H^i = Psi Q^i` per subset (`n_subsets`, 1 for SYN, 10 for Birth-Death).
5. **BR**: `beta * Tr(F^T L F)` on the normalized bipartite Laplacian of each subset's node-landmark matrix `P^i` (`br="subset"`, the default, from Tuan's version, as in `dyesP.m`). `br="subset_c"` uses each subset's `C^i` (Theorem 2-3; used by the 8K pilot), `br="full"` all of `C`. Clusters are read from `C` (`read_clusters`).

`variant` selects the ablation: `full`, `no_tsmf`, `no_br`, `no_seu`, `random_seu`, `oracle_seu` (uses true labels, diagnostic only), `prev_seu` (ours, not Eq. 14: cluster-center shift against t-1 only), `norm_seu` (Tuan's Eq. 14 with each term divided by its mean).

Three more options are ours, with defaults that follow the paper: `seu_space="ppmi"` (Eq. 14 on PPMI instead of adjacency), `init="compact"` (low-rank first snapshot, dynamic landmarks restarted each step), `readout="kmeans"` (K-means on `C`, as in `dyesP.m`).

Nodes without edges are not landmarks, not counted in the SEU budget, and get label -1. Metrics ignore nodes whose true label is -1.

Seeds: 100-102 for tuning, 0-4 for test, 200-209 (H1-H7) and 300-309 (H8-H11, H13) and 310-319 (H12) for confirming hypotheses. Tune only on 100-102. The parameters of the 8K pilot were also fixed before seeing any score; do not retune on it.

Main setup: 16% dynamic nodes as in the paper, with a 20% row next to it. SYN graphs keep the edges of nodes that do not move (`edges="keep"`); this was chosen after seeing validation results and confirmed on seeds 200-209. `(sinh lai canh)` datasets resample every edge and stay in the report for comparison.

Known result (seeds 0-4, NMI):

| | 16% dynamic | 20% dynamic | `no_seu` | Paper |
|---|---|---|---|---|
| SYN-FIX | 90.6 | 99.6 | 99.9 | 100 |
| SYN-VAR | 76.8 | 85.0 | 99.5 | 100 |
| Birth-Death sample | 71.8 | 72.7 | 100.0 | 99.9 (30K nodes, not comparable) |

`docs/findings.md` has the evidence and limits of each finding, and the claims that are not confirmed. Check it before stating a conclusion. Main points:

- The loss comes from SEU (Eq. 14), not from the factorization. SEU is faster but not more accurate than `no_seu`, unlike the paper.
- On SYN, Eq. 14 scores nodes moving at t+1 as high as nodes moving at t, so the budget must cover both: 18.75% of nodes for SYN-FIX, 25% for SYN-VAR.
- On the Birth-Death sample, Eq. 14 finds 19% of the changed nodes and scores below random selection (76.9); `norm_seu` reaches 81.6 and `prev_seu` 91.8.
- The Birth-Death sample has no edges between labeled communities, so connected components alone give NMI 100. The 100 of `no_seu` there does not show that the factorization is good.
- Step 3 (`results/improve_*.csv`): Eq. 14 on PPMI without t+1 gains 7-35 points over the paper's version on SYN and reaches 97.6 on the Birth-Death sample (one graph). `init="compact"` helps on SYN-VAR and gen_syn2 but lowers Birth-Death. No SEU version reliably beats `no_seu` (H13 failed).
- H12 passed because of the bipartite readout, not the BR term: do not cite it as evidence for BR.
- Do not claim that BR has no effect. `no_br` is close to `full` on SYN, also with 5-30% noisy edges (H8 failed, `results/noise.csv`). But the paper tests noise on Birth-Death-30K and Dublin, and our `no_br` still reads clusters with the bi-clustering singular vectors. On Birth-Death every beta tied at 100 on the validation snapshot, so beta=0 was picked by the tie rule and BR is off.

Do not tune on test seeds to hide the gap to the paper, and do not report `prev_seu` or `norm_seu` as the paper's method.

`models.py` also has the `StandardMF` and spectral baselines. `metrics.py`: NMI, NF1 (cdlib definition), ARI, Macro-F1 (Hungarian), modularity. `report.py` builds the report from the CSVs. `hypotheses.py` tests why results deviate, with a frozen config (`br="full"`, not `results/config.json`) and thresholds fixed in `docs/superpowers/plans/2026-12-16-hypothesis-validation.md`.

### MATLAB (`matlab/Algorithm/`)

`esP.m` handles the first snapshot and `dyesP.m` the later ones. `PMI.m`, `standard_MF.m`, `run_experiments.m` and `Initialize3.m` were added by this repo, not by the paper's authors. `matlab/Initialization/*.p` are encrypted landmark-selection strategies.

Datasets: `reproduction/dataset.py` generates SYN-FIX (128 nodes, 4 communities) and SYN-VAR (256 nodes, 4 to 8 communities) per Appendix C. `load_birthdeath` reads the 2,394-node Birth-Death sample that `scripts/prepare_birthdeath.py` extracts from `data/birthdeath_100k/`. `real_dataset.py` loads the unlabeled Flickr sample. `data/birthdeath_100k/` (formerly `Dirth-Death/`) holds the authors' birth-death benchmark (`*.edges`, `*.comm` per timestep). `data/samples/` holds the two samples; the full Flickr files are not committed.

`matlab/Baselines/` holds DYNMOGA (mostly `.p` p-code, not editable) and NE2NMF MATLAB code; other baselines listed in README must be obtained from their authors/repos.

## Source of truth

`results/runs.csv` is the append-only log of every version: dataset, how it was cut or generated, data hash, effective parameters, scores. `run_experiments.py` adds rows to it after each run (`--version NAME --note TEXT`). Never edit old rows, and compare two rows only when `Data_hash` matches. What each version changed: `docs/versions.md`.

Numbers come from running the current code (`results/*.csv`, `results/summary_report.md`). If this file or `docs/findings.md` disagrees with the CSVs, the CSVs win. `results/cross_run/` compares Tuan's code and ours before the merge; no script in the repo regenerates it. Slides in `presentation/` are derived and may be stale: never use them to check, justify or preserve a result.

## Presentation standards
- Slide text is Vietnamese.
- Read `presentation/DESIGN_SYSTEM.md` before making or editing slides, or figures and tables that go into slides.

## MUST DO
- After every test, must extract key findings and record them into docs\findings.md