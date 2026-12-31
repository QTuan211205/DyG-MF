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
python -m pytest tests -q                      # unit tests for reproduction/, includes the lint check
python scripts/lint.py                         # repo lint rules (no comments or docstrings, CRLF-safe file hashing, no loop-invariant Louvain)
python scripts/make_notebook.py                # copies reproduction/ and the config into notebooks/kaggle_dygmf_reproduction.ipynb; run after editing either
python scripts/run_birthdeath_8k.py --generate DIR                # 8,000-node Birth-Death graph from Greene's generator binary in the authors' repo (Linux only)
python scripts/run_birthdeath_8k.py --data DIR --method "DyG-MF"  # one-seed pilot on that graph, writes results/birthdeath_8k/
python scripts/diagnose_real_nmi.py --wiki-elec DIR --jodie FILE  # label and structure checks on real data, no DyG-MF (findings E7), run on Kaggle
python reproduction/runlog.py FILE...                              # CRLF-safe SHA-256 for the Kaggle hash check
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

1. **Estimate the run time.** Use `Step_s` in `results/runs.csv` for the closest N and method, or time a small probe, then multiply by snapshots x methods x seeds. Say what the estimate is based on. A Kaggle CPU session took about 4x as long as a probe on the local machine with the same number of parallel jobs. Time local probes with `OPENBLAS_NUM_THREADS=4`: OpenBLAS here defaults to 22 threads, which made 3 Birth-Death snapshots take 169 s instead of 50 s (1 thread: 92 s). Cost grows about 8x when N doubles on dense matrices.
2. **Check the quota.** Call `get_accelerator_quota` for the weekly GPU/TPU hours used and left. It does not cover CPU sessions: for those, compare the estimate with the 12-hour session limit and count the notebooks already running.
3. **Compare the two and tell the user** the estimate, the quota left and the session limit. Start only if the estimate fits with about 30% to spare. If it does not, split the run by method or seed, reduce it, or ask the user.

The code is numpy/scipy and runs on CPU only, so keep `enableGpu` false: a GPU session would spend quota with no speedup.

When running:

- Keep notebooks private (`isPrivate: true`). Check that the code on Kaggle matches the local files, by hash, before a long run. Get the hashes with `python reproduction/runlog.py FILE...` (`file_hash`, CRLF turned into LF): git on this machine checks files out with CRLF, Kaggle stores LF, so a raw `sha256sum` never matches.
- Attach the output of another notebook with `kernelDataSources`; the `kernelDataSourcesSetter` field is ignored.
- `save_notebook` needs the slug with the owner, `swifttwist/<name>`; a bare name is rejected.
- Print scores after each snapshot: the log is empty while a session runs, but an interrupted run keeps what was printed.
- The MCP cannot stop a running session: `cancel_notebook_session` needs a session id that no tool returns, and the kernel id is refused. `get_notebook_session_status` shows only the latest version. So a bad run cannot be stopped from here; ask the user to stop it in the Kaggle UI (notebook, Versions, Stop). Smoke-test locally first and read the timing: a smoke test that is much slower than expected is a bug, not noise.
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

Known result (seeds 0-4, NMI; run `buoc7-config-hien-tai`, current config):

| | 16% dynamic | 20% dynamic | `no_seu` | Paper |
|---|---|---|---|---|
| SYN-FIX | 90.6 | 99.6 | 99.9 | 100 |
| SYN-VAR | 76.7 | 85.0 | 99.5 | 100 |
| Birth-Death sample | 71.9 | 72.7 | 100.0 | 99.9 (30K nodes, not comparable) |

`docs/findings.md` has the evidence and limits of each finding, and the claims that are not confirmed. Check it before stating a conclusion. Main points:

- The loss comes from SEU (Eq. 14), not from the factorization. SEU is faster but not more accurate than `no_seu`, unlike the paper.
- On SYN, Eq. 14 scores nodes moving at t+1 as high as nodes moving at t, so the budget must cover both: 18.75% of nodes for SYN-FIX, 25% for SYN-VAR.
- On the Birth-Death sample, Eq. 14 finds 19% of the changed nodes and scores below random selection (76.9); `norm_seu` reaches 81.6 and `prev_seu` 91.8.
- The Birth-Death sample has no edges between labeled communities, so connected components alone give NMI 100. The 100 of `no_seu` there does not show that the factorization is good.
- Step 3 (`results/improve_*.csv`): Eq. 14 on PPMI without t+1 gains 7-35 points over the paper's version on SYN and reaches 97.6 on the Birth-Death sample (one graph). `init="compact"` helps on SYN-VAR and gen_syn2 but lowers Birth-Death. No SEU version reliably beats `no_seu` (H13 failed).
- H12 passed because of the bipartite readout, not the BR term: do not cite it as evidence for BR.
- Do not claim that BR has no effect. `no_br` is close to `full` on SYN, also with 5-30% noisy edges (H8 failed, `results/noise.csv`). But the paper tests noise on Birth-Death-30K and Dublin, and our `no_br` still reads clusters with the bi-clustering singular vectors. On Birth-Death every beta tied at 100 on the validation snapshot, so `v4-merge` ran with beta=0 and BR off; the current config (beta=20, `subset_c`) moves NMI by under 0.1 there (findings D5).

Do not tune on test seeds to hide the gap to the paper, and do not report `prev_seu` or `norm_seu` as the paper's method.

`models.py` also has the `StandardMF` and spectral baselines. `metrics.py`: NMI, NF1 (cdlib definition), ARI, Macro-F1 (Hungarian), modularity. `report.py` builds the report from the CSVs. `hypotheses.py` tests why results deviate, with a frozen config (`br="full"`, not `results/config.json`) and thresholds fixed in `docs/superpowers/plans/2026-12-16-hypothesis-validation.md`.

`scripts/visualize_steps.py` draws PNG figures of each step from one real run (`results/figures/steps/`). Its helper `scripts/steps_trace.py` copies the landmark and SEU selection logic of `DyGMF.fit_predict`: after changing `fit_predict`, run `tests/test_visualize_steps.py`, and fix the script, not the test, if `test_recompute_matches_model` fails.

### MATLAB (`matlab/Algorithm/`)

`esP.m` handles the first snapshot and `dyesP.m` the later ones. `PMI.m`, `standard_MF.m`, `run_experiments.m` and `Initialize3.m` were added by this repo, not by the paper's authors. `matlab/Initialization/*.p` are encrypted landmark-selection strategies.

Datasets: `reproduction/dataset.py` generates SYN-FIX (128 nodes, 4 communities) and SYN-VAR (256 nodes, 4 to 8 communities) per Appendix C. `load_birthdeath` reads the 2,394-node Birth-Death sample that `scripts/prepare_birthdeath.py` extracts from `data/birthdeath_100k/`. `real_dataset.py` loads the unlabeled Flickr sample. `data/birthdeath_100k/` (formerly `Dirth-Death/`) holds the authors' birth-death benchmark (`*.edges`, `*.comm` per timestep) and the generator binary `bench_birthdeath`. That generator is not the authors': it is Derek Greene's dynamic benchmark generator (gen-dynamic-20161220, http://mlg.ucd.ie/dynamic/, GPL v2, based on the Lancichinetti-Fortunato LFR code; cite Greene, Doyle, Cunningham, ASONAM 2010). The `.stats` files of the 100K data show communities of 200 nodes and a topology mixing parameter of 0, not the paper's 40-60 communities and mixing 0.2. `data/samples/` holds the two samples; the full Flickr files are not committed.

`matlab/Baselines/` holds DYNMOGA (mostly `.p` p-code, not editable) and NE2NMF MATLAB code; other baselines listed in README must be obtained from their authors/repos.

## Source of truth

`results/runs.csv` is the append-only log of every version: dataset, how it was cut or generated, data hash, effective parameters, scores. `run_experiments.py` adds rows to it after each run (`--version NAME --note TEXT`). Never edit old rows, and compare two rows only when `Data_hash` matches. What each version changed: `docs/versions.md`.

Numbers come from running the current code (`results/*.csv`, `results/summary_report.md`). If this file or `docs/findings.md` disagrees with the CSVs, the CSVs win. `results/cross_run/` compares Tuan's code and ours before the merge; no script in the repo regenerates it. Slides in `presentation/` are derived and may be stale: never use them to check, justify or preserve a result.

## Known bugs

Every correction becomes a lint rule in `scripts/lint.py`, checked by `tests/test_lint.py`: not a comment, not a new line in this file. Only when a lint rule cannot express it does it become a regression test in `tests/`. The rows below predate this rule.

| When | Bug | Rule now | Test |
|---|---|---|---|
| fixed in `47a0e78` | SYN-FIX had half the average degree of `gen_syn2.m` | port the generator exactly | `test_dataset.py::test_expected_degrees` |
| fixed in `47a0e78` | metrics scored nodes whose true label is -1 | mask them | `test_metrics.py::test_nodes_without_true_label_are_ignored` |
| 2026-12-16 | an earlier probe built SYN-VAR "keep edges" without snapshots 6-10 mirroring 5-1 | snapshots 6-10 are 5-1 in reverse | `test_dataset.py::test_keep_var_is_mirrored` |
| 2026-12-18 | A2 sampling broke ties by label, so every seed reached the same region | tie-break in a random order from the sampling seed | `test_real_dataset.py::test_choose_samples_tier_one_limits_overlap` |
| 2026-12-19 | `diagnose_real_nmi.py` ran Louvain once per node (`[louvain(G)[v] for v in nodes]`), hours on 7K nodes | compute a partition once, outside the loop | lint `expensive-in-loop`; `test_diagnose_real_nmi.py::test_gold_stability_runs_louvain_once_per_seed` |
| 2026-12-19 | Kaggle hash check failed on identical files (CRLF here, LF on Kaggle) | hash with `runlog.file_hash` | lint `raw-hash`; `test_runlog.py::test_file_hash_ignores_crlf` |
| 2026-12-19 | the Wikipedia source rule measured degree on unique edges, but the paper's Table 1 counts interactions (Dublin matches 415,912 interactions), so JODIE, the dataset the paper describes, was dropped for wiki-Elec (findings E7) | match a real dataset to Table 1 by interactions as well as by the paper's description, before applying any threshold | none (data choice) |
| 2026-12-19 | static labels from the aggregated graph can be tied to time periods (wiki-Elec: one community holds 41-87% of each snapshot), which caps NMI near 11 for any method | before running models on real data, check per snapshot the label entropy, the label modularity and the NMI of Louvain on that snapshot (`scripts/diagnose_real_nmi.py`) | none (data check) |

## Presentation standards
- Slide text is Vietnamese.
- Read `presentation/DESIGN_SYSTEM.md` before making or editing slides, or figures and tables that go into slides.

## MUST DO
- After every test, must extract key findings and log them into docs\findings.md

## Mandatory Rules (apply to "IMPORTANT" prompt, and override the workflow below)

### No assumptions
MUST NOT assume anything. If you are not certain about something, MUST ask me.

### Check for assumptions BEFORE acting
On every prompt, before you start doing anything:
1. Spawn a new agent with no prior context.
2. Give it my exact words (verbatim, not your summary), your interpretation of them, and your intended plan.
3. Instruct it to find every assumption: anything in your interpretation or plan that my words do not state.
4. If it finds any, MUST ask me about each one before proceeding. For each, quote what I said and state what you assumed.
5. After I answer, repeat this check with my original words and all my answers. Start the work only when no unresolved assumptions remain.

### Verify AFTER finishing
When you have finished:
1. Spawn another new agent with no prior context.
2. Give it my exact words, all my answers and the finished work.
3. Instruct it to verify that everything I asked for was done, and that nothing was added or changed without my request.
4. If it finds a problem, fix it and verify again with a new agent. If the fix involves any uncertainty, ask me first.
5. Do not report the task as done until this check passes. If something cannot be verified, tell me.
