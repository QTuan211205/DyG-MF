# DyG-MF Faithful Reproduction: Implementation Plan

**Goal:** Viết lại bản Python của DyG-MF theo paper và chạy lại 3 thí nghiệm của nhóm.

**Architecture:** `landmarks.py` chọn landmark và nút động, `dygmf.py` phân rã + BR + đọc cụm, `run_experiments.py` chỉnh tham số trên validation, khóa, rồi chạy test. Bản cũ giữ ở `legacy.py`.

**Tech Stack:** Python 3.12, numpy, scipy, scikit-learn, pandas, tabulate, pytest.

**Spec:** `docs/superpowers/specs/2026-12-16-dygmf-faithful-reproduction-design.md`

**Cách chạy:** làm trực tiếp trong session, không commit.

## Global Constraints

- Validation: seed 100, 101, 102. Test: seed 0–4, chỉ chạy sau khi khóa cấu hình.
- λ = 0,2; |U| = 50%; nút động 16% (làm tròn lên); s = 1 cho SYN; PMI window 2.
- Mọi phương pháp dùng số cụm thật theo từng snapshot.
- Console và báo cáo: tiếng Việt không dấu. Không viết sẵn nhận xét.
- Không đụng `.pptx`, `.pdf`, MATLAB. Không upload Kaggle.

## Review Focus

- Số cụm đổi giữa các snapshot (SYN-VAR): nhãn phải có đúng k giá trị ở từng bước.
- Cụm có ít nút hơn hạn mức landmark: vẫn đủ |U| landmark, không trùng.
- Nút cô lập (bậc 0): PPMI không sinh NaN/inf.
- Không có nút động nào trong tập landmark: bước landmark không được lỗi.
- Đồ thị chỉ có 1 snapshot: chạy được, không truy cập snapshot trước/sau.

## Tasks

### Task 1: Generator
**Files:** `reproduction/legacy.py` (generator + `DyGMF` cũ, không đổi hành vi), `reproduction/dataset.py`, `tests/test_dataset.py`

**Produces:** `generate_syn_fix(seed, level="newman", n=128, T=10)`, `generate_syn_var(seed, n=256)` → `(graphs, labels)`; `external_internal_degree(A, y)`.

- [ ] Test: cỡ cụm SYN-FIX luôn 32, mỗi bước đúng 12 nút đổi cụm, đồ thị đối xứng, không khuyên.
- [ ] Test: số cụm SYN-VAR là 4,5,6,7,8,8,7,6,5,4; snapshot 5 có 8 cụm × 32; snapshot 6–10 đảo ngược 5–1.
- [ ] Test: bậc `newman` ≈ 13/3, `gen_syn2` ≈ 9,3/5,9 (sai số 0,5).
- [ ] Test: spectral NMI ≥ 0,95 ở `newman`.
- [ ] Test: `legacy` ra đúng số trong `results/exp1_reproduce.csv` cũ.

### Task 2: Landmark và nút động
**Files:** `reproduction/landmarks.py`, `tests/test_landmarks.py`

**Produces:** `select_landmarks(M, M_prev, k, n_landmarks, lam, seed) -> (landmarks, partition)`; `dynamic_scores(graphs, partitions, t) -> ndarray (n,)`; `top_dynamic(scores, frac) -> ndarray`.

- [ ] Test: đúng số landmark, không trùng, phủ mọi cụm, kể cả khi cụm nhỏ hơn hạn mức.
- [ ] Test: nút đổi hẳn hàng xóm có điểm cao nhất khi các nút khác giữ nguyên.

### Task 3: Phân rã
**Files:** `reproduction/dygmf.py`, `tests/test_dygmf.py`

**Produces:** `project_simplex(X)`, `biclustering(C, k) -> (cost, node_vectors)`, `read_clusters(C, k, seed) -> labels`, `DyGMF(r, beta, alpha, lam, landmark_frac, dynamic_frac, n_subsets, n_iter, variant, seed).fit_predict(graphs, ks, truth=None) -> dict(labels, times, dynamic, C)`.

`variant`: `full`, `no_tsmf`, `no_br`, `no_seu`, `random_seu`, `oracle_seu`.

- [ ] Test: phép chiếu simplex; gradient khớp sai phân số; hàm mục tiêu không tăng khi `F` cố định.
- [ ] Test: `C ≥ 0`, tổng hàng = 1; nút tĩnh giữ nguyên `C` và `H`; landmark động có đổi.
- [ ] Test: các mục trong Review Focus.
- [ ] Đo trên validation: NMI một snapshot ≥ 0,95; không SEU thì NMI không giảm dần.

### Task 4: Thí nghiệm
**Files:** `reproduction/models.py`, `reproduction/metrics.py`, `reproduction/run_experiments.py`

- [ ] Chỉnh `r`, `beta`, `alpha` trên validation, ghi `results/config.json`.
- [ ] Chạy test: exp1 (theo snapshot), exp2 (so phương pháp + thời gian theo N), exp3 (ablation + recall SEU).
- [ ] Chạy hai lần, NMI phải trùng.

### Task 5: Báo cáo, notebook, slide
- [ ] `results/summary_report.md` sinh từ CSV.
- [ ] Notebook ghi code từ `reproduction/` qua `%%writefile`, chạy hết trên máy local.
- [ ] Slide 17–18 và `SLIDE_OUTLINE.md`: mọi số khớp CSV; xem lại bằng ảnh chụp.
- [ ] Cập nhật `AGENTS.md` phần mô tả kiến trúc.
