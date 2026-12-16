# Xác thực giả thuyết reproduce DyG-MF: Implementation Plan

**Goal:** Kiểm chứng trên seed mới vì sao bản cài đặt lệch paper, rồi dùng kết quả đó để khóa cấu hình reproduce và chọn hướng ablation.

**Architecture:** Mở rộng generator (`edges`, `moves`) và điểm SEU (`window`, `structure`) bằng tham số, mặc định giữ nguyên hành vi hiện tại. Một module mới `reproduction/hypotheses.py` chạy từng giả thuyết, ghi CSV vào `results/hypotheses/` và tự kết luận theo ngưỡng đã ghi trước ở đây.

**Tech Stack:** Python 3.12, numpy, scipy, scikit-learn, pandas, joblib, pytest.

**Spec:** `docs/superpowers/specs/2026-12-16-dygmf-faithful-reproduction-design.md`. Plan này thay đổi một lựa chọn ở mục 3 và 5 của spec (cạnh giữa các snapshot, μ); Task 6 cập nhật spec.

**Cách chạy:** làm trực tiếp trong session, không commit.

## Giả thuyết và tiêu chí (chốt trước khi chạy)

Các giả thuyết được rút ra từ seed 100-102, nên phải xác nhận trên seed chưa từng dùng: **200-209**. "Thắng" = hơn ở ít nhất 9/10 seed, so cùng seed.

| # | Giả thuyết | Dự đoán | Bác bỏ khi |
|---|---|---|---|
| H1 | Sinh lại toàn bộ cạnh là nguyên nhân lớn gây lệch | Eq. 14, μ=20%: "giữ cạnh" thắng "sinh lại" trên cả hai dataset; SYN-FIX đạt NMI ≥ 99 | Không thắng ở một dataset, hoặc SYN-FIX < 99 |
| H2 | μ bị chặn bởi số nút đổi cụm ở t **hoặc** t+1 | Giữ cạnh: mọi bước có `ceil(μn) ≥ need_t` đều recall 100%; trung bình các bước còn lại < 100% | Một trong hai vế sai |
| H2b | H2 là quy luật, không phải trùng hợp | Đổi số nút chuyển của SYN-FIX từ 12 lên 24 mỗi bước: H2 vẫn đúng với ngưỡng mới | Như H2 |
| H3 | Cửa sổ t+1 là thứ làm tăng ngân sách cần thiết | Giữ cạnh, μ=16%: bỏ t+1 thì recall ≥ 99% trên cả hai dataset | Recall < 99% ở một dataset |
| H4 | Số hạng cấu trúc chỉ có hại khi cạnh sinh lại | Không nhìn t+1, μ=16%. Sinh lại: bỏ số hạng thì thắng. Giữ cạnh: NMI lệch < 1 điểm | Một trong hai vế sai |
| H5 | Trên dữ liệu khó, `beta=100` là thủ phạm, không phải SEU | `gen_syn2`, chọn lại beta: snapshot 0 đạt NMI ≥ 85, và `oracle_seu` thắng bản beta=100 | Một trong hai vế sai |
| H6 | SEU giúp tăng độ chính xác, như paper nói | `gen_syn2`, beta đã chọn lại: `prev_seu` thắng `no_seu` | Không thắng |
| H7 | TSMF chậm vì landmark chiếm 50% số nút | Landmark 5%, N=4.096: TSMF nhanh hơn MF toàn ma trận; landmark 50%: chậm hơn | Một trong hai vế sai |

H6 chưa có bằng chứng sơ bộ. Giả thuyết bị bác bỏ vẫn báo cáo như giả thuyết được xác nhận.

**Không kiểm chứng được bằng thí nghiệm:** `realde` trong `dyesP.m` có phải nhãn thật không. Chỉ tác giả trả lời được; Task 6 soạn sẵn câu hỏi, không tự gửi.

## Global Constraints

- Seed: 100-102 để chọn tham số; 200-209 để xác nhận giả thuyết; 0-4 để báo cáo cuối, chỉ chạy sau khi khóa cấu hình.
- Không đổi ngưỡng ở bảng trên sau khi đã thấy số của seed 200-209.
- λ = 0,2; |U| = 50% (trừ H7); s = 1; PMI window 2; μ làm tròn lên; mọi phương pháp dùng số cụm thật.
- Giá trị mặc định của mọi tham số mới phải cho ra đúng các số đang có trong `results/`.
- Console, CSV, báo cáo: tiếng Việt không dấu. Kết luận sinh từ số liệu, không viết sẵn.
- Không đụng slide, MATLAB, `.pptx`, `.pdf`. Không upload Kaggle, không đăng GitHub issue.

## Review Focus

- SYN-VAR giữ cạnh: snapshot 6-10 phải là bản sao đảo ngược của 5-1 (test thăm dò trước đây làm sai chỗ này).
- Bước không có nút nào đổi cụm (SYN-VAR, snapshot 6): không tính vào recall, không sinh NaN.
- Snapshot cuối không có t+1: `need_t` chỉ gồm nút đổi ở t.
- SYN-VAR giữ cạnh làm cụm gốc mất cạnh trong khi co lại: ghi bậc và NMI của spectral để biết dữ liệu còn giải được.
- Cửa sổ không có t+1 thì không được đọc snapshot tương lai.

## Tasks

### Task 1: Generator có "giữ cạnh" và số nút chuyển

**Files:** Modify `reproduction/dataset.py`, `reproduction/run_experiments.py` (chỗ gọi `keep_static_edges`) · Test `tests/test_dataset.py`

**Interfaces, produces:**
- `generate_syn_fix(seed, level="newman", n=128, T=10, edges="regen", moves=1) -> (graphs, truth)`: mỗi cụm chuyển `3*moves` nút, `moves` nút sang mỗi cụm khác.
- `generate_syn_var(seed, n=256, level="newman", edges="regen")`: áp `keep_static_edges` lên 5 snapshot đầu, **rồi** mới đảo ngược.
- `edges` nhận `"regen"` hoặc `"keep"`, giá trị khác thì `ValueError`.

- [ ] Viết test, chạy, thấy fail:
  - `test_defaults_unchanged`: `generate_syn_fix(0)` và `generate_syn_var(0)` trùng từng phần tử với bản trước khi sửa (so bằng SHA-256 của `np.stack(graphs)`, ghi hằng số vào test trước khi sửa code).
  - `test_keep_var_is_mirrored`: với `edges="keep"`, `graphs[t] == graphs[9-t]` cho t = 0..4.
  - `test_keep_changes_only_moved_nodes` cho cả hai generator, trên snapshot 0-4.
  - `test_moves_two`: `moves=2` thì mỗi bước đúng 24 nút đổi cụm, cỡ cụm vẫn 32.
- [ ] Cài đặt. `experiment_sensitivity` giữ nguyên cách gọi `keep_static_edges` đến Task 6.
- [ ] `python -m pytest tests -q`: pass hết.

### Task 2: Điểm SEU có thể bật/tắt từng phần

**Files:** Modify `reproduction/landmarks.py`, `reproduction/dygmf.py` · Test `tests/test_landmarks.py`, `tests/test_dygmf.py`

**Interfaces, produces:**
- `dynamic_scores(graphs, partitions, t, window=(-1, 0, 1), structure=True) -> ndarray`
- `DyGMF(..., seu_window=(-1, 0, 1), seu_structure=True)`; `variant="prev_seu"` tương đương `seu_window=(-1, 0), seu_structure=False`. Xóa `shift_from_previous`: thứ hạng trùng, vì ‖θₜ − mean(θₜ₋₁, θₜ)‖² = ¼‖θₜ − θₜ₋₁‖².

- [ ] Viết test, chạy, thấy fail:
  - `test_score_parts_add_up`: điểm đầy đủ = điểm khi `structure=False` + số hạng cấu trúc tính tay.
  - `test_past_window_never_reads_future`: `window=(-1, 0)` cho cùng điểm khi `graphs[t+1]` bị thay bằng ma trận NaN.
  - `test_prev_seu_equals_explicit_options`: `labels` trùng nhau ở mọi snapshot.
- [ ] Cài đặt; chỉ gọi `prepare(t + 1)` khi `1 in seu_window`. Chuyển test của `shift_from_previous` sang `dynamic_scores`.
- [ ] Pytest pass; `DyGMF("full")` và `"prev_seu"` trên SYN-FIX seed 0 cho NMI trùng `results/exp3_ablation_seu.csv` và `results/exp3_prev_seu.csv`.

### Task 3: H1-H4 (cách sinh cạnh, ngân sách μ, cửa sổ, số hạng cấu trúc)

**Files:** Create `reproduction/hypotheses.py`, `tests/test_hypotheses.py`

**Interfaces, produces:**
- `CONFIRM_SEEDS = tuple(range(200, 210))`
- `needed(truth, t) -> int`: số nút đổi cụm ở t hoặc t+1.
- `step_recall(dynamic, truth) -> list[dict]` với khóa `t, need, budget, recall`; bỏ bước không có nút đổi cụm.
- `wins(df, better, worse, metric="NMI") -> int`: số seed mà `better` > `worse`.
- `run_seu_grid() -> DataFrame` ghi `results/hypotheses/seu_grid.csv` và `seu_steps.csv`.
- CLI: `python reproduction/hypotheses.py [--only seu|beta|speed|report]`, không có cờ thì chạy hết.

- [ ] Viết test, thấy fail: `needed` trên SYN-FIX bằng 24 khi hai lượt chuyển không trùng nút, bằng 12 ở snapshot cuối; `step_recall` bỏ snapshot 6 của SYN-VAR; `wins` đếm đúng trên bảng 3 seed viết tay, hòa không tính là thắng.
- [ ] Cài đặt lưới, r/beta/alpha lấy từ `results/config.json`:
  - H1: 2 dataset × `edges` {regen, keep} × μ {16%, 20%}, Eq. 14.
  - H2: giữ cạnh, μ {16, 18, 18.75, 20, 23, 25, 30}%, 2 dataset. H2b: SYN-FIX `moves=2`, μ {20, 30, 37.5, 45}%.
  - H3, H4: 2 dataset × 2 `edges` × cửa sổ {(-1,0,1), (-1,0)} × `structure` {True, False}, μ = 16%.
  - Mỗi dòng ghi thêm bậc trong/ngoài cụm và NMI của spectral.
- [ ] Chạy `--only seu`; kiểm tra không có NaN và đủ 10 seed mỗi ô.

### Task 4: H5-H6 (beta và ích lợi của SEU trên dữ liệu khó)

**Files:** Modify `reproduction/hypotheses.py`, `tests/test_hypotheses.py`

**Interfaces, produces:** `choose_beta() -> float` (seed 100-102), `run_hard() -> DataFrame` ghi `results/hypotheses/beta_tuning.csv` và `hard.csv`.

- [ ] `choose_beta`: SYN-FIX `gen_syn2`, giữ cạnh, variant `no_seu`, beta {0; 0.1; 1; 20; 100}, lấy NMI trung bình cao nhất; hòa thì lấy beta nhỏ hơn. Test quy tắc hòa trên bảng viết tay.
- [ ] `run_hard`: SYN-FIX `gen_syn2`, hai kiểu `edges`, beta {100, beta đã chọn}, variant {`full` μ=20%, `prev_seu` μ=16%, `oracle_seu`, `no_seu`, `no_br`}, seed 200-209. Ghi riêng NMI snapshot 0.
- [ ] Chạy `--only beta`. H5 và H6 kết luận trên dữ liệu giữ cạnh; bản sinh lại cạnh chỉ để tham khảo.

### Task 5: H7 (tốc độ TSMF)

**Files:** Modify `reproduction/hypotheses.py`

**Interfaces, produces:** `run_speed() -> DataFrame` ghi `results/hypotheses/speed.csv`, cột `N, landmark_frac, rep, seconds, NMI`.

- [ ] Chỉ bấm giờ `DyGMF._factorize` (không tính PPMI và K-means, hai bên giống nhau). Một snapshot, `n_iter=10`, beta = 0, alpha = 0, BLAS 1 luồng, chạy tuần tự.
- [ ] N {512, 1024, 2048, 4096} × landmark {5%, 10%, 25%, 50%, 100% = MF toàn ma trận}; 5 lần lặp, báo trung vị. Kết luận chỉ áp dụng cho N ≤ 4.096.
- [ ] Ghi kèm NMI ở đủ `n_iter=50` với N = 2.048: landmark 5% nhanh mà NMI tụt thì phải thấy được trong báo cáo.

### Task 6: Kết luận, khóa cấu hình, chạy chính thức

**Files:** Modify `reproduction/hypotheses.py`, `reproduction/run_experiments.py`, `reproduction/report.py`, spec, `AGENTS.md`, notebook · Create `docs/author_question.md`

- [ ] `--only report` sinh `results/hypotheses/report.md`: mỗi giả thuyết một dòng gồm dự đoán, số đo, **XAC NHAN / BAC BO** tính từ CSV. Test: bảng giả đạt ngưỡng cho XAC NHAN, kém ngưỡng cho BAC BO.
- [ ] **Dừng, đưa báo cáo cho người dùng duyệt** trước khi đổi cấu hình chính. Đề xuất theo quy tắc:
  - H1 và H2 được xác nhận: cấu hình reproduce = Eq. 14 nguyên bản, giữ cạnh, μ = 20% (trong khoảng 16-20% của paper).
  - H1 bị bác bỏ: giữ cấu hình hiện tại, tìm nguyên nhân khác.
  - H5 được xác nhận: mức khó dùng beta riêng. H3 được xác nhận: `prev_seu` là cải tiến chính ở phần ablation.
- [ ] Sau khi duyệt: chạy `--tune` trên seed 100-102 với cấu hình mới, khóa `results/config.json`, chạy `run_experiments.py` trên seed 0-4 hai lần, mọi cột trừ thời gian phải trùng.
- [ ] Báo cáo chính giữ cả kết quả "sinh lại cạnh" và ghi rõ cấu hình mới được chọn sau khi xem validation. SYN-VAR chưa đạt 100 thì ghi là khớp một phần.
- [ ] Cập nhật mục 3 và 5 của spec, `AGENTS.md`, và đồng bộ các ô `%%writefile` của notebook.
- [ ] Soạn `docs/author_question.md` (tiếng Anh): cách sinh cạnh giữa các snapshot SYN, μ dùng cho SYN, ý nghĩa `realde`. Không gửi.
