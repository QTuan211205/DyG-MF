# Thiết kế: trực quan hóa từng bước của DyG-MF

Plan cơ bản: `docs/superpowers/plans/2026-12-20-visualize-steps.md`. Lần này không áp dụng `presentation/DESIGN_SYSTEM.md` (người dùng yêu cầu, 2026-12-20).

## Mục đích

Sinh hình PNG cho từng bước của phương pháp (Input → PPMI → landmark → SEU → TSMF → BR → đọc cụm) từ chính các lần chạy của code và cấu hình đang dùng cho thực nghiệm, để:

- **Bộ A (giải thích):** người xem hiểu từng bước làm gì trên dữ liệu thật của nhóm.
- **Bộ B (theo dấu lỗi):** thấy một nút đổi cụm mà SEU không chọn đi qua TSMF và đọc cụm thành nhãn sai, đặt cạnh một phương pháp khác (thường là `w/o SEU`). Khớp với kết luận B1-B3 trong `docs/findings.md`: điểm mất đến từ SEU.

Người dùng chọn phương pháp khi chạy, theo tên đang dùng trong thực nghiệm.

## Mục tiêu, không làm, phải tránh

**Mục tiêu**
- Cả 3 dataset: SYN-FIX, SYN-VAR, Birth-Death sample. Seed 0. PNG tĩnh.
- Mọi con số trong hình do code sinh ra từ một lần chạy `fit_predict`.

**Không làm**
- Không sửa `reproduction/` (model, dataset, metrics).
- Không chỉnh tham số, không chọn seed hay snapshot sau khi xem điểm để hình đẹp hơn. Snapshot mặc định chọn theo quy tắc cố định (bên dưới).
- Không làm hình động, HTML, hay slide.

**Phải tránh** (dù code chạy được vẫn là thất bại)
- Hình lệch với thực nghiệm: landmark, nút động, nhãn trong hình khác với lần chạy thật.
- Hình bị đọc như bằng chứng. Mỗi hình chỉ là một lần chạy, một seed. Bằng chứng là các CSV nhiều seed.
- Hình viết như "paper sai". Bộ B mô tả: "Eq. 14 đúng công thức paper, μ = 16%, SYN giữ cạnh". Các điểm chưa loại trừ (dữ liệu khác paper, `realde` trong `dyesP.m`) nằm ở B-findings, không nằm trong hình.

## Ràng buộc

- **Cấu hình:** lấy dataset từ `run_experiments.DATASETS` (`"SYN-FIX"`, `"SYN-VAR"`, `BIRTH`), tham số từ `params_for(config, dataset)` với `config` đọc từ `results/config.json` như `run_experiments.main` (Birth-Death có `n_subsets=10`), model từ `{**params_for(...), **<tham số của phương pháp>}`, số cụm từ `cluster_counts(truth)`. Không tự viết lại tham số.
- **Chạy local.** SYN mất vài giây; Birth-Death sample khoảng 1 phút cho mỗi phương pháp (khoảng 5,7 s/snapshot × 10 trên máy local), `--compare` gấp đôi. Mức này là smoke test nhỏ theo AGENTS.md, không cần Kaggle.
- **Thư viện:** numpy, matplotlib, networkx (đã có). Không thêm dependency.
- **Skill dùng khi vẽ:** `dataviz` (chọn loại biểu đồ, bảng màu và kiểm tra màu) và `scientific-visualization` (không làm sai lệch dữ liệu, ghi nguồn gốc hình).

## Các cách đã cân nhắc

| Cách | Ưu | Nhược |
|---|---|---|
| 1. Tạm thay `compute_ppmi`, `select_landmarks`, `dynamic_scores` trong namespace `dygmf` khi chạy | Không sửa model; dữ liệu trung gian đến từ đúng lần chạy | Hỏng âm thầm nếu tên hoặc thứ tự gọi đổi |
| 2. Thêm tham số `trace` vào `DyGMF` | Rõ ràng, chắc chắn | Sửa model dùng cho mọi thực nghiệm; phải chứng minh kết quả không đổi, ghi `docs/versions.md` |
| **3. Chạy `fit_predict` bình thường, rồi tính lại dữ liệu trung gian ở ngoài bằng chính các hàm của `reproduction`** | Không đụng model, không thay hàm lúc chạy | Phải chép logic `prepare()` và phần chọn SEU trong `fit_predict`; model đổi mà script không đổi theo thì hình lệch |

**Người dùng chọn cách 3** (2026-12-20), với điều kiện có **test cố định** bắt trường hợp lệch (mục Test).

## Thiết kế

### Lệnh

```
python scripts/visualize_steps.py --dataset syn_fix|syn_var|birthdeath|all --method "DyG-MF"
                                  [--compare "w/o SEU"] [--seed 0] [--t N] [--out results/figures/steps]
```

- `--method`, `--compare`: tên trong `run_experiments.METHODS` hoặc `improve.SYN_METHODS` (hai bảng trùng tên thì cùng tham số). Không nhận `"MF thuong"`: nó không có các bước của DyG-MF. Tên sai thì in danh sách tên hợp lệ.
- `--compare` có thì sinh thêm bộ B; không có thì chỉ bộ A.
- `--t`: snapshot để vẽ các hình theo snapshot. Mặc định theo quy tắc dưới.

### Tính lại dữ liệu trung gian (cách 3)

Sau khi `out = model.fit_predict(graphs, ks, truth)`:

- **PPMI:** `M[t] = compute_ppmi(graphs[t].astype(float64), model.window).astype(model.dtype)`.
- **Landmark và phân cụm K-means:** `select_landmarks(M[t], M[t-1], ks[t], round(model.landmark_frac * len(active[t])), model.lam, model.seed, active[t])`, đúng như `prepare(t)` trong `dygmf.py`.
- **Điểm SEU:** `dynamic_scores(source, partitions, t, model.seu_window, model.seu_structure, normalize=model.variant == "norm_seu")`, với `source` là ma trận kề hoặc PPMI theo `model.seu_space`. Chỉ tính cho các variant chọn theo điểm (`full`, `prev_seu`, `norm_seu`, mọi `seu_space`, mọi `init`).
- `random_seu` và `oracle_seu`: không có điểm để vẽ; dùng `out["dynamic"][t]`. `random_seu` lấy số ngẫu nhiên từ `model.rng` nên không tính lại được.
- **C, H trước và sau snapshot t:** `out["C"][t-1]`, `out["C"][t]` (mỗi snapshot là một mảng riêng, `_factorize` luôn copy trước khi sửa).
- **Tái tạo landmark block:** `M00 = M[t][U, U]` cạnh `Φ Ψ = C[U] @ H[:, U]`, với `U = out["landmarks"][t]`.
- **BR:** `Tr(FᵀLF) = sum(C * X)` với `X = biclustering(C[active], k)[0]`, tính trên **toàn bộ C**. Model tính BR theo từng tập con, nhưng cách chia tập con dùng `model.rng` nên không tính lại được; hình ghi rõ "tính trên toàn bộ C".

Các chỗ tính lại phải lấy giá trị từ thuộc tính của `model` (`window`, `lam`, `landmark_frac`, `seu_window`, ...), không viết lại hằng số.

### Snapshot mặc định

Quy tắc cố định, không chọn sau khi xem hình: snapshot `t ≥ 1` có **nhiều nút đổi cụm ở t mà không được chọn cập nhật** nhất với `--method`; hòa thì lấy t nhỏ nhất; không có nút bị bỏ sót thì lấy `t = 1`. In ra t đã chọn và lý do. Bộ A và bộ B dùng chung t.

"Nút đổi cụm ở t": `truth[t] != truth[t-1]`, cả hai nhãn ≥ 0, nút có cạnh ở t.

### Bộ A

| File | Hình | SYN | Birth-Death |
|---|---|---|---|
| `A0_input.png` | Snapshot t-1, t, t+1 | Node-link, chung layout (spring trên đồ thị hợp các snapshot, seed 0), màu theo nhãn thật, viền đậm cho nút đổi cụm ở t | Heatmap ma trận kề, nút sắp theo nhãn thật |
| `A1_ppmi.png` | Ma trận kề cạnh PPMI ở t, sắp theo nhãn thật | ✓ | ✓ |
| `A2_landmarks.png` | Landmark và phân cụm K-means; số landmark trong mỗi cụm thật | Node-link + cột | Chỉ cột |
| `A3_seu.png` | Điểm từng nút sắp giảm dần, màu theo: đổi ở t / đổi ở t+1 / không đổi; vạch ngưỡng ngân sách. Panel 2: recall theo mọi t của lần chạy này | ✓ | ✓ |
| `A4_tsmf.png` | Heatmap C_{t-1}, C_t, độ lớn thay đổi từng hàng (đánh dấu nút động), hàng sắp theo nhãn thật. Panel 2: `M00` cạnh `Φ Ψ`, sai số tương đối | ✓ | ✓ |
| `A5_br.png` | Đồ thị hai phía nút–feature của C_t (cạnh khi `C > 1e-6`, như `read_clusters`), giá trị `Tr(FᵀLF)` | Đồ thị hai phía | Heatmap C sắp theo nhãn |
| `A6_readout.png` | Nhãn dự đoán cạnh nhãn thật; confusion matrix (ghép nhãn bằng Hungarian); NMI theo mọi t | Node-link | Confusion + NMI. Chú thích: giữa các cộng đồng có nhãn không có cạnh nào, nên tách theo thành phần liên thông đã đủ đúng nhãn |
| `A7_summary.png` | NMI của `--method` cạnh các phương pháp khác trong CSV có sẵn | Từ `exp3_ablation_seu.csv` (theo snapshot, seed 0-4) nếu có; nếu không thì `improve_syn.csv` / `improve_birthdeath.csv` (seed 300-319, không theo snapshot). Ghi nguồn và seed trên hình | |

Bước không có trong phương pháp thì bỏ hình đó và in lý do: `w/o SEU` không có A3; β = 0 (`w/o BR`) vẫn vẽ A5 nhưng ghi "BR tắt"; `w/o TSMF` thì toàn bộ nút là landmark, A2 ghi rõ.

### Bộ B (khi có `--compare`)

Chọn tối đa 3 **nút theo dấu**: đổi cụm ở t, không có trong `out["dynamic"][t]` của `--method`. Ưu tiên nút bị gán sai nhãn ở t. Không có nút nào thì in ra và chỉ vẽ B4.

| File | Hình |
|---|---|
| `B1_seu_trace.png` | Như A3, các nút theo dấu được đánh dấu và ghi chỉ số |
| `B2_embedding_trace.png` | Hàng C của các nút theo dấu ở t-1 và t, của `--method` cạnh `--compare` |
| `B3_readout_trace.png` | Nhãn ở t của hai phương pháp cạnh nhãn thật, đánh dấu nút theo dấu (SYN: node-link; Birth-Death: bảng nút, nhãn thật, nhãn hai bên) |
| `B4_errors.png` | NMI và số nút sai nhãn theo mọi t, hai phương pháp |

Dòng chú thích cố định trên mọi hình B: phương pháp, μ, cách sinh cạnh, seed, và "một lần chạy, không phải bằng chứng".

### Đầu ra

`results/figures/steps/<dataset>/<method_slug>[__vs__<compare_slug>]/`, gồm các PNG và `meta.json`: dataset, seed, t và lý do chọn, tham số thực tế của model, commit git, thời gian chạy, danh sách hình bị bỏ và lý do.

### Test (cố định)

`tests/test_visualize_steps.py`:

- **`test_recompute_matches_model`**: test bảo vệ cách 3. Với mỗi phương pháp chọn theo điểm (`DyG-MF`, `Eq. 14 chuan hoa`, `SEU so voi t-1`, `Eq. 14 tren PPMI`, `PPMI, bo t+1`, `DyG-MF, gon`) và `w/o TSMF`, trên SYN-FIX nhỏ: ở mọi t, landmark tính lại phải bằng `out["landmarks"][t]`, và `top_dynamic` của điểm tính lại phải bằng `out["dynamic"][t]`. Docstring ghi: test này tồn tại vì script chép logic của `fit_predict`; test hỏng nghĩa là model đã đổi, phải sửa script, không được sửa test cho qua.
- **Smoke test:** chạy script trên đồ thị nhỏ vào `tmp_path`; có đủ PNG và `meta.json`; `w/o SEU` không có A3 và có lý do trong `meta.json`.
- **Snapshot mặc định:** quy tắc chọn t cho đúng kết quả trên một ví dụ dựng tay.

Thêm một dòng vào mục Architecture của `AGENTS.md`: `scripts/visualize_steps.py` chép logic của `DyGMF.fit_predict`; sửa `fit_predict` thì chạy `tests/test_visualize_steps.py`.

### Sau khi chạy

Chạy cả 3 dataset với `--method "DyG-MF" --compare "w/o SEU"`. Ghi quan sát mới vào `docs/findings.md` (bắt buộc theo AGENTS.md), dưới dạng quan sát một seed, kèm đường dẫn hình.

## Phần quyết định của tôi (người dùng chưa xác nhận)

- Chữ trong hình bằng tiếng Việt có dấu. Tên phương pháp giữ nguyên như trong code.
- Snapshot mặc định theo quy tắc "nhiều nút bị bỏ sót nhất".
- BR trong hình tính trên toàn bộ C, không theo tập con.
- A7 dùng `exp3_ablation_seu.csv` (seed 0-4) trước, sau đó mới tới `improve_*.csv`.
- Có ghi `meta.json` để biết nguồn gốc hình.
- PNG và `meta.json` được commit vào repo (không thêm vào `.gitignore`), để cả nhóm xem được mà không cần chạy lại.

## Để lại cho người làm

Bố cục panel, kích thước, DPI (gợi ý 200), bảng màu (kiểm tra bằng script của `dataviz`, phân biệt được tới 8 cụm cho SYN-VAR), cách vẽ đồ thị hai phía, cách giảm độ phân giải heatmap 2.394 nút.
