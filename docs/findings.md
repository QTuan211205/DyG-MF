# Những điều đã xác nhận qua thực nghiệm

Cập nhật: 2026-12-23, nhánh `visualize` (bổ sung Giai đoạn 0–4 kiểm chứng tốc độ TSMF `buoc11-tsmf-speed`, mục C5–C7; đối chiếu lại toàn bộ CSV ở mục H). Số là NMI (0-100), trung bình theo seed. Khi sửa code hoặc chạy lại, số trong CSV là chuẩn, không phải file này.

**Nguồn**
- **[K]** Chạy trên Kaggle, seed test 0-4: `results/*.csv`, lần chạy hiện hành `buoc7-config-hien-tai` (β = 20, BR `subset_c`; lệch `v4-merge` tối đa 0,69 điểm, xem D5).
- **[H]** Kiểm chứng giả thuyết, seed 200-209, ngưỡng chốt trước khi chạy: `results/hypotheses/`. Chạy bằng bản trước khi gộp (BR trên toàn bộ C).
- **[X]** Chạy chéo code của Tuan (`47a0e78`) và code của mình trước khi gộp (`6b772d3`) trên cùng đồ thị, 5 seed: `results/cross_run/`.
- **[N]** Thử cạnh nhiễu trên Kaggle, seed 300-309, r = 32, β = 20, BR trên C của từng tập con: `results/noise.csv`.
- **[I]** Kiểm chứng các cải tiến của nhóm trên Kaggle, cùng cấu hình với [N], ngưỡng chốt trước khi chạy (thắng ít nhất 9/10 seed): `results/improve_syn.csv` (seed 300-309), `results/improve_readout.csv` (seed 310-319), `results/improve_birthdeath.csv` (một đồ thị, 3 seed khởi tạo, chỉ là quan sát).
- **[B8K]** Ba đồ thị Birth-Death 8.000 nút sinh bằng `bench_birthdeath` (bộ sinh của Greene và cộng sự, không phải của tác giả DyG-MF; xem [B8K-nguồn]) (seed sinh 1, 2, 3; 39 cụm, 20% cạnh ra ngoài cụm), chạy trên Kaggle, 1 seed mô hình, tham số chốt trước khi xem điểm: `results/birthdeath_8k/` (đồ thị 1 ở thư mục gốc, đồ thị 2, 3 ở `seed2/`, `seed3/`).
- **[B8K-nguồn]** `data/birthdeath_100k/bench_birthdeath` là bản build Linux (GCC 8.2.1) của bộ sinh đồ thị động của Derek Greene: "Dynamic Benchmark Network Generator - Non-Overlapping Version", gói `gen-dynamic-20161220.tgz` tải từ http://mlg.ucd.ie/dynamic/ (GPL v2), viết dựa trên bộ sinh LFR của Lancichinetti và Fortunato. Trích dẫn: D. Greene, D. Doyle, P. Cunningham, "Tracking the evolution of communities in dynamic social networks", ASONAM 2010. Kiểm chứng 2026-12-20: 110/111 chuỗi văn bản dài trong file chạy có nguyên văn trong `src/` của gói (chuỗi còn lại thuộc thư viện C++), có `bench_birthdeath.cpp` và lớp `BirthDeathGenerator`. Tác giả DyG-MF chỉ để sẵn file chạy trong repo của họ. Paper gọi bộ này là "Green datasets [13]" nhưng [13] là Folino và Pizzuti (DYNMOGA), không phải Greene. Cờ của đồ thị 8K theo Appendix C của paper (bậc trung bình 100, tối đa 200, 40-60 cụm, hệ số trộn 0,2, 10 snapshot, mỗi bước 5% cụm sinh/mất), thu nhỏ còn 8.000 nút. Bộ 100K của tác giả thì khác mô tả đó: file `.stats` cho thấy cụm 200 nút (khoảng 500 cụm) và hệ số trộn topo bằng 0.
- **[B8K-N]** Ba đồ thị Birth-Death 8.000 nút ở trên (`seed 1, 2, 3`, `Data_hash` sạch khớp [B8K]), bổ sung mốc 0% (`w/o BR`, `w/o BR (K-means)`, `w/o SEU, w/o BR`) và mốc 30% cạnh nhiễu hoạt động (`add_active_noise_edges`, `noise_seed = seed sinh`, 6 phương pháp + dòng K-means), chạy trên Kaggle CPU (`buoc9-birthdeath-8k-noise`, `Code_hash = c9f1b489ce53`, 9 notebook `dyg-mf-bd8k-n1..n9`): `results/birthdeath_8k_noise/seed{1,2,3}/`. Chỉ là quan sát trên 3 đồ thị, 1 seed mô hình mỗi đồ thị.
- **[DB5]** Top 5 ngày lớn nhất của `ia-contacts_dublin` (`N = 272–410`, 5 snapshot, 2 chế độ cắt chốt trước `disjoint` và `overlap` với `width = 0,40, step = 0,15`), `r = 16, β = 20, α = 0,1, μ = 16%, BR subset_c, n_subsets = 1, float64`, seed mô hình `0–4`, chạy trên Kaggle CPU (`buoc8-dublin-days`, `Code_hash = c9f1b489ce53`, notebook `dyg-mf-dublin-exp`): `results/real/dublin_days/ablation.csv` (2.000 dòng) và `noise.csv` (6.000 dòng, nhiễu `0%, 10%, 20%, 30%`). Không so 1-1 với bản 11K của paper.

**Đọc số Birth-Death cẩn thận:** chỉ có một đồ thị, 5 seed chỉ đổi khởi tạo mô hình. Đây là mẫu 2.394 nút trích từ bản 100K, không phải bản 30K của paper, nên không so trực tiếp với 99,9.

**Birth-Death quá dễ với phân cụm từng snapshot.** Trong mẫu, không có cạnh nào nối hai cụm khác nhau (giữa các nút có nhãn), nên chỉ cần lấy thành phần liên thông là đạt NMI 100 ở cả 10 snapshot. Bản gốc 100K cũng vậy: 0,003% cạnh nối hai cụm, thành phần liên thông đạt 98,5-98,6. Paper mô tả tham số trộn 0,2. Vì vậy điểm 100 của bản bỏ SEU trên bộ này không chứng minh phần phân rã tốt; bộ này chỉ cho biết SEU có giữ được nhãn đúng qua các bước hay không.

"Giữ cạnh": cạnh giữa các nút không đổi cụm được giữ lại. "Sinh lại": mọi cạnh được sinh lại ở mỗi snapshot.

## A. Mức độ khớp với paper

**A1. SYN-FIX đạt mức của paper khi μ = 20% (trên bản giữ cạnh), không đạt khi μ = 16% hoặc khi sinh lại cạnh.** [K]. Paper không ghi rõ dùng giữ cạnh hay sinh lại cạnh nên mốc Paper áp dụng chung cho cả hai bản (`*`):

| | Paper | μ = 16% | μ = 20% | Bỏ SEU |
|---|---|---|---|---|
| SYN-FIX (giữ cạnh) | 100\* | 90,6 | 99,6 | 99,9 |
| SYN-FIX (sinh lại cạnh) | 100\* | 68,5 | 74,1 | 100,0 |
| SYN-VAR (giữ cạnh) | 100\* | 76,7 | 85,0 | 99,5 |
| SYN-VAR (sinh lại cạnh) | 100\* | 65,9 | 67,8 | 100,0 |
| Birth-Death (mẫu) | 99,9 (30K, không so 1-1) | 71,9 | 72,7 | 100 |

**A2. Trên SYN-FIX, kết quả này không phải do riêng code của mình.** [X] Trên cùng đồ thị giữ cạnh, μ = 20%, code của Tuan đạt 99,9 và code của mình đạt 99,8.

**A3. Cách sinh cạnh ảnh hưởng mạnh đến kết quả.** [H1] Với μ = 20%, giữ cạnh thắng sinh lại cạnh 10/10 seed trên cả hai bộ: SYN-FIX 99,9 so với 74,6; SYN-VAR 85,8 so với 67,5. Paper không ghi dùng cách nào.

## B. SEU (Eq. 14)

**B1. Với μ = 16%, SEU theo Eq. 14 làm giảm độ chính xác.** [K] Bỏ SEU thắng 5/5 seed trên cả 7 bộ, hơn 7,7 đến 44,9 điểm. Paper báo ngược lại. Ở μ = 20%, hai bản gần bằng nhau trên SYN-FIX giữ cạnh (chênh 0,3); ở 6 bộ còn lại bỏ SEU vẫn hơn, thắng 5/5 seed ở 5 bộ và 4/5 trên gen_syn2 giữ cạnh (hơn 3,6 điểm).

**B2. Trên SYN giữ cạnh, μ phải đủ cho cả nút đổi cụm ở t và nút đổi ở t+1.** [H2, H2b] Khi đủ, Eq. 14 tìm đúng 100% nút đổi cụm ở 815/815 bước; khi thiếu, trung bình 79,9%. Quy tắc vẫn đúng khi gấp đôi số nút chuyển (200/200 bước). Mức cần: SYN-FIX 18,75%, SYN-VAR 25%, trong khi paper dùng 16%.

**B3. Nguyên nhân của B2 là Eq. 14 nhìn cả snapshot t+1.** [H3] Bỏ t+1 thì μ = 16% đã tìm đúng 100% nút đổi cụm trên cả SYN-FIX và SYN-VAR giữ cạnh.

**B4. "SEU so với t-1" (biến thể của nhóm) tốt hơn Eq. 14 ở μ = 16%.** [K] Thắng 5/5 seed trên cả 7 bộ, hơn 4,9 đến 48,5 điểm: SYN-VAR 96,5 so với 76,7; Birth-Death 91,7 so với 71,9. Biến thể được chọn trên SYN, nên Birth-Death là dữ liệu mới đối với nó. Đây không phải phương pháp của paper.

**B5. "SEU so với t-1" vẫn không hơn bản bỏ SEU trên các bộ giữ cạnh và Birth-Death.** [K] Thua 3,0 điểm trên SYN-VAR và 8,3 trên Birth-Death (0/5 seed thắng); trên SYN-FIX kém 0,15 (0/5 seed thắng). [H6] Trên dữ liệu khó giữ cạnh: thắng 0/10 seed, 83,0 so với 87,7.

**B6. Trên mẫu Birth-Death, Eq. 14 thua chọn nút ngẫu nhiên.** [K] 71,9 so với 76,9, thua 5/5 seed. Eq. 14 chỉ tìm được 19% nút đổi nhãn.

**B7. Chuẩn hóa hai số hạng của Eq. 14 (cách của Tuan) giúp trên Birth-Death và khi sinh lại cạnh, không giúp khi giữ cạnh.** [K] Hơn 9,8 điểm trên Birth-Death và 8,8 đến 31,2 điểm trên ba bộ sinh lại cạnh, đều 5/5 seed. Trên ba bộ giữ cạnh: -0,2, +0,3 và -3,0 điểm, không nhất quán giữa các seed.

**B8. SEU giảm thời gian mỗi bước.** [K] Ở 2.048 nút: 4,5 giây so với 20,2 giây khi bỏ SEU, nhanh khoảng 4,5 lần (`exp2_scaling.csv`, `buoc7-config-hien-tai`; bản `v4-merge` cũ ghi 3,9 so với 25,4). Một đồ thị, một lần đo.

**B9. Tính Eq. 14 trên PPMI thay cho ma trận kề giúp khi sinh lại cạnh, không giúp khi giữ cạnh.** [I] H9 đạt: hơn 17,6 điểm trên SYN-FIX và 3,4 trên SYN-VAR sinh lại cạnh, đều 10/10 seed. Trên ba bộ giữ cạnh: -0,2, -1,8 và -0,4 điểm, thắng 4-5/10 seed. Trên mẫu Birth-Death: 84,4 so với 72,2. Paper viết Eq. 14 trên ma trận kề, nên đây là thay đổi của nhóm.

**B10. Bỏ t+1 (cùng với PPMI) là thay đổi có tác dụng lớn nhất.** [I] So với DyG-MF: hơn 6,9 đến 35,0 điểm, 10/10 seed trên cả sáu bộ SYN. Trên mẫu Birth-Death: 97,6 so với 72,2, tìm đúng 97% nút đổi nhãn thay vì 19%. So sánh này không nằm trong các giả thuyết chốt trước.

**B11. "Khởi tạo gọn" giúp trên SYN khi số cụm tăng hoặc dữ liệu khó, nhưng làm giảm điểm trên mẫu Birth-Death.** [I] H11 và H11b đạt: SYN-VAR từ 97,1 lên 99,8 khi biết trước đáp án, từ 97,2 lên 99,2 với "SEU so với t-1", đều 10/10 seed. Trên Birth-Death giảm ở cả ba cách chọn nút đã thử: 72,2 còn 64,5; 91,9 còn 89,2; 97,6 còn 96,9 (cả 3 seed khởi tạo). Chưa rõ vì sao. Không được trình bày như cải tiến chung.

**B12. Chưa có bản SEU nào hơn bản bỏ SEU một cách ổn định.** [I] H13 không đạt: "SEU so với t-1, gọn" hơn bỏ SEU 4,9 điểm trên gen_syn2 sinh lại cạnh (9/10 seed) nhưng chỉ thắng 5/10 trên gen_syn2 giữ cạnh. Trên SYN-VAR thua 0,2 điểm (thắng 3/10).

**B13. Trên 3 đồ thị Birth-Death 8.000 nút, Eq. 14 làm mất khoảng 10 điểm; hai cách chọn nút của nhóm không mất điểm và nhanh hơn bỏ SEU khoảng 2,2–2,5 lần.** [B8K] Tham số giữ nguyên như bản chạy thử, không chỉnh (r = 64, β = 20, BR `subset_c`, μ = 16%, float32).

| | Đồ thị 1 | Đồ thị 2 | Đồ thị 3 | Trung bình | Tìm được nút đổi cụm | Giây/bước |
|---|---|---|---|---|---|---|
| DyG-MF (Eq. 14) | 91,9 | 89,6 | 89,8 | 90,4 | 59% | 552 |
| Bỏ SEU | 100 | 100,0 | 100 | 100,0 | (cập nhật tất cả) | 1.075 |
| SEU so với t-1 | 100 | 100,0 | 100 | 100,0 | 100% | 426 |
| PPMI, bỏ t+1 | 100 | 100,0 | 100 | 100,0 | 100% | 499 |
| MF thường | 99,9 | 99,8 | 99,8 | 99,8 | | 21 |

DyG-MF giảm dần theo thời gian: NMI ở t10 là 85,7, 80,6 và 80,0. Hai cách của nhóm đều chạm trần, nên bộ này không phân biệt được cách nào tốt hơn. Chỉ 3 đồ thị cùng một bộ sinh, mỗi đồ thị 1 seed mô hình: đây là quan sát, không phải kiểm định. `Step_s` không tính snapshot đầu; các notebook chạy song song trên các máy Kaggle khác nhau.

**B14. Công thức dòng 7 của `matlab/Algorithm/dyesP.m` có tổng trọng số `1,36/3 ≠ 1`, làm điểm bị kéo theo bậc nút và kém hơn Eq. 14.** Chẩn đoán cục bộ trên validation seeds 100–102 (`edges="keep"`, μ = 16%, không dùng `realde`, lấy `A_next = A_curr` ở bước cuối như `matlab/Algorithm/run_experiments.m`). `CA = (0.64*A2 + 0.36*(A1+A3)) / 3`:
- **SYN-FIX:** recall 65,74% (so với 90,43% nếu chuẩn hóa trọng số `0,64 / 0,18 / 0,18` và 91,36% của Eq. 14); tương quan giữa điểm và bậc nút `r = 0,783` (so với `0,103` và `0,073`).
- **SYN-VAR** (bỏ 3 bước không có nút đổi cụm trong 27 bước): recall 57,42% (so với 73,05% khi chuẩn hóa và 73,05% của Eq. 14); tương quan với bậc nút `r = 0,863` (so với `0,106` và `0,124`).
- Ngoài `realde` (đã ghi ở `docs/author_question.md`), code MATLAB còn truyền trực tiếp nhãn thật `real1`/`real2` vào các file `.p` bị mã hóa (`Initialize.p`, `Initialize2.p`, `Initialize3.p`). Chưa xác nhận được tác giả dùng chúng chỉ để đọc `k` hay làm gì khác.

## C. Phân rã ma trận và TSMF

**C1. Phần phân rã không phải nguyên nhân điểm thấp.** [K] Bỏ SEU đạt 99,5 đến 100 trên SYN-FIX, SYN-VAR (cả hai cách sinh cạnh) và Birth-Death. Cả ba bộ đều dễ khi phân cụm từng snapshot (spectral đạt 99,5 đến 100 trên SYN; xem lưu ý về Birth-Death ở đầu file); trên gen_syn2 khó hơn, bỏ SEU đạt 87,6 (giữ cạnh) và 88,1 (sinh lại cạnh).

**C2. TSMF giữ được độ chính xác so với phân rã toàn ma trận.** [K] Tắt SEU, BR và làm mượt: chênh không quá 0,1 điểm trên SYN-FIX và SYN-VAR; hơn 1,8 trên Birth-Death; kém 1,2 và 1,5 trên hai bộ gen_syn2.

**C3. Trong code của mình, TSMF với 50% landmark chậm hơn phân rã toàn ma trận.** [H7] Ở 4.096 nút: 15,0 giây so với 4,1 giây; với 5% landmark là 3,0 giây. Chỉ đo tới 4.096 nút, không nói gì về cỡ 30K trở lên.

**C4. Ở 8.000 nút, MF thường nhanh hơn mọi bản DyG-MF hơn 20 lần với NMI gần bằng.** [B8K] MF thường 21 giây/bước, NMI 99,8; DyG-MF nhanh nhất (SEU so với t-1) 426 giây/bước, NMI 100,0. Vậy lợi ích tốc độ của SEU chỉ đúng khi so trong DyG-MF (có và không SEU), không đúng khi so với MF thường. Đây là code của mình, chưa tối ưu, và chưa đo cỡ 30K.

**C5. Phân rã thời gian Giai đoạn 0 và smoke-test `FastTSMF` / `BlockSparseTSMF` Giai đoạn 1 (cục bộ, 1 seed).** Chạy trên máy local (`Intel Core Ultra 7 155H`, `OPENBLAS_NUM_THREADS=4`, Windows, `scripts/profile_tsmf.py --mode all`). Nguồn CSV: `results/tsmf_speed/baseline_profile.csv`, `results/tsmf_speed/birthdeath_100k_t01_profile.csv`, `results/tsmf_speed/local_probe.csv`. Đây chưa phải benchmark chính thức Giai đoạn 2 trên Kaggle.
- **Độ phủ thời gian nền (`baseline_profile.csv`):** mọi dòng `DyG-MF` và `w/o TSMF` khớp `99,997%–100,000%` tổng bước. Riêng `StandardMF` đạt `92,42%–96,07%` do chi phí cắt ma trận con trong `on_connected` nằm ngoài 3 mốc đo (`ppmi`, `factorize`, `readout`).
- **Nút thắt trong code gốc (`t=1`):** trên `SYN-FIX-4096` (`n_iter=10`, `float64`), `DyG-MF (s=10)` mất `13,482 s` (`factorize_s = 9,744 s` chiếm `72,3%`: `subset_prep_s = 4,558 s`, `subset_iter_s = 4,838 s`, `landmark_mf_s = 0,051 s`), chậm hơn `w/o TSMF` (`factorize_s = 0,212 s`) `46×`. Trên `Birth-Death-2394` (`n_iter=50`, `float64`), `DyG-MF (s=10)` mất `5,545 s` (`factorize_s = 4,784 s`: `subset_prep_s = 1,078 s`, `subset_iter_s = 3,640 s`, `landmark_mf_s = 0,028 s`) so với `w/o TSMF` `factorize_s = 0,200 s` và `StandardMF` `0,027 s`.
- **Dữ liệu `data/birthdeath_100k/birthdeath.t01.edges` (`birthdeath_100k_t01_profile.csv`, không chấm NMI vì trộn ≈ 0):** `N = 100.000`, `E_undir = 1.949.444`, bậc TB `38,99`, đọc file `0,68 s`, `compute_ppmi_sparse` `2,01 s`, `nnz = 20.089.556` (mật độ `0,2009%`), RAM ma trận CSR `153,65 MB` so với `37,25 GiB` (`float32` đặc) và `74,51 GiB` (`float64` đặc).
- **So sánh `FastTSMF (rank_r)` tại `SYN-FIX-4096` (`t=1`, `r=64`, `float32`, `local_probe.csv`):**
  - `DyG-MF (paper, u=0,50, s=10)` chạy 10 vòng mất `3,879 s` (quy đổi 50 vòng: `19,397 s`, NMI `99,0`). `FastTSMF (rank_r, u=0,50, s=10, 4thr, mu)` chạy 50 vòng mất `0,480 s` (nhanh hơn `40,4×` so với quy đổi 50 vòng, NMI `98,8`); bản `1thr` mất `1,414 s` (NMI `98,8`).
  - Đối chứng `w/o TSMF (svd, mu)`: `0,960 s` (NMI `99,7`). Ở `4thr`, `FastTSMF (u=0,50, mu)` đạt `0,480 s` (`2,00×`) và `FastTSMF (u=0,05, mu)` đạt `0,357 s` (`2,69×`); nhưng ở `1thr`, cả hai (`1,414 s`, `1,649 s`) đều chậm hơn `w/o TSMF (svd, mu)`.
  - Đối chứng `StandardMF` (`30 iter`): `rank=r, dense` `0,265 s` (NMI `99,5`), `rank=r, sparse` `0,444 s` (NMI `99,5`), `rank=k, sparse` `0,075 s` (NMI `99,7`). Xét toàn tuyến `total_step_s`, `BlockSparseTSMF (u=0,05, 1thr, mu)` mất `3,391 s` (riêng `select_landmarks` mất `1,540 s`, chiếm `45,4%`), vẫn chậm hơn nhiều so với `StandardMF (rank=r, sparse)` `0,511 s` và `(rank=k, sparse)` `0,125 s`.
- **Cảnh báo tụt NMI khi `u=0,05` chạy song song `4thr`:** trên `SYN-FIX-4096` (`t=1`), `FastTSMF (u=0,05)` tụt từ `96,9` (`1thr`) xuống `91,2` (`4thr`) với `mu` và từ `96,0` xuống `90,3` với `pgd` (do cập nhật Jacobi song song từ khởi tạo ngẫu nhiên ở `t=0` khi số landmark quá ít).
- **Chẩn đoán `exact_eig` (mô phỏng `O(n³)` của `esP.m`, `t=1`):** tỉ lệ `factorize_s/iter` giữa `w/o TSMF (exact_eig, mu)` và `FastTSMF (exact_eig, u=0,50, s=10, mu)` tăng đơn điệu `10,81×` (`N=1.024`) → `18,01×` (`N=2.048`) → `42,25×` (`N=4.096`; `w/o TSMF` chỉ chạy 5 vòng nên NMI `71,9` so với `97,7`). Đây chỉ là chẩn đoán giả thiết §4.4/Table 3, không chứng minh TSMF nhanh hơn MF thường thực tế vì đường tắt SVD đã khử `O(n³)`.
- **Lưu ý kỹ thuật `float32` subnormal:** trong phép thử cục bộ trên `SYN-FIX-2048` (`float32`, 3 bước MU trong landmark), 150 cập nhật sinh `19.158` số subnormal làm chậm `factorize_s` từ `0,700 s` lên `1,790 s` (`2,6×`); chặn ngưỡng `1e-20` (`_flush_subnormals`) khử hoàn toàn về `0`.

**C6. Benchmark tốc độ TSMF chính thức trên Kaggle CPU — NB2a, NB2b, NB3 (`Code_hash = 35f408da3501`, `Intel(R) Xeon(R) CPU @ 2.20GHz`, 4 vCPU).** Nguồn CSV: `results/tsmf_speed/{core_h_t1,core_h_t2_t3,r256_h_t2_t3,large_16k_h_t2_t3,generated_graphs_stats,scale_ram_h_t4,paper_scale_h_t5}.csv` (nhánh `tsmf-speed-bench`, commit `5de15f01cd6046b34059f0e8b8115676a39f3620`, khớp 19/19 SHA-256). Đang chờ **NB4** (`bd8k_acc`, 3 đồ thị Birth-Death 8K × 10 snapshot) hoàn tất để chốt NMI dài hạn.
- **Hiệu chuẩn chéo máy NB2a vs NB2b (`Birth-Death-8K-s1`, `r=64`, `t=1`):** cùng loại CPU; 2 dòng neo `w/o TSMF (svd, mu)` `4,370 s` vs `4,105 s` (`−6,1%`) và `FastTSMF (u=0,50, s=10, 4thr, mu)` `4,390 s` vs `3,906 s` (`−11,0%`).
- **H-T1 (chẩn đoán `O(n³)` với `br_solver="exact_eig"`, `t=1`, `fac_per_iter_ms`):** tỉ lệ `w/o TSMF / FastTSMF (u=0,50, s=10)` là `11,69×` (`N=512`), `5,76×` (`1.024`), `4,09×` (`2.048`), `7,18×` (`4.096`, `w/o TSMF` mới chạy 5 vòng nên NMI `71,9` vs `97,7`), và **`25,80×`** ở probe 1 vòng `N=8.000` (`68,21 s` vs `2,64 s`). Tái lập được cơ chế tăng tốc của `esP.m` / Table 3 khi đối thủ dùng `eig(LS)` đầy đủ; không chứng minh TSMF nhanh hơn MF thường thực tế vì SVD đã khử `O(n³)`.
- **H-T2a (`u=0,50` đúng tham số paper, `rank_r`, `4thr`, `mu` vs `w/o TSMF svd`, `t=1`, `factorize_s`):** `SYN-FIX-2048` `0,905 s` vs `0,867 s` (`0,96×`); `SYN-FIX-4096` `1,550 s` vs `1,907 s` (`1,23×`); `BD-8K (r=64)` `4,390 s` vs `4,370 s` (`1,00×`, `1thr: 9,055 s = 0,48×`); `BD-8K (r=256)` `11,962 s` vs `15,644 s` (`1,31×`, `1thr: 84,464 s = 0,19×`); `BD-16K (r=64)` `10,146 s` vs `10,315 s` (`1,02×`). Vậy ở `u=0,50`, TSMF không thắng ổn định `w/o TSMF (svd)` (khớp chặn dưới lý thuyết `ρ(0,50) ≥ 0,765`). Riêng so với code cũ `DyG-MF (paper, 10 vòng: 78,05 s)` tại `BD-8K`, `FastTSMF (u=0,50, 4thr, mu)` nhanh hơn `88,9×` mỗi vòng lặp (`0,088` vs `7,805 s/it`).
- **H-T2b (`u ∈ {0,05, 0,10}`, `rank_r`, `4thr`, `mu` vs `w/o TSMF svd`, `t=1`, `factorize_s`):** đạt `≥ 2,0×` ở `BD-8K r=64` (`u=0,05`: `1,738 s = 2,51×`, `BlockSparseTSMF`: `1,598 s = 2,73×`, NMI `99,9`), `BD-8K r=256` (`u=0,05`: `7,078 s = 2,21×`, `BlockSparseTSMF`: `6,609 s = 2,37×`; `u=0,10`: `7,766 s = 2,01×`, NMI `99,9–100,0`), và `BD-16K r=64` (`u=0,05`: `3,794 s` vs `10,315 s = 2,72×`, NMI `98,2`). Ở `1thr` thì vẫn chậm hơn `w/o TSMF` (`4,758 s` vs `4,370 s` tại `BD-8K r=64`). Trên `SYN-FIX-4096`, `u=0,05` `4thr` làm tụt NMI từ `99,7` xuống `91,2` (chưa khái quát được NMI cho mọi cấu trúc đồ thị).
- **H-T3a (pha phân rã thuần, `FastTSMF/BlockSparseTSMF u=0,05, 4thr, mu, 50it` vs `StandardMF`, `t=1`):** tại `BD-8K r=64`, `BlockSparseTSMF` (`1,598 s`) và `FastTSMF` (`1,738 s`) nhanh hơn cả `StandardMF (rank=r, dense 30it: 2,752 s; sparse 30it: 3,698 s; sparse 50it: 8,303 s)` lẫn `StandardMF (rank=k, dense 30it: 2,176 s; sparse 30it: 2,572 s)`. Tại `BD-16K r=64`, `FastTSMF` (`3,794 s`) nhanh hơn `StandardMF (rank=r, sparse 30it: 16,491 s)` **`4,35×`** và `(rank=k, sparse 30it: 15,100 s)` **`3,98×`**. Riêng ở `BD-8K r=256`, `StandardMF (rank=k=39, sparse 30it)` vẫn nhanh hơn (`2,566 s` vs `6,609–7,078 s`) vì `k ≪ r`.
- **H-T3b (toàn tuyến `total_step_s`, `t=1`):** **không đạt.** `StandardMF (sparse, 30it)` chỉ mất `6,0–7,4 s` (`BD-8K`) và `23,5–25,2 s` (`BD-16K`), trong khi `FastTSMF` / `BlockSparseTSMF` mất `107,2–133,9 s` (`BD-8K`) và `759,2–1364,8 s` (`BD-16K`). Tới `95–98%` thời gian bước nằm ngoài TSMF (`KMeans` landmark + `PPMI`); `KMeans` thưa của `sklearn` còn chậm hơn đặc (`128,2 s` vs `82,5 s` tại `8K`; `1345,4 s` vs `614,2 s` tại `16K`).
- **H-T4 (bức tường RAM, `subprocess` cô lập, `scale_ram_h_t4.csv`):**
  - Mọi cấu hình đặc (`StandardMF dense f64/f32`, `w/o TSMF dense f32`) đều bị Linux OOM killer giết (`status=LOADED`, `returncode=-9`) ở cả `30K_muw02`, `50K_orig_sub` và `100K_orig` (tại `16K`, `StandardMF dense` đã dùng `14,71 GB` RAM; `w/o TSMF dense` timeout `>900 s`).
  - Đối chứng thưa bắt buộc: `StandardMF (sparse, f32, r=64, 30it)` **chạy qua được cả `30K_muw02`** (`5,73 GB`, `wall=285,3 s`, `fac=117,7 s`) **lẫn `100K_orig`** (`1,38 GB`, `wall=177,7 s`, `fac=65,8 s`). `BlockSparseTSMF (u=0,05, s=50, 4thr, 20it, landmark_n_init=1)` bị timeout `>900 s` ở `30K_muw02`, còn ở `100K_orig` đạt `fac=24,7 s` (`1,24 s/it` nhanh hơn `StandardMF sparse` `2,19 s/it`), `RAM=2,02 GB`, nhưng `wall=647,2 s` (do `landmark=160,5 s`). Không được tuyên bố "MF thường không chạy nổi ở 100K".
  - Lưu ý dữ liệu (`generated_graphs_stats.csv`): `16K` (`K=47`, `avg_deg=99,8`, `muw=0,2000`, CSR `158,6 MB`), `30K` (`K=49`, `avg_deg=99,8`, `muw=0,2000`, CSR `676,8 MB`), `100K_muw02` sinh timeout `>600 s`, `birthdeath_100k_orig` (trộn ≈ 0, `avg_deg=39,0`, CSR `153,7 MB`), còn `50K_orig_sub` cắt theo `id < 50000` chỉ còn `avg_deg=1,02` (không đại diện).
- **H-T5 (đo trực tiếp cấu hình paper `r=1.000, u=0,50, s=50`, `landmark_n_init=1`):** tại `30K_muw02`, cả `L=1, 2, 5` đều chạy xong trong `5,70 GB` RAM (`fac = 73,69 / 118,58 / 243,87 s`; `landmark = 411,5–415,5 s`; `ppmi = 17,5–17,8 s`). Tách phần chuẩn bị cố định `31,14 s`, chi phí mỗi vòng lặp khá tuyến tính (`L1→L2 = 44,89 s/it`, `L2→L5 = 41,76 s/it`, `L1→L5 = 42,55 s/it`; quy đổi 50 vòng ≈ `36,0 phút` riêng pha phân rã mỗi snapshot, hoặc `~43,2 phút` gồm `PPMI + KMeans n_init=1`). Tại `100K_orig`, `L=1` chạy xong trong `11,63 GB` RAM (`fac = 348,06 s`, `wall = 510,2 s`).

**C7. Đánh đổi tốc độ–NMI dài hạn trên 3 đồ thị Birth-Death 8K (`seed 1–3`, 10 snapshot) và kết luận tổng hợp Giai đoạn 3 (`NB4`, `buoc11-tsmf-speed`).** Nguồn CSV: `results/tsmf_speed/bd8k_acc.csv`, `results/tsmf_speed/verdicts.csv`, `results/tsmf_speed/report.md` (`Code_hash = 35f408da3501`, `Intel(R) Xeon(R) CPU @ 2.20GHz`, 4 vCPU, `Data_hash`: `4e53d52b79b6`, `e2e53ee65139`, `ecdbbe95f728`).
- **H-T2b NMI (`no_seu`, TB 10 snapshot × 3 đồ thị, đối chiếu mốc `w/o SEU = 100,00` trong `runs.csv`):**
  - `FastTSMF (u=0,05, s=10, 4thr, mu, no_seu)`: NMI **`99,91`** (`99,89–99,92`; `t10: 99,98` = `100,0/100,0/100,0`), `fac_t1_9 = 3,80 s`, `fac_t0 = 4,40 s`.
  - `FastTSMF (u=0,10, s=10, 4thr, mu, no_seu)`: NMI **`99,98`** (`99,97–100,00`; `t10: 99,91`), `fac_t1_9 = 5,20 s`, `fac_t0 = 6,31 s`.
  - `FastTSMF (u=0,50, s=10, 4thr, mu, no_seu)`: NMI **`99,61`** (`99,56–99,63`; `t10: 98,71`), `fac_t1_9 = 12,70 s`, `fac_t0 = 15,75 s` (`u=0,05` vừa nhanh hơn `3,3×` vừa cao điểm hơn `u=0,50`).
  - **Đạt tiêu chí `H-T2b` NMI** (tụt tối đa `0,09` điểm ≤ `2,0`). Không cần lo tụt NMI do giảm `u` trên Birth-Death `muw=0,2` (khác với `SYN-FIX-4096` nơi `u=0,05, 4thr` tụt xuống `91,2`).
- **Khi bật SEU Eq. 14 (`full`, `μ=16%`, TB `t=2..10`):** `FastTSMF (u=0,05, 4thr)` đạt `fac_t1_9 = 1,60 s` — nhanh hơn `w/o TSMF (svd, mu, full)` (`4,18 s`, **2,61×**), `StandardMF (rank=r, sparse, 30it)` (`3,07 s`, **1,92×**) và `StandardMF (rank=k, sparse, 30it)` (`2,11 s`, **1,32×**). Tuy nhiên NMI đều tụt dần về `80,4–81,5` ở `t10` (TB `89,5–90,2`), giống `w/o TSMF (full)` (`78,3`, TB `89,0`), xác nhận mất điểm do SEU Eq. 14 chứ không do TSMF.
- **Minh bạch nhãn trong `bd8k_acc.csv`:** dòng đặt tên `w/o TSMF (svd, mu, no_seu)` thực tế có `variant = "no_tsmf"` (do `DyGMF` không ghép đồng thời `no_tsmf` và `no_seu`), nên bật SEU `μ=16%` ở `t=2..10`. Đã ghi đúng là `w/o TSMF (svd, mu, full)` (`mu=0,16`) trong `results/runs.csv` và chú thích rõ trên hình `fig4_pareto_bd8k.png`.
- **Toàn tuyến (`total_step_s`, TB `t=2..10`):** `StandardMF (sparse, 30it)` **`5,29 s`** (`rank=k`, NMI `99,85`) và **`6,42 s`** (`rank=r`, NMI `100,00`), so với `FastTSMF (u=0,05, 4thr)` **`123,29–124,86 s`** (`landmark_s = 117,78 s` chiếm `94–95%`).
- **Tổng hợp 4 nhánh kết luận:** (1) tái lập được lợi thế `O(n³)` của paper khi dùng `exact_eig` (`25,8×` ở `8K`), chỉ giải thích §4.4/Table 3; (2) TSMF **chỉ** nhanh hơn `w/o TSMF (svd)` và `StandardMF` ở pha phân rã khi sửa nợ Eq. 11, chạy `4` luồng và giảm `u ≤ 0,05` (giữ NMI `99,91` trên BD8K); (3) ở đúng `u=0,50` của paper không thắng ổn định bản SVD, và toàn tuyến thua `StandardMF sparse` ~`19–30×` do nút thắt `KMeans + PPMI`; (4) bản MF đặc bị Linux OOM killer (`SIGKILL -9`) ở `30K/50K/100K`, nhưng bản `StandardMF (sparse)` vẫn chạy trọn vẹn `30K` (`5,73 GB`, `285 s`) và `100K` (`1,38 GB`, `178 s`). Hình xuất bản: `results/figures/tsmf_speed/fig{1..4}_*.png`.

## D. BR

**D1. Trên dữ liệu không thêm nhiễu, BR theo từng tập con không tạo khác biệt đáng kể trên SYN.** [K] Chênh lệch trung bình giữa có và không có BR không quá 0,04 điểm ở ba bộ SYN-FIX và SYN-VAR, 0,16 ở SYN-VAR sinh lại cạnh, dưới 0,5 điểm ở hai bộ gen_syn2.

**D2. BR quá mạnh làm hỏng kết quả trên dữ liệu khó (gen_syn2), khi tính trên toàn bộ C.** [H5] β = 100 cho 40,5, β = 0 cho 81,3.

**D3. Thêm cạnh nhiễu, vẫn không thấy BR giúp trên SYN.** [N] Giả thuyết H8, ngưỡng chốt trước, không đạt: với 20–30% cạnh nhiễu, có và không BR chênh không quá 0,2 điểm trên SYN-FIX, SYN-VAR và gen_syn2, dù có hay không có SEU. Paper báo BR hơn khoảng 7 điểm ở 30% nhiễu, nhưng trên Birth-Death 30K và Dublin. Bản `w/o BR` của mình vẫn đọc cụm bằng vector kỳ dị của C, nên chưa loại hết phần bi-clustering (xem D4).

**D4. Cách đọc cụm qua đồ thị hai phía có ích; số hạng BR trong hàm mục tiêu thì chưa thấy.** [I] H12 đạt: với 20-30% cạnh nhiễu, DyG-MF hơn bản vừa tắt BR vừa đọc cụm bằng K-means trên C 0,4 điểm (SYN-FIX, 9/10 seed), 1,4 (SYN-VAR, 10/10) và 9,8 (gen_syn2, 10/10). Tách từng phần: chỉ tắt BR đổi không quá 0,1 điểm; chỉ đổi cách đọc mất 0,5, 1,2 và 9,2 điểm. Vậy gần như toàn bộ chênh lệch đến từ cách đọc cụm, không được viết H12 là bằng chứng cho `β·Tr(FᵀLF)`.

**D5. Đổi β từ 0,1 (SYN) và 0 (Birth-Death, BR tắt) sang β = 20 với BR `subset_c` gần như không đổi NMI.** [K] Chạy lại exp1-3 trên seed 0-4 ngày 2026-12-20 (`buoc7-config-hien-tai`, notebook `dyg-mf-rerun-config`, code `bb050e2`, 197 phút trên Kaggle CPU 4 nhân). 84/84 dòng trong `runs.csv` có cùng `Data_hash` với `v4-merge`. DyG-MF: SYN-FIX 90,61 → 90,61, SYN-VAR 76,78 → 76,74, Birth-Death 71,85 → 71,86, SYN-VAR sinh lại 65,77 → 65,92. Chênh lớn nhất trong mọi phương pháp là 0,69 điểm, đều trên gen_syn2 (vốn đã dùng β = 20, chỉ đổi BR `subset` → `subset_c`), nhỏ hơn độ lệch chuẩn giữa seed của các dòng đó (4,7-7,4). Bật BR trên mẫu Birth-Death 2.394 nút không thay đổi gì (71,85 → 71,86). Giới hạn: một lần chạy; mẫu Birth-Death không có cạnh giữa các cụm nên không thử được BR ở nơi paper nói nó có ích; không nói được gì về Birth-Death 30K hay Dublin. Bảng "Known result" trong AGENTS.md giờ lấy từ lần chạy này.

**D6. Trên SYN-VAR sạch, tắt cả số hạng BR lẫn cách đọc cụm đồ thị hai phía (`readout="kmeans"`) vẫn không tạo mức tụt `100 → 88,9` của paper.** Đo cục bộ trên seed 0–4, `edges="keep"`, config hiện tại (r = 32, β = 20, α = 0,1, μ = 16%, BR `subset_c`): `DyG-MF` 76,74 ± 0,89; `w/o BR` 76,79 ± 0,87; `w/o BR (K-means)` 77,37 ± 0,87; `w/o SEU` 99,49 ± 0,34; `w/o SEU, w/o BR (K-means)` 99,40 ± 0,34; `oracle_seu` 96,17 ± 1,03; `oracle_seu, w/o BR (K-means)` 96,21 ± 0,34. Giới hạn: chỉ kiểm trên SYN-VAR không nhiễu.

**D7. Trên 3 đồ thị Birth-Death 8.000 nút (20% cạnh liên cụm) kèm 30% cạnh nhiễu hoạt động, số hạng BR `β·Tr(FᵀLF)` vẫn cho chênh lệch `0,00` NMI và readout đồ thị hai phía chênh không quá `0,2` điểm.** [B8K-N] Kết hợp với [B8K] (1 seed mô hình mỗi đồ thị, tham số chốt trước, không chỉnh):

| Phương pháp | 0% NMI (s1 / s2 / s3 / TB) | 0% t10 | 30% NMI (s1 / s2 / s3 / TB) | 30% t10 | 30% Recall | Giây/bước (30%) |
|---|---|---|---|---|---|---|
| DyG-MF | 91,9 / 89,6 / 89,8 / 90,42 | 82,11 | 91,8 / 89,2 / 89,6 / 90,19 | 81,23 | 55,5% | 440 |
| w/o BR | 91,9 / 89,6 / 89,8 / 90,42 | 82,11 | 91,8 / 89,2 / 89,6 / 90,19 | 81,23 | 55,5% | 421 |
| w/o BR (K-means) | 92,0 / 89,6 / 89,9 / 90,49 | 82,27 | 92,0 / 89,0 / 89,7 / 90,24 | 81,41 | — | 421 |
| w/o SEU | 100,0 / 100,0 / 100,0 / 100,00 | 99,96 | 99,9 / 99,8 / 99,9 / 99,85 | 99,76 | 100% | 1.110 |
| w/o SEU, w/o BR | 100,0 / 100,0 / 100,0 / 100,00 | 99,96 | 99,9 / 99,8 / 99,9 / 99,85 | 99,76 | 100% | 1.049 |
| MF thường | 99,9 / 99,8 / 99,8 / 99,85 | 99,70 | 99,9 / 100,0 / 99,9 / 99,94 | 99,99 | — | 20 |

- **Tách riêng BR ở 30% nhiễu:** `DyG-MF − w/o BR = +0,00 / +0,00 / +0,00` (TB `0,00`); `w/o SEU − w/o SEU, w/o BR = +0,00 / 0,00 / 0,00` (TB `0,00`). Ở mốc 0% cũng `0,00`.
- **Tách riêng readout ở 30% nhiễu:** `w/o BR − w/o BR (K-means) = −0,21 / +0,14 / −0,07` (TB `−0,05`; mốc 0%: `−0,06`).
- **Tốc độ:** ở 30% nhiễu, `MF thuong` nhanh hơn `DyG-MF` khoảng 21,6 lần (`20,4s` vs `440s/bước`) và đạt `99,94` NMI.
- Giới hạn: chỉ là quan sát trên 3 đồ thị 8.000 nút (không phải 30K của paper), 1 seed mô hình mỗi đồ thị. Với 8.000 nút, 39 cụm (~200 nút/cụm) và bậc trung bình ~90, 30% cạnh nhiễu ngẫu nhiên trải đều ra ~7.800 nút ngoài cụm (~0,7 cạnh nhiễu tới mỗi cụm khác), nên cấu trúc cụm vẫn rất rõ (`MF thuong` 99,94). Chưa giải thích được mức sụt ~7 điểm khi tắt BR của paper trên Birth-Death-30K.

**D8. Trong code của mình, với β = 20 số hạng BR quá yếu để đổi kết quả; tăng β để nó đủ mạnh thì NMI thường giảm chứ không tăng.** Đo cục bộ 2026-12-21, validation seed 100–102, r = 32, BR `subset_c`, `edges="keep"`, nhiễu 0% và 30% (`add_active_noise_edges`). "Lực" là chuẩn của gradient BR chia cho chuẩn của số hạng dữ liệu `M·Hᵀ` theo C (đã trừ trung bình hàng), tại snapshot đầu.
- **Lực ở β = 20:** 0,4% trên mẫu Birth-Death (1 seed), 0,8–1,3% trên SYN-VAR, 5–8% trên gen_syn2. Ở 8.000 nút, NMI từng snapshot của bản có và không BR trong [B8K-N] lệch tối đa 0,025 điểm trên 120 cặp. Vậy chênh `0,00` ở D7 nghĩa là số hạng BR gần như không hoạt động, không phải bằng chứng BR vô ích.
- **Quét β (bỏ SEU, đọc cụm hai phía), NMI ở β = 0 / 20 / 200 / 2.000 / 20.000:** SYN-VAR sạch 99,9 / 99,9 / 99,8 / 99,7 / 99,2; SYN-VAR 30% nhiễu 98,7 / 98,6 / 98,5 / 97,6 / 94,9; gen_syn2 sạch 88,1 / 84,8 / 78,9 / 79,0 / 66,6; gen_syn2 30% nhiễu 60,0 / 60,5 / 48,9 / 50,8 / 35,8.
- **Có dấu hiệu BR giúp khi đọc cụm bằng K-means trên C:** gen_syn2 sạch, bỏ SEU: 68,7 (β = 0) lên 75,1 (β = 200). Chỉ 3 seed, chưa kiểm chứng, vẫn thấp hơn cách đọc hai phía không BR (88,1).
- **Đọc cụm bằng vị trí lớn nhất của mỗi hàng C (như paper mô tả ở Eq. 2)** kém hơn nhiều: SYN-VAR sạch, bỏ SEU 67,5. Tăng β chỉ nâng lên 71,0.
- Giới hạn: 3 seed, script chỉ chạy tạm và không có trong repo, chưa đo lực trực tiếp trên đồ thị 8.000 nút hay Dublin. Chưa biết lực của β = 20 trong cài đặt của tác giả (r = 1.000, s = 50, 30K nút).

## E. Dữ liệu thực

E2–E7 (Wikipedia: wiki-Elec, JODIE) đã bỏ khỏi file theo yêu cầu ngày 2026-12-22; CSV gốc vẫn ở `results/real/wiki_elec_full/` và `results/real/diagnose_nmi/`.

**E1. Dublin trong paper không có nút nào lặp lại qua các ngày.** Bản `ia-contacts_dublin` khớp đúng số của paper (10.972 nút, 415.912 lượt tiếp xúc), nhưng 100% nút chỉ xuất hiện trong một trong 69 ngày, và đồ thị gộp có 304 thành phần, lớn nhất 410 nút. Vậy "415.900 cạnh" trong Bảng 1 là số lượt tiếp xúc (44.517 cạnh duy nhất). Chia thành 5 snapshot thì gần như không nút nào xuất hiện ở hai snapshot, nên paper không thể đang đo việc theo dõi nút qua thời gian trên bộ này; chưa rõ paper chia snapshot thế nào. Số: `data/real/README.md`.

**E8. Chẩn đoán chính thức dữ liệu Dublin (`ia-contacts_dublin`, chưa chạy DyG-MF).** Chạy cục bộ `scripts/diagnose_real_nmi.py --dublin`, nhãn Louvain `resolution = 1,0`, `seed = 0`, kết quả ở `results/real/diagnose_nmi/dublin_full.json` và `dublin_days.json`. Dữ liệu chuẩn bị tại `data/real/dublin_days/` (`r = 16`, `max_k = 7`, `min_landmarks = 36`, `r_below_landmarks = true`).
- **Toàn bộ 69 ngày (`disjoint`, 5 snapshot):** 10.972 nút, 44.517 cạnh duy nhất, 304 thành phần liên thông (lớn nhất 410 nút), 318 cụm Louvain (`Q_agg = 0,981`). Tỉ lệ nút mới t1–t4 là `98,5% / 99,3% / 99,8% / 98,8%` (bất khả thi với SEU `μ = 16%`). `Q_gold` TB 0,916, trần Louvain NMI 94,4, MF thường NMI 82,0. Độ ổn định nhãn trên đồ thị gộp: Louvain seed khác 99,5–99,8, greedy modularity 99,1, label propagation 84,8.
- **Top 5 ngày lớn nhất** (mỗi ngày là một đồ thị thực độc lập, 6–10 giờ; so sánh 2 cách cắt chốt trước `disjoint` và `overlap` với `width = 0,40, step = 0,15`):

| Ngày | N | E | CC | K | `Q_agg` | `disjoint`: nút mới TB / `Q_gold` / Louvain / MF | `overlap`: nút mới TB / `Q_gold` / Louvain / MF |
|---|---:|---:|---:|---:|---:|---|---|
| `2009-07-15` | 410 | 2.765 | 1 | 6 | 0,711 | 57,6% / 0,308 / 47,6 / 44,4 | 25,9% / 0,545 / 67,3 / 60,9 |
| `2009-07-16` | 318 | 1.441 | 1 | 6 | 0,695 | 63,8% / 0,252 / 40,1 / 33,7 | 28,3% / 0,505 / 65,6 / 54,6 |
| `2009-05-03` | 305 | 1.847 | 1 | 6 | 0,585 | 53,3% / 0,313 / 45,9 / 50,5 | 24,4% / 0,412 / 59,6 / 51,2 |
| `2009-07-14` | 279 | 1.639 | 2 | 9 | 0,570 | 46,1% / 0,341 / 54,6 / 47,4 | 23,9% / 0,400 / 62,4 / 54,2 |
| `2009-07-17` | 272 | 1.258 | 2 | 5 | 0,628 | 52,5% / 0,267 / 37,0 / 39,3 | 27,0% / 0,386 / 53,0 / 43,1 |

- Cả 5 ngày Dublin đều có `Q_gold > 0,25` trên `disjoint` và `0,39–0,55` trên `overlap`; độ ổn định nhãn Louvain giữa các seed trên đồ thị ngày là `80,0–93,4` (greedy modularity `60,2–80,3`).
- Giới hạn: đây là 5 ngày nhỏ (`N = 272–410`), không so 1-1 với bản 11K của paper; kết quả chạy đầy đủ trên Kaggle xem E9.

**E9. Thực nghiệm trên Top 5 ngày lớn nhất Dublin (`N = 272–410`, 5 seed/ngày, 2 chế độ cắt, nhiễu 0–30%).** [DB5] (`buoc8-dublin-days`, Kaggle CPU `dyg-mf-dublin-exp`, 24,7 phút).

| Phương pháp | `disjoint` NMI / Q / `NMI_new` / `New_sel` | `overlap` NMI / Q / `NMI_new` / `New_sel` |
|---|---|---|
| w/o SEU | **43,41** / **0,349** / 39,27 / 100% | **58,29** / **0,470** / 41,96 / 100% |
| MF thường | 40,67 / **0,349** / 37,50 / — | 54,74 / 0,442 / 40,28 / — |
| PPMI, bỏ t+1 *(nhóm)* | 19,60 / 0,138 / 11,48 / 12,1% | 35,80 / 0,284 / 12,73 / 40,3% |
| w/o BR (K-means) | 16,98 / 0,127 / 5,74 / — | 34,58 / 0,264 / 12,15 / — |
| w/o TSMF | 17,00 / 0,105 / 6,84 / 15,2% | 33,76 / 0,270 / 7,93 / 19,6% |
| SEU so với t-1 *(nhóm)* | 19,40 / 0,137 / 8,44 / 6,0% | 32,26 / 0,263 / 6,95 / 11,1% |
| DyG-MF | 15,97 / 0,127 / 6,97 / 15,2% | 31,52 / 0,262 / 7,99 / 19,6% |
| w/o BR | 16,10 / 0,128 / 6,67 / 15,2% | 31,34 / 0,262 / 7,87 / 19,6% |

- **H-D1 (`overlap`): ĐẠT.** `PPMI, bo t+1` thắng `DyG-MF` (`≥ +0,5` NMI trên `≥ 4/5` seed) ở **5/5 ngày** (`+4,51`, `+6,31`, `+3,68`, `+3,51`, `+3,38`; TB `+4,28`, Q `+0,022`), và chọn gấp đôi số nút mới (`40,3%` so với `19,6%`). `SEU so voi t-1` chỉ thắng `1/5` ngày trên `overlap` (`4/5` trên `disjoint`) do nút mới không có tâm cụm ở `t-1` để so (`New_sel` chỉ `11,1%` / `6,0%`). Dù vậy, trên cả 5 ngày cả hai vẫn thấp hơn `w/o SEU` (`+17,98` đến `+34,72` trên `overlap`) và `MF thuong` (`+14,27` đến `+32,37`).
- **H-D2 (tác dụng số hạng BR ở nhiễu 20–30%): KHÔNG ĐẠT (0/5 ngày)** ở cả `overlap` lẫn `disjoint`. Trên `overlap`, NMI giảm đều khi tăng nhiễu (`0% → 30%`: `DyG-MF` `31,52 → 26,25`, `w/o BR` `31,34 → 26,42`, `w/o SEU` `58,29 → 45,04`, `w/o SEU, w/o BR` `58,47 → 45,15`, `MF thuong` `54,74 → 40,00`). Trung bình 20–30% nhiễu: `DyG-MF − w/o BR` = `−0,06` (`overlap`, `dQ = 0,000`, `0/5` ngày) và `−0,16` (`disjoint`, `dQ = +0,002`, `0/5` ngày); cặp `w/o SEU − w/o SEU, w/o BR` = `−0,07` (`overlap`, `0/5` ngày) và `−0,30` (`disjoint`, `0/5` ngày).
- **H-D3 (tách readout đồ thị hai phía ở nhiễu 20–30%):** ngược với SYN (D4), trên Dublin đọc cụm bằng K-means trực tiếp trên `C` thường cao hơn readout đồ thị hai phía: `w/o BR − w/o BR (K-means)` TB `−2,66` trên `overlap` (`−0,65`, `−5,07`, `−8,36`, `−2,58`, `+3,38`; `dQ = +0,001`; chỉ `1/5` ngày thắng) và `−2,26` trên `disjoint` (`+0,43`, `−4,48`, `−0,37`, `−4,40`, `−2,49`; `dQ = +0,002`; `0/5` ngày thắng).
- **Lưu ý dữ liệu thực:** trên Dublin `w/o SEU` vượt `MF thuong` về NMI ở cả hai chế độ (`overlap`: `58,29` vs `54,74`; `disjoint`: `43,41` vs `40,67`). Về modularity chỉ hơn ở `overlap` (`0,470` vs `0,442`); ở `disjoint` hai bên bằng nhau (`0,3492` vs `0,3493`). Bản trước ghi "cả NMI lẫn modularity" là sai với `disjoint`.
- Giới hạn: 5 đồ thị ngày nhỏ (`N = 272–410`, nhãn thay thế Louvain), không đại diện cho đồ thị 11K của paper; mỗi ngày chỉ có 5 seed đổi khởi tạo/nhiễu.

**E10. Trên Dublin toàn bộ (10.972 nút), bản sạch không phân biệt được phương pháp với nhãn Louvain gộp; phải có cạnh nhiễu.** Kiểm tra cấu trúc cục bộ ngày 2026-12-21, chưa chạy DyG-MF, script tạm không có trong repo.

- Nhãn: Louvain (`resolution = 1,0`, `seed = 0`) trên đồ thị gộp, 318 cụm trên 304 thành phần liên thông.
- Với 5 cách cắt đã thử, chỉ đọc thành phần liên thông của từng snapshot đã đạt NMI 92,8–97,6. Paper báo không phương pháp nào quá 56,1 trên Dublin, nên nhãn hoặc cách dựng snapshot của paper khác của mình.
- Cắt mỗi ngày thành 5 cửa sổ chồng lấn (`0,40/0,15`), đo ở snapshot 2: thêm 10% cạnh nhiễu, thành phần liên thông còn 2,3, Louvain 89,0; thêm 30% còn 0,0 và 81,8.
- Giới hạn: một seed nhãn, một seed nhiễu. Kế hoạch chạy mô hình, chốt trước khi xem điểm: `docs/superpowers/plans/2026-12-21-dublin-11k.md`.

**E11. Dublin toàn bộ (10.972 nút), 30% cạnh nhiễu: BR không giúp, SEU làm NMI giảm dần qua các snapshot, MF thường vượt mọi biến thể DyG-MF.** [K] `buoc10-dublin-11k`, notebook Kaggle CPU `dyg-mf-dublin-11k` (10,9 giờ, `Data_hash` sạch `9562ba5304e0` khớp bản local, bản 30% nhiễu `692b12bbe248`). Tham số và ngưỡng chốt trước: `docs/superpowers/plans/2026-12-21-dublin-11k.md`. Điểm từng snapshot: `results/real/dublin_full/scores.csv`.

- NMI trung bình 5 snapshot, ở 30% / 0% nhiễu: DyG-MF `50,3 / 56,9`, w/o BR `50,3 / 57,1`, w/o SEU `69,9 / 82,3`, w/o SEU + w/o BR `70,0 / 83,2`, MF thường `71,5 / 86,5`, Louvain từng snapshot `81,6 / 97,7`, thành phần liên thông `0,2 / 97,6`.
- **BR:** ngưỡng chốt trước (chênh từ 0,5 điểm ở cả hai cặp) không đạt. Ở 30% nhiễu, DyG-MF trừ w/o BR là `−0,07` (seed 0) và `−0,03` (seed 1); w/o SEU trừ w/o SEU + w/o BR là `+0,04` và `−0,10`. Paper báo `+6,5` (52,8 so với 46,3).
- **SEU:** DyG-MF giảm từ `69` ở snapshot 1 xuống `38–39` ở snapshot 5 (30% nhiễu), còn w/o SEU giữ `68–73`. Mỗi bước có `1.247–1.571` nút mới nhưng ngân sách 16% chỉ cập nhật `895–936` nút, và trong đó chỉ `11–18%` là nút mới. NMI trên nút mới `24–55`.
- **Eq. 14 trên PPMI, bỏ t+1:** hơn DyG-MF `+1,7` (30%) và `+8,8` (0%), vẫn thua w/o SEU. Bản sạch chọn `36–41%` nút mới, bản 30% nhiễu chỉ `4–6%`.
- **Cách đọc cụm:** readout đồ thị hai phía hơn K-means trên `C` `+3,5` (30%) và `+5,8` (0%), ngược với Top 5 ngày (E9, H-D3).
- **w/o TSMF** hơn DyG-MF khoảng 3 điểm ở cả hai mức và nhanh hơn 4 lần.
- **Thời gian** (giây mỗi bước, bỏ snapshot đầu, 30% nhiễu): DyG-MF `428`, w/o SEU `824`, MF thường `21`. SEU nhanh gần gấp đôi w/o SEU, nhưng vẫn chậm hơn MF thường 20 lần.
- **Giới hạn:** một đồ thị, một seed nhiễu, 1–3 seed khởi tạo. Hết giờ trước khi chạy: seed 1 bản sạch (DyG-MF, w/o SEU, w/o SEU + w/o BR), mọi biến thể DyG-MF ở seed 2, và 2 biến thể phụ ở seed 1–2. Bản sạch tầm thường (E10), nên chỉ dòng 30% nhiễu dùng được để so phương pháp. DyG-MF sạch `56,9` gần `56,1` của paper chỉ là trùng số: nhãn khác, và thành phần liên thông đã đạt `97,6`.

## F. Minh họa từng bước (một lần chạy, không phải bằng chứng mới)

Hình: `results/figures/steps/<dataset>/dyg_mf__vs__w_o_seu/` (A0-A7, B1-B4, `meta.json`), sinh bằng `python scripts/visualize_steps.py --dataset all --method "DyG-MF" --compare "w/o SEU"`, máy local, seed 0, config hiện tại (r = 32, β = 20, BR `subset_c`, μ = 16%). Snapshot t được chọn tự động: snapshot có nhiều nút đổi cụm bị SEU bỏ sót nhất.

| | t | Nút đổi cụm bị bỏ sót ở t | Nút theo dấu | DyG-MF gán đúng | w/o SEU gán đúng |
|---|---|---|---|---|---|
| SYN-FIX | 4 | 2/12 | 57, 88 | 0/2 | 2/2 |
| SYN-VAR | 3 | 14/32 | 10, 27, 46 | 0/3 | 3/3 |
| Birth-Death | 5 | 33/41 | 1033, 1118, 33 | 1/3 | 3/3 |

- **F1. Nút bị bỏ sót giữ nguyên hàng C nên giữ nhãn cũ.** Hình B2: hàng C ở t của các nút này trùng hệt hàng ở t-1, và cụm đọc ra là cụm cũ (SYN-VAR: cả ba nút 0 → 6 vẫn được đoán 0). Bản bỏ SEU cập nhật hàng C và đoán đúng cụm mới. Đây là minh họa cho B1-B3, không thêm bằng chứng.
- **F2. Số trong hình khớp CSV, trừ chỗ đổi β.** NMI từng snapshot của DyG-MF trùng `exp3_ablation_seu.csv` (seed 0) trên SYN-FIX và SYN-VAR; Birth-Death lệch tối đa 0,04 ở 2 snapshot. SYN-VAR w/o SEU snapshot 6 cho 98,13 so với 99,06 trong CSV. Nguyên nhân: `exp3_*.csv` chạy ở `8b1e488` (`v4-merge`) với β = 0,1 cho SYN và β = 0 cho Birth-Death; `results/config.json` đổi sang β = 20, BR `subset_c` từ `buoc1-chon-r`. Chạy code hiện tại với β = 0,1 cho đúng số trong CSV. Vậy `exp3_*.csv` (và bảng "Known result" trong AGENTS.md) là số của config cũ, chưa chạy lại với config hiện tại. **Đã chạy lại 2026-12-20** (`buoc7-config-hien-tai`, xem D5): CSV mới cho 98,13 ở đúng ô này, khớp hình.
- **F3. Recall trong A3 khác `seu_recall` trên Birth-Death vì nút mới.** SYN khớp (0,9167 và 0,7266). Birth-Death: A3 bỏ nút mới xuất hiện có nhãn, trung bình theo snapshot 26,7%; `seu_recall` tính cả các nút đó, ra 0,1925, đúng CSV. Mỗi bước có 57-226 nút mới có nhãn, SEU chọn 15-22% trong số đó.
- Thời gian: OpenBLAS ở máy local mặc định 22 luồng làm Birth-Death chậm 3,4 lần (3 snapshot: 169 s, so với 50 s ở 4 luồng); script đặt mặc định 4 luồng. Cả 3 dataset, hai phương pháp: 7,5 phút.
- Giới hạn của hình: màu là cách duy nhất phân biệt cụm trong hình node-link. Kiểm tra bảng 8 màu (`palette_audit.py`, skill scientific-visualization): 4/8 màu tương phản dưới 3:1 với nền trắng, 11/28 cặp khó phân biệt khi in đen trắng. Có chú thích màu, không có ký hiệu thay thế.

## G. Đối chiếu số trong slide với CSV và paper (2026-12-21, không chạy mô hình mới)

Tính lại mọi số của nhóm trong `presentation/DyG-MF.html` từ CSV, và đối chiếu phần paper với PDF arXiv:2502.06117 (Table 1-3 đọc trực tiếp; Fig. 4-6 đo từ hình vector).

- **G1. Thời gian phải dùng cùng một quy ước.** Slide cũ trộn hai cách: N = 2.048 bỏ snapshot đầu, còn Birth-Death 8K thì tính cả. Bỏ snapshot đầu ở mọi bộ (0% nhiễu): Birth-Death 8K DyG-MF 552 s/bước so với 21 s của MF thường, khoảng 27 lần (slide cũ 621 so với 22, 29 lần).
- **G2. TSMF trên Birth-Death chạy với s = 10, không phải s = 1.** Bảng cũ gộp dưới cột "s = 1". Chỉ SYN và Dublin dùng s = 1.
- **G3. "w/o SEU giữ 99,5-100" không đúng cho mọi bộ.** Trên gen_syn2 chỉ đạt 87,6. H1 được kiểm chứng ở μ = 20%, seed 200-209; không gắn nhãn H1 cho số ở μ = 16%, seed 0-4.
- **G4. Khởi tạo gọn giảm Birth-Death 0,7 đến 7,7 điểm.** 0,7 là của "PPMI, bỏ t+1", 7,7 là của DyG-MF gốc; slide cũ chỉ ghi 0,7.
- **G6. Số đọc từ Fig. 5B của paper (thời gian theo số nút) trong slide cũ cao hơn khoảng 0,43 giờ ở mọi điểm.** Đo lại ở 1M nút: SepNE 16,3, node2vec 27,6, ROLAND 40,6, DyG-MF 9,9 giờ. Fig. 4 lệch tối đa 0,003; các cột là đường trung vị của boxplot. Fig. 5A, Fig. 6 và Table 1-3 khớp.
- **G7. Slide cũ đảo hai mục của paper:** scalability là §5.2, độ bền với nhiễu là §5.3.
- **G8. Paper có chỗ không khớp giữa lời văn, hình và bảng.** DYNMOGA trên Dublin ở 0% nhiễu khoảng 53,8 trong Fig. 6 nhưng 49,8 trong Table 2. Lời văn §5.2 ghi giảm 37,0% thời gian trên đồ thị thực; tính từ cột Avg. của Table 3 ra 28,8% (16.012 so với 22.491 s). Mức hơn "5%" và "3,8%" ở §5.1 không khớp trực tiếp với Table 2 (Flickr hơn 3,8 và 4,8 điểm, Youtube 4,2 và 3,4 điểm so với RNNGCN và ROLAND).
- **G9. Thời gian đã lưu cho thấy SEU nhanh hơn w/o SEU, nhưng DyG-MF vẫn chậm hơn MF thường ở mọi bộ đã đo.** Giây mỗi bước, trung bình, bỏ snapshot đầu, theo thứ tự MF thường / w/o TSMF / DyG-MF / w/o SEU: SYN-FIX 0,02 / 0,19 / 0,31 / 0,38; SYN-VAR 0,04 / 0,27 / 0,39 / 0,72; Dublin Top 5 (`overlap`) 0,08 / 0,19 / 0,22 / 0,29; Birth-Death mẫu 1,1 / 4,9 / 32,6 / 68,7; Birth-Death 8K 20,8 / chưa chạy / 552 / 1.075. DyG-MF chậm hơn MF thường 2,7-30 lần; bỏ SEU làm chậm thêm 1,3-2,1 lần. w/o TSMF nhanh hơn DyG-MF ở cả 4 bộ có đo, ngược với paper. Nguồn: `exp3_ablation_seu.csv`, `exp2_mf_comparison.csv`, `real/dublin_days/ablation.csv`, `birthdeath_8k/`. Chỉ so trong cùng một bộ: r (16, 32, 64) và kiểu số (float32, float64) khác nhau giữa các bộ.
- Giới hạn: số ở B14, D6 và D8 là đo cục bộ, không có CSV để tính lại; chỉ đối chiếu slide với file này.

## Giả thuyết đã bị bác bỏ

- **H4:** "số hạng cấu trúc của Eq. 14 chỉ gây hại khi sinh lại cạnh". Không đạt ngưỡng đã chốt: trên SYN-FIX bỏ số hạng này chỉ thắng 4/10 seed.
- **H6:** "SEU làm tăng độ chính xác" (xem B5).
- **H8:** "BR giúp khi có 20-30% cạnh nhiễu" trên SYN (xem D3).
- **H10:** "Eq. 14 trên PPMI, bỏ t+1, hơn SEU so với t-1". Trên SYN-VAR thắng 5/10 (giữ cạnh) và 3/10 (sinh lại). Trên gen_syn2 sinh lại cạnh còn thua 9,2 điểm, 0/10 seed. Trên mẫu Birth-Death thì hơn, 97,6 so với 91,9, nhưng đó là một đồ thị.
- **H13:** "SEU so với t-1, gọn, hơn bỏ SEU trên gen_syn2" (xem B12).

## Chưa đủ bằng chứng, không được trình bày như kết luận

- **Bản SEU nào của nhóm tốt nhất.** "SEU so với t-1" tốt hơn trên gen_syn2 sinh lại cạnh, "PPMI, bỏ t+1" tốt hơn trên mẫu Birth-Death. Trên 3 đồ thị 8.000 nút cả hai cùng chạm trần (B13), nên vẫn chưa phân định được.
- **BR không có tác dụng nói chung.** Đã kiểm tra trên SYN (D1, D3), Dublin Top 5 ngày `N = 272–410` (E9, H-D2 không đạt `0/5` ngày ở nhiễu 20–30%) và 3 đồ thị Birth-Death 8.000 nút kèm 30% nhiễu (D7, chênh `0,00`). Dublin 11K kèm 30% nhiễu cũng chênh dưới `0,1` (E11). Vẫn chưa kiểm tra trên Birth-Death 30K hay với nhãn của paper, nên không kết luận tuyệt đối BR vô ích trên mọi bộ dữ liệu/cấu hình.
- **Eq. 14 kém trên Birth-Death của paper.** Mẫu của mình có 3/9 bước đổi 17-18% nhãn; bản gốc 100K khoảng 5% mỗi bước. Cả hai đều khác mô tả trong paper: 499 cụm thay vì 40-60, bậc trung bình 39 thay vì 100, gần như không có cạnh giữa các cụm.
  - Trên 3 đồ thị 8.000 nút sinh gần mô tả của paper (39 cụm, 20% cạnh giữa các cụm, khoảng 5% nút đổi nhãn mỗi bước), Eq. 14 đạt trung bình 90,4 và tìm đúng 59% nút đổi cụm (B13). Cùng hướng với mẫu nhỏ nhưng nhẹ hơn. Vẫn chưa phải bản 30K của paper.
- **Bỏ qua nút cô lập làm bản bỏ SEU tăng từ 95,8 lên 100.** Nhiều thứ cùng đổi khi gộp, chưa tách riêng.
- **Bỏ TSMF giúp trên gen_syn2.** Trung bình hơn 6,7 điểm (giữ cạnh) và 3,4 (sinh lại cạnh), nhưng từng seed dao động từ -4,4 đến +18,1 và chưa rõ vì sao.
- **Khớp paper trên các bộ thực và bộ 30K/100K.** Chưa chạy.

## H. Đối chiếu toàn bộ file với CSV (2026-12-22, không chạy mô hình mới)

Tính lại mọi số trong file từ `results/` và `data/real/*/summary.json`.

- **Khớp:** A2-A3, B2-B3, B9-B13, C2-C4, D2-D4, D7, E1, E8-E9, E11, F và G9 (ngoài các chỗ sửa bên dưới).
- **Đã sửa theo CSV:** số cũ của `v4-merge` còn sót ở A1, B1, B4-B8, C1, D1 và mục "Bỏ TSMF giúp trên gen_syn2" (lệch tối đa 0,8 điểm, riêng B8 đổi tỉ lệ từ 6,5 lần xuống 4,5 lần). B1 trước ghi bỏ SEU thắng 5/5 ở 6 bộ khi μ = 20%; thực tế gen_syn2 giữ cạnh chỉ 4/5. D1 trước ghi "dưới 0,1 điểm" cho cả bốn bộ SYN; SYN-VAR sinh lại cạnh là 0,16. E11 ghi NMI trên nút mới theo thang 0-100.
- **Không có dữ liệu trong repo để tính lại:** B14, D6, D8 (đo cục bộ, đã ghi ở G), E10 (script tạm không lưu), F2, và các số đọc từ paper ở G6-G8. Các mục này đã ghi rõ là đo cục bộ hoặc đối chiếu paper; không dùng làm bằng chứng chính.

## I. Kiểm chứng trực tiếp mã MATLAB và các file `.p` của tác giả (2026-12-31)

Chạy trên GitHub Actions (`ubuntu-latest`, `MATLAB 26.2.0.3491903 (R2026b) Update 4`, commit `c25ce4a`, script `matlab/run_matlab_audit.m`, artifact `matlab-pcode-audit-all-3.zip` đã giải nén vào `results/matlab_audit/`). Nguồn CSV: `results/matlab_audit/{which_pcode,init_leak_test,dyesp_ablation,dynmoga_syn,dynmoga_dublin_days}.csv` và `audit_log.txt`. Xác nhận qua `which_pcode.csv` rằng `Initialize.p`, `Initialize2.p`, `Initialize3.p` và `run_DYNMOEAmain.p` đều được gọi đúng bản `.p`.

- **I1. `Initialize.p` dùng trực tiếp nhãn thật `real1` để dựng ma trận khởi tạo (`H1` xác minh là 0/1 cùng cụm; `B1` cũng rò rỉ nhãn thật tương tự).** (`results/matlab_audit/init_leak_test.csv`, `N = 128`, `k = 4`, 28 landmark trải đều 4 cụm, `label1` gồm 4 nút đại diện 4 cụm, chạy với cả `KK = 4` và `KK = 20`):
  - Giữ nguyên quan hệ cùng cụm (chỉ hoán vị tên nhãn `1→2→3→4→1`): `DiffPermH = 0,000`, `DiffPermB = 0,000`.
  - Xáo trộn nhãn `real1` (cùng `k = 4`) hoặc đổi sang `k = 2`: `DiffRandH = DiffRandB = 1,000` và `DiffDiffKH = 1,000` (cho thấy cả `H1` lẫn `B1` cỡ `28 × 32` đều phụ thuộc trực tiếp vào phân cụm thật `real1`).
  - Với `H1` (`28 × 32`), tập giá trị duy nhất là `[0, 1]`; mẫu in ra ở 4 cột cuối ứng với `label1` khớp **100%** ma trận chỉ thị cùng cụm thật `real1(landmark) == real1(label1)'`, và tỉ lệ khớp toàn ma trận `ExactMatchSameClusterH = 0,8125` (`728/896`) khớp đúng với cấu trúc khối trái `eye(28)` ghép khối phải 0/1 cùng cụm thật.
  - `Initialize2.p` (`Unrecognized function or variable 'v1'`) và `Initialize3.p` (`Unrecognized function or variable 'kk'`) báo lỗi runtime trên MATLAB R2026b ở cả `KK = 4` và `KK = 20`. Trong `dyesP.m` có sẵn nhánh `catch` fallback về khởi tạo ngẫu nhiên khi `Initialize3` lỗi.
- **I2. Chính `dyesP.m` của tác giả trên `gen_syn2` (SYN-FIX, `n = 128, T = 10`, 3 seed) không đạt 100 khi `realde = 0`; bơm nhãn đổi cụm thật vào `realde` kéo NMI tăng mạnh, còn bật BR (`alpha = 20`) làm giảm NMI ở 12/12 cặp.** (`results/matlab_audit/dyesp_ablation.csv`; do `Initialize3.p` lỗi nên `dyesP.m` rơi về nhánh khởi tạo ngẫu nhiên của chính nó; mốc `t = 1` dùng `svds(PMI, k)` đạt NMI `57,38 / 52,50 / 67,02` trên 3 seed):
  - `regen` (sinh lại cạnh, TB 3 seed `MeanNMI_t1_10` / `MeanNMI_t2_10`): `dyesP (realde=0, BR=20)` **`26,41` / `22,79`**, `BR=0` **`27,73` / `24,26`**; `dyesP (realde=changed, BR=20)` **`46,01` / `44,57`**, `BR=0` **`53,86` / `53,29`**; `standard_MF` **`89,17` / `90,02`** (`0,03 s` vs `1,28–1,49 s`).
  - `keep` (giữ cạnh, TB 3 seed `MeanNMI_t1_10` / `MeanNMI_t2_10`): `dyesP (realde=0, BR=20)` **`37,43` / `35,04`**, `BR=0` **`40,91` / `38,91`**; `dyesP (realde=changed, BR=20)` **`51,29` / `50,43`**, `BR=0` **`54,25` / `53,72`**; `standard_MF` **`84,97` / `85,35`**.
- **I3. `DYNMOGA` (`.p`, tham số mặc định `run_DYNMOGA.m`: `gen = 10, popSize = 10, cr = 0,8, mr = 0,2`) trên đồ thị gộp của Top 5 ngày Dublin chia vụn thành 14–24 cụm với modularity `Q` thấp hơn Louvain và chỉ khớp Louvain `61,36–65,14` NMI.** (`results/matlab_audit/dynmoga_dublin_days.csv` và `dynmoga_syn.csv`):
  - `2009-07-17` (`N=272`): Louvain `K=5, Q=0,6275` vs DYNMOGA `K=17, Q=0,4895` (`NMI = 62,21`).
  - `2009-07-14` (`N=279`): Louvain `K=9, Q=0,5704` vs DYNMOGA `K=17, Q=0,4037` (`NMI = 61,90`).
  - `2009-05-03` (`N=305`): Louvain `K=6, Q=0,5850` vs DYNMOGA `K=14, Q=0,4354` (`NMI = 61,36`).
  - `2009-07-16` (`N=318`): Louvain `K=6, Q=0,6946` vs DYNMOGA `K=24, Q=0,5740` (`NMI = 63,46`).
  - `2009-07-15` (`N=410`): Louvain `K=6, Q=0,7113` vs DYNMOGA `K=20, Q=0,5541` (`NMI = 65,14`).
  - Trên `gen_syn2` SYN-FIX (`n=128, T=10`), `DYNMOGA` (`gen=10, popSize=10`) dự đoán `4–14` cụm mỗi bước, đạt TB **`42,00`** (seed 1, `29,09 s`) và **`40,17`** (seed 2, `7,15 s`). Giới hạn: mới chạy ở tham số mặc định `run_DYNMOGA.m`.

## J. Tái lập công bằng trên SYN (`regen`) và Dublin 11K nhãn `DYNMOGA` (`.p`) (2026-12-31 – 2027-01-01)

Phiên bản `buoc12-reproduce-pcode` (`results/reproduce_pcode/`, `results/runs.csv`). Thực thi theo `docs/superpowers/plans/2026-12-31-reproduce-dublin-syn-with-pcode.md`: chỉ chạy 4 ablation đúng paper (`DyG-MF`, `w/o TSMF`, `w/o BR`, `w/o SEU`, thêm `DyG-MF (μ=20%)` trên SYN) đặt cạnh `MF thường` và `DYNMOGA` (`.p`, `gen=10, popSize=10, cr=0,8, mr=0,2`), không chạy biến thể SEU của nhóm, chấm thống nhất bằng `reproduction/metrics.py` (`785` dòng trong `results/reproduce_pcode/all_scores.csv`, `0` NaN). Python SYN chạy trên Kaggle CPU (`swifttwist/dyg-mf-pcode-syn`, commit `30e2de1`, 16/16 hash); MATLAB `.p` chạy trên GitHub Actions `MATLAB R2026b` (run `52982254350`, commit `5f45024`); Dublin 11K Python chạy trên 8 notebook Kaggle CPU (`swifttwist/dyg-mf-pcode-dub-*`, commit `7361e47`, 19/19 hash, `SharedPrep`).

- **J1. Probe `esP.m` / `Initialize*.p` xác nhận rò rỉ nhãn đẩy mạnh NMI ngay từ `t = 1` (`H-R5 ĐẠT`).** (`results/reproduce_pcode/esp_probe_scores.csv`, `results/pcode_reproduce_matlab/init23_probe.csv`, `gen_syn2` `n=128, t=1`, 28 landmark trải đều 4 cụm, 3 seed `1–3`):
  - `init_p_true` (`Initialize.p` với nhãn thật `real1`): NMI **`53,91 / 52,04 / 72,22`** (ARI `50,70 / 48,25 / 74,77`).
  - `init_p_rand` (`Initialize.p` với nhãn xáo trộn): NMI **`3,73 / 9,64 / 8,74`** (ARI `-0,17 / 4,06 / 0,85`).
  - `random_init` (ngẫu nhiên không dùng nhãn): NMI **`5,64 / 7,25 / 12,78`** (ARI `-0,09 / 0,04 / 0,64`).
  - Chênh `init_p_true − init_p_rand`: **`[+50,18, +42,40, +63,47]`** điểm ở `3/3` seed (ngưỡng `≥ +5,0`).
  - `Initialize2.p` báo `Unrecognized function or variable 'v1'` (hoặc sai số chiều/số đối số ở chữ ký thay thế); `Initialize3.p` báo `Unrecognized function or variable 'kk'` (hoặc quá nhiều đối số). Cả hai là lỗi cố hữu trong file `.p` trên MATLAB R2026b.

- **J2. Trên `SYN-FIX` và `SYN-VAR` (`regen`, seeds `0–4`, `r = 32, β = 20, br = subset_c`), `H-R1` và `H-R2` đều ĐẠT; `DyG-MF` thua cả `MF thường` lẫn `DYNMOGA` ở `0/5` seed.** (`results/reproduce_pcode/summary.md`, `verdicts.csv`, `Data_hash`: `ab069c6b2df6` / `a9264a14b481`):
  - **SYN-FIX (`regen`):** `DYNMOGA` `78,04 ± 1,66` (NF1 `42,91`, ARI `74,44`, Q `0,43`, `2,238 s`); `DyG-MF` `68,52 ± 1,32` (NF1 `88,27`, ARI `71,42`, Q `0,40`, `0,233 s`); `DyG-MF (μ=20%)` `74,11 ± 2,69` (`0,252 s`); `w/o TSMF` `68,55 ± 1,25` (`0,179 s`); `w/o BR` `68,52 ± 1,32` (`0,198 s`); `w/o SEU` `99,95 ± 0,11` (`0,294 s`); `MF thường` `99,33 ± 0,97` (`0,089 s`).
  - **SYN-VAR (`regen`):** `DYNMOGA` `69,42 ± 2,00` (NF1 `21,39`, ARI `58,60`, Q `0,40`, `1,943 s`); `DyG-MF` `65,92 ± 0,55` (NF1 `51,64`, ARI `60,68`, Q `0,37`, `0,316 s`); `DyG-MF (μ=20%)` `67,83 ± 1,11` (`0,328 s`); `w/o TSMF` `65,91 ± 0,99` (`0,235 s`); `w/o BR` `65,76 ± 0,74` (`0,284 s`); `w/o SEU` `100,00 ± 0,00` (`0,621 s`); `MF thường` `99,52 ± 0,45` (`0,097 s`).
  - **`H-R1` (ĐẠT):** `w/o SEU − DyG-MF` thắng `5/5` seed ở cả hai bộ (`+31,43` / `+34,08`).
  - **`H-R2` (ĐẠT):** `DyG-MF − w/o BR` = `+0,00` (`0/5`) trên `SYN-FIX` và `+0,16` (`1/5`) trên `SYN-VAR`.
  - **`H-R3` (báo cáo):** `DyG-MF − MF thường` = `-30,81` / `-33,60` (`0/5` cả hai bộ); `DyG-MF − DYNMOGA` = `-9,52` / `-3,49` (`0/5` cả hai bộ). Ngược lại `w/o SEU` vượt `DYNMOGA` `+21,91` / `+30,58` (`5/5` cả hai bộ).

- **J3. Chẩn đoán Dublin 11K có trọng số (`W_t`, `415.912` lượt tiếp xúc) và nhãn `DYNMOGA` (`per_cc_fallback`, 304 CC, `0` lỗi) xác nhận dữ liệu hết tầm thường (`H-R4_CC ĐẠT`).** (`results/reproduce_pcode/dublin_diag.json`, `Data_hash = 98c263ffaa35`):
  - Nhánh `full` `10.972 × 10.972` của `run_DYNMOEAmain.p` vượt `timeout 5 phút`; nhánh `per_cc_fallback` chạy xong trong `141,4 s` (`0` lỗi), tạo `K_total = 1.307`, `k_per_snapshot = [603, 652, 708, 745, 773]`, `active = [5166, 5760, 5820, 5846, 5590]`, `r = choose_r(ks) = 1.024 < min_landmarks = 2.583`.
  - `Q_gold_agg = 0,8698`, `Q_gold_mean = 0,8599`, `new_share = [0,2691, 0,2471, 0,2687, 0,2231]`.
  - `NMI(CC, DYNMOGA)` = **`84,69`** (`[85,23, 84,62, 84,29, 84,27, 85,04]`), giảm mạnh dưới ngưỡng `85,0` so với `97,57` của nhãn Louvain cũ (E11).

- **J4. Kết quả Dublin 11K (`0%` nhiễu, `r = 1.024`, `β = 20, α = 0,1, μ = 16%, br = subset_c, s = 10, float32`, 3 seed `0–2`) lặp lại đúng nghịch lý SEU, BR gần bằng 0 và `w/o TSMF` nhanh hơn `DyG-MF`.** (`results/reproduce_pcode/summary.md`, `all_scores.csv`):
  - `DYNMOGA` (1 seed, `per_cc_fallback`): NMI **`90,13`**, NF1 `35,93`, ARI `53,05`, Q `0,88`, `Step_s = 72,261 s`.
  - `MF thường` (3 seeds): NMI **`88,52 ± 0,09`**, NF1 `26,38`, ARI `45,04`, Q `0,88`, `Step_s = 125,861 s`.
  - `w/o SEU` (3 seeds): NMI **`87,47 ± 0,05`**, NF1 `24,50`, ARI `41,10`, Q `0,84`, `Step_s = 1787,653 s`.
  - `Thành phần liên thông`: NMI **`84,69`**, NF1 `22,64`, ARI `35,51`, Q `0,98`.
  - `w/o BR` (3 seeds): NMI **`75,79 ± 0,09`**, NF1 `16,51`, ARI `19,61`, Q `0,54`, `Step_s = 1214,716 s`.
  - `DyG-MF` (3 seeds): NMI **`75,71 ± 0,06`**, NF1 `16,73`, ARI `20,21`, Q `0,53`, `Step_s = 1332,799 s`.
  - `w/o TSMF` (3 seeds): NMI **`75,22 ± 0,04`**, NF1 `17,37`, ARI `18,39`, Q `0,57`, `Step_s = 570,878 s`.
  - **Chênh cặp NMI (`s0, s1, s2`):** `w/o SEU − DyG-MF` = `[+11,70, +11,77, +11,79]` (TB **`+11,75`**, `3/3` seed); `DyG-MF − w/o BR` = `[-0,09, -0,10, -0,05]` (TB **`-0,08`**, `0/3` seed); `DyG-MF − w/o TSMF` = `[+0,55, +0,49, +0,43]` (TB **`+0,49`**, `1/3 ≥ 0,5`); `DyG-MF − MF thường` = `[-12,70, -12,76, -12,98]` (TB **`-12,81`**, `0/3` seed).
  - **Diễn biến theo snapshot (`t0..t4`, TB 3 seed):** ở `t0` (cập nhật toàn bộ nút), `DyG-MF` (`88,28`) bằng `w/o SEU` (`88,28`), nhưng từ `t1` trở đi `DyG-MF` tụt dần **`88,28 → 78,39 → 73,14 → 69,54 → 69,20`** (tương tự `w/o BR` và `w/o TSMF`) khi mỗi bước có `22,3–26,9%` nút mới xuất hiện vượt ngân sách `μ = 16%`, trong khi `w/o SEU` giữ ổn định `86,86–88,28` và `MF thường` giữ `88,08–89,13`.
  - **Tốc độ ở `r = 1.024` (`Step_s` bỏ `t0`):** `SEU` nhanh hơn `w/o SEU` **`1,34×`**, nhưng `DyG-MF` chậm hơn `w/o TSMF` **`2,33×`** và chậm hơn `MF thường` **`10,59×`**.
  - **Giới hạn:** Dublin 11K là 1 đồ thị thực (3 seed khởi tạo mô hình, quan sát không kiểm định thống kê), chỉ chạy `0%` nhiễu với bộ siêu tham số khóa Giai đoạn 1 (chưa tune lại); `DYNMOGA` dùng nhánh `per_cc_fallback` (đặc quyền khai thác 304 thành phần liên thông rời nhau khi tạo nhãn và chạy baseline).
