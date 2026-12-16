# Báo cáo tái hiện DyG-MF

**Bài báo:** *Revisiting Dynamic Graph Clustering via Matrix Factorization* (WWW '25, arXiv:2502.06117)  
**Code gốc:** https://github.com/Clearloveyuan/DyG-MF  
**Thời điểm chạy:** 2026-12-16 11:14:39, 5 seed (0, 1, 2, 3, 4); mọi số liệu là trung bình ± độ lệch chuẩn theo seed. NMI/NF1 ở thang 0–1 (bài báo dùng thang 0–100).

## 0. Dữ liệu và thiết lập

- **SYN-FIX**: port từng bước của `Baselines/DYNMOGA/gen_syn2.m` (128 nút, 4 cụm, 10 snapshot, z=3, bậc trung bình 16, mỗi bước 3 nút/cụm đổi cụm). Mỗi seed sinh một đồ thị mới.
- **Birth-Death**: tập con của bộ Birth-Death trong `Dirth-Death/` (bộ gốc 100K nút) do `prepare_birthdeath.py` trích ra: 3 cặp cộng đồng chết→sinh + 4 cộng đồng ổn định, 2394 nút, 10 snapshot. Nút không tồn tại hoặc không thuộc cộng đồng được chọn ở thời điểm t được bỏ qua khi tính NMI/NF1. Bài báo dùng bản 30K nút, nên số liệu không so trực tiếp được.
- DyG-MF: |U| = 50% số nút, μ = 16%, λ = 0.2 (theo bài báo); s = 1 với SYN-FIX (theo bài báo), s = 10 với Birth-Death; β = 1.0 (trọng số tương đối, chọn bằng grid search trên snapshot đầu tiên); r = số cụm.
- Thời gian/bước không tính bước tính PPMI (dùng chung cho mọi phương pháp).

## 1. Tái hiện DyG-MF trên 2 bộ dữ liệu động

**SYN-FIX**: DyG-MF đạt NMI = 0.748 ± 0.062, NF1 = 0.909 ± 0.028 (bài báo: 100.0 / 100.0).

| Snapshot | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| NMI | 0.92 | 0.86 | 0.83 | 0.71 | 0.71 | 0.72 | 0.72 | 0.70 | 0.65 | 0.65 |
| NF1 | 0.98 | 0.95 | 0.94 | 0.90 | 0.90 | 0.90 | 0.90 | 0.89 | 0.87 | 0.87 |

**Birth-Death**: DyG-MF đạt NMI = 0.782 ± 0.051, NF1 = 0.820 ± 0.053 (bài báo: 99.9 / 90.2).

| Snapshot | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| NMI | 0.96 | 0.95 | 0.93 | 0.90 | 0.82 | 0.73 | 0.63 | 0.64 | 0.64 | 0.63 |
| NF1 | 0.92 | 0.97 | 0.97 | 0.95 | 0.86 | 0.78 | 0.66 | 0.70 | 0.71 | 0.68 |

**Kết luận thực nghiệm 1:** SYN-FIX: NMI trung bình 0.748 (thấp hơn mức ≈1.0 của bài báo), NMI giảm từ 0.92 ở t=0 xuống trung bình 0.69 ở nửa sau chuỗi thời gian → lỗi tích lũy qua các bước. Birth-Death: NMI trung bình 0.782 (thấp hơn mức ≈1.0 của bài báo), NMI giảm từ 0.96 ở t=0 xuống trung bình 0.65 ở nửa sau chuỗi thời gian → lỗi tích lũy qua các bước. Thực nghiệm 3 phân tích vai trò của SEU.

## 2. Temporal Separated MF (DyG-MF) vs MF thường

- *Standard MF*: Eq.(1)–(2), phân rã toàn bộ ma trận PMI n×n ở từng snapshot, không dùng thông tin thời gian.
- *MF + temporal smoothing*: Eq.(4), chính là biến thể **w/o TSMF** trong ablation của bài báo.

### SYN-FIX

| Phương pháp | NMI | NF1 | ARI | Thời gian/bước (s) | Bài báo NMI/NF1 |
|---|---|---|---|---|---|
| Standard MF | 0.919 ± 0.021 | 0.954 ± 0.029 | 0.922 ± 0.024 | 0.017 ± 0.003 | – |
| MF + temporal smoothing (w/o TSMF) | 0.801 ± 0.012 | 0.936 ± 0.004 | 0.835 ± 0.010 | 0.017 ± 0.000 | 100.0 / 100.0 |
| DyG-MF | 0.748 ± 0.062 | 0.909 ± 0.028 | 0.776 ± 0.061 | 0.030 ± 0.001 | 100.0 / 100.0 |

- NMI của DyG-MF **thấp hơn** Standard MF (0.748 vs 0.919) và **tương đương** MF + temporal smoothing (0.801).
- Thời gian/bước: DyG-MF 0.030s, Standard MF 0.017s → DyG-MF chậm hơn 1.7 lần.

### Birth-Death

| Phương pháp | NMI | NF1 | ARI | Thời gian/bước (s) | Bài báo NMI/NF1 |
|---|---|---|---|---|---|
| Standard MF | 0.988 ± 0.009 | 0.958 ± 0.034 | 0.968 ± 0.026 | 0.525 ± 0.037 | – |
| MF + temporal smoothing (w/o TSMF) | 0.975 ± 0.037 | 0.933 ± 0.107 | 0.952 ± 0.075 | 0.600 ± 0.026 | 99.9 / 90.3 |
| DyG-MF | 0.782 ± 0.051 | 0.820 ± 0.053 | 0.658 ± 0.081 | 1.867 ± 0.089 | 99.9 / 90.2 |

- NMI của DyG-MF **thấp hơn** Standard MF (0.782 vs 0.988) và **thấp hơn** MF + temporal smoothing (0.975).
- Thời gian/bước: DyG-MF 1.867s, Standard MF 0.525s → DyG-MF chậm hơn 3.6 lần.

### Thời gian theo kích thước đồ thị (SYN-FIX, T = 4, seed 0, bỏ snapshot đầu)

| Số nút | DyG-MF | DyG-MF w/o SEU (alpha=0) | Standard MF |
|---|---|---|---|
| 256 | 0.040 | 0.246 | 0.026 |
| 512 | 0.091 | 0.531 | 0.051 |
| 1024 | 0.225 | 1.309 | 0.154 |
| 2048 | 0.796 | 6.053 | 0.334 |

Ở 2048 nút, DyG-MF mất 0.796s/bước, Standard MF mất 0.334s/bước. Với ma trận đặc lưu được trong RAM, MF toàn phần chỉ tốn O(n²r) mỗi vòng lặp, nên lợi thế của việc tách ma trận chỉ thể hiện khi không thể giữ toàn bộ ma trận n×n (như Flickr/Youtube hàng triệu nút trong bài báo).

## 3. Ablation: Selective Embedding Updating (SEU)

### SYN-FIX

| Phương pháp | NMI | NF1 | ARI | Thời gian/bước (s) | Bài báo NMI/NF1 |
|---|---|---|---|---|---|
| DyG-MF | 0.748 ± 0.062 | 0.909 ± 0.028 | 0.776 ± 0.061 | 0.030 ± 0.001 | 100.0 / 100.0 |
| DyG-MF (Eq.14 nguyen ban) | 0.529 ± 0.031 | 0.799 ± 0.014 | 0.550 ± 0.030 | 0.029 ± 0.001 | – |
| DyG-MF (mu=30%) | 0.913 ± 0.031 | 0.972 ± 0.011 | 0.925 ± 0.028 | 0.032 ± 0.001 | – |
| DyG-MF w/o SEU | 0.764 ± 0.018 | 0.920 ± 0.008 | 0.795 ± 0.019 | 0.053 ± 0.001 | 99.8 / 99.8 |
| DyG-MF w/o SEU (alpha=0) | 0.913 ± 0.024 | 0.970 ± 0.009 | 0.923 ± 0.023 | 0.054 ± 0.002 | – |
| DyG-MF + SEU oracle (chan doan) | 0.921 ± 0.029 | 0.974 ± 0.010 | 0.932 ± 0.027 | 0.028 ± 0.000 | – |
| DyG-MF w/o BR | 0.750 ± 0.062 | 0.910 ± 0.028 | 0.778 ± 0.062 | 0.025 ± 0.002 | 99.0 / 99.5 |

- Tốc độ: SEU nhanh hơn cập nhật toàn bộ **1.8 lần** (0.030s so với 0.054s mỗi bước).
- Chất lượng: DyG-MF (có SEU) có NMI **thấp hơn** bản w/o SEU, α = 0 (0.748 vs 0.913) và **tương đương** bản w/o SEU, α = 1 (0.764).
- Với tập nút động lý tưởng (oracle, dùng nhãn thật, chỉ để chẩn đoán) NMI = 0.921, nên phần cập nhật nút động hoạt động đúng; chất lượng phụ thuộc vào việc Eq.(14) chọn đúng nút thay đổi.
- Eq.(14) nguyên bản (không chuẩn hóa 2 số hạng): NMI = 0.529; tăng μ lên 30%: NMI = 0.913.

### Birth-Death

| Phương pháp | NMI | NF1 | ARI | Thời gian/bước (s) | Bài báo NMI/NF1 |
|---|---|---|---|---|---|
| DyG-MF | 0.782 ± 0.051 | 0.820 ± 0.053 | 0.658 ± 0.081 | 1.867 ± 0.089 | 99.9 / 90.2 |
| DyG-MF (Eq.14 nguyen ban) | 0.795 ± 0.059 | 0.818 ± 0.062 | 0.683 ± 0.080 | 1.805 ± 0.041 | – |
| DyG-MF (mu=30%) | 0.854 ± 0.046 | 0.864 ± 0.070 | 0.768 ± 0.076 | 2.249 ± 0.037 | – |
| DyG-MF w/o SEU | 0.934 ± 0.028 | 0.927 ± 0.068 | 0.907 ± 0.057 | 6.803 ± 0.197 | 98.9 / 88.2 |
| DyG-MF w/o SEU (alpha=0) | 0.996 ± 0.003 | 0.992 ± 0.008 | 0.992 ± 0.008 | 5.875 ± 0.059 | – |
| DyG-MF + SEU oracle (chan doan) | 0.974 ± 0.028 | 0.968 ± 0.049 | 0.958 ± 0.055 | 1.569 ± 0.024 | – |
| DyG-MF w/o BR | 0.791 ± 0.043 | 0.819 ± 0.056 | 0.669 ± 0.070 | 1.133 ± 0.032 | 97.3 / 78.2 |

- Tốc độ: SEU nhanh hơn cập nhật toàn bộ **3.1 lần** (1.867s so với 5.875s mỗi bước).
- Chất lượng: DyG-MF (có SEU) có NMI **thấp hơn** bản w/o SEU, α = 0 (0.782 vs 0.996) và **thấp hơn** bản w/o SEU, α = 1 (0.934).
- Với tập nút động lý tưởng (oracle, dùng nhãn thật, chỉ để chẩn đoán) NMI = 0.974, nên phần cập nhật nút động hoạt động đúng; chất lượng phụ thuộc vào việc Eq.(14) chọn đúng nút thay đổi.
- Eq.(14) nguyên bản (không chuẩn hóa 2 số hạng): NMI = 0.795; tăng μ lên 30%: NMI = 0.854.

**Kết luận thực nghiệm 3:** Trên SYN-FIX, SEU làm giảm NMI (0.748 so với 0.913 khi cập nhật toàn bộ) trong khi bản oracle đạt 0.921: Eq.(14) bỏ sót một phần các nút thực sự đổi cộng đồng, các nút này giữ embedding cũ và lỗi tích lũy theo thời gian. Trên Birth-Death, SEU làm giảm NMI (0.782 so với 0.996 khi cập nhật toàn bộ) trong khi bản oracle đạt 0.974: Eq.(14) bỏ sót một phần các nút thực sự đổi cộng đồng, các nút này giữ embedding cũ và lỗi tích lũy theo thời gian. Bài báo báo cáo w/o SEU chỉ kém bản đầy đủ 0.2–1 điểm NMI.

## 4. Flickr (mạng thực, không có nhãn → modularity Q)

| Phương pháp | Modularity Q | Thời gian/bước (s) |
|---|---|---|
| Standard MF | 0.0824 ± 0.0084 | 0.167 ± 0.014 |
| MF + temporal smoothing (w/o TSMF) | 0.0542 ± 0.0040 | 0.166 ± 0.007 |
| DyG-MF | 0.0320 ± 0.0026 | 0.417 ± 0.002 |
| DyG-MF w/o SEU | 0.0411 ± 0.0015 | 1.296 ± 0.043 |
| *Tham chiếu: Louvain (networkx)* | 0.1769 | – |

Tập con 1000 nút hoạt động nhiều nhất của `flickr_sample.csv`, 5 snapshot tích lũy, k = 5. Bài báo đánh giá Flickr bằng NMI với nhãn sinh từ DYNMOGA, nên không so trực tiếp được.

## 5. Khác biệt so với bài báo / code gốc

- r = số cụm (giống code gốc `dyesP.m`, `Whole` có số cột bằng số cụm) thay vì r = 1000 như bài báo ghi.
- Số tâm landmark ϱ = số cụm (bài báo dùng elbow method). Eq.(7) được thay bằng nghiệm đúng của Eq.(6): tâm = trung bình của (m_t + λ m_{t−1})/(1+λ); bài báo in (1+λ) ở tử số, nhiều khả năng là lỗi in.
- Eq.(14): hai số hạng (khoảng cách hàng kề và khoảng cách tâm PMI) được chuẩn hóa theo trung bình trước khi cộng; bản nguyên gốc có trong ablation.
- β là trọng số tương đối (β = 20 của bài báo gắn với thang đo riêng của code gốc); bài báo không cho giá trị α.
- Nhãn cụm lấy bằng k-means trên hàng của C đã chuẩn hóa (như code gốc), bài báo mô tả argmax.
- NF1 được cài theo định nghĩa của Rossetti et al. (2016), không dùng thư viện `nf1`.
- Birth-Death là tập con 2394 nút, không phải bản 30K/100K của bài báo.

## 6. Chạy lại

```
python prepare_birthdeath.py          # tạo Datasets/birthdeath_sample_*.csv
python reproduction/run_experiments.py --seeds 5
```
