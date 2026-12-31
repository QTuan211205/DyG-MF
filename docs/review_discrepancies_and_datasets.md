# Tổng hợp đối chiếu các điểm lệch với paper DyG-MF, khả năng chạy trên Kaggle và nguồn gốc dữ liệu

Ngày tổng hợp: 2026-12-31 · Tham chiếu paper: *Revisiting Dynamic Graph Clustering via Matrix Factorization* (WWW '25 / arXiv:2502.06117, `presentation/paperDyG-MF.pdf`) · Dữ liệu thực nghiệm mới nhất trong repo: `buoc7-config-hien-tai` đến `buoc11-tsmf-speed` (`results/`).

---

## 1. Tình trạng 4 vấn đề trọng tâm so với kết quả mới nhất của repo

| Mục | Nhận định ban đầu | Còn đúng không? | Chỉnh sửa / sắc thái bổ sung theo CSV mới nhất |
|---|---|---|---|
| **1. SEU ngược với bài báo** | Bỏ SEU thắng 5/5 seed trên cả 7 bộ; nguyên nhân Eq. 14 nhìn cả $t+1$ nên $\mu=16\%$ thiếu chỗ (SYN-FIX cần 18,75%, SYN-VAR cần 25%; ở $\mu=20\%$ SYN-FIX đạt 99,6). | **Còn nguyên** | Các thí nghiệm sau đó đều cùng chiều: Birth-Death 8K (`90,4` vs `100,0`), Dublin Top 5 ngày `overlap` (`31,52` vs `58,29`), Dublin 11K 30% nhiễu (`50,28` vs `69,92`). Các biến thể SEU của nhóm (`SEU so với t-1`, `PPMI, bỏ t+1`) cải thiện mạnh nhưng vẫn chưa thắng ổn định `w/o SEU` (H13 không đạt). |
| **2. BR không có tác dụng** | Paper báo hơn 7–11 điểm; repo chênh $<0,2$ điểm trên SYN, Birth-Death 8K, Dublin kể cả ở 30% nhiễu. | **Số liệu vẫn vậy, cần sửa cách nói** | Không nên kết luận tuyệt đối *"BR không có tác dụng nói chung"*. Mục D8 cho thấy ở $\beta=20$ gradient BR chỉ bằng `0,4–1,3%` gradient dữ liệu (gần như chưa phát lực), và nhóm chưa chạy Birth-Death 30K hay nhãn gốc của paper trên Dublin. Cách nói chính xác: **chưa thấy tác dụng của số hạng BR (`β·Tr(FᵀLF)`) trong các bộ dữ liệu và cấu hình đã thử** (còn phần readout hai phía có ích trên SYN nhiễu và Dublin 11K). |
| **3. TSMF không nhanh hơn như paper nói** | Ở 50% landmark, TSMF không nhanh hơn ổn định so với `w/o TSMF`; toàn tuyến chậm hơn MF thường 20–30× do K-means chọn landmark và PMI. | **Còn nguyên (đã xác nhận chính thức qua `buoc11-tsmf-speed`)** | Ở đúng $u=0,50$ của paper, `FastTSMF (4thr)` vẫn không thắng ổn định `w/o TSMF (svd)` (`1,00–1,31×`, `H-T2a` FAIL), và toàn tuyến vẫn chậm hơn `StandardMF (sparse)` **19–30×** vì `KMeans + PPMI` chiếm 94–98% thời gian (`H-T3b` FAIL). Sắc thái mới: chỉ riêng pha phân rã mới nhanh hơn (`2,2–2,7×` vs SVD; `1,5–4,35×` vs `StandardMF`) nếu tối ưu Eq. 11, chạy 4 luồng và **giảm landmark xuống $u \le 0,05$** (đánh đổi tụt NMI trên `SYN-FIX-4096`: `99,7 → 91,2`). |
| **4. Phần khớp (`w/o SEU` bằng/hơn paper $\Rightarrow$ TSMF đúng)** | Bản bỏ SEU đạt bằng hoặc hơn paper, chứng tỏ phần phân rã hoạt động đúng. | **Đúng, kèm 2 lưu ý phạm vi** | (a) Không lấy điểm `100` trên **Birth-Death mẫu (2.394 nút)** làm bằng chứng MF mạnh vì bộ đó không có cạnh liên cụm (thành phần liên thông cũng đạt `100`); nên dẫn **Birth-Death 8K** (20% cạnh liên cụm, `w/o SEU = 100,0`). (b) Không khái quát thành mọi bộ đều `99,5–100` vì `gen_syn2` đạt `87,6–88,1` và Dublin 11K 30% nhiễu đạt `69,92` (thấp hơn `MF thường` `71,48`). |

---

## 2. Tác dụng paper đưa ra & Bảng số liệu đối chiếu từ CSV

### Tổng quan: Paper tuyên bố gì vs Thực tế kiểm chứng

| Thành phần | Tác dụng paper đưa ra (`paperDyG-MF.pdf`) | Kết quả kiểm chứng trong repo |
|---|---|---|
| **SEU** *(§4.3, Eq. 14–16)* | Tách nút động ($\mu=16\%$) và nút tĩnh (84%), cố định embedding nút tĩnh để **(1) tăng NMI** (tránh nhiễu khi cập nhật nút tĩnh, tận dụng lịch sử) và **(2) giảm chi phí** (bỏ số hạng làm mượt $\alpha\|C_t - C_{t-1}\|_F^2$). | **Độ chính xác ngược hẳn paper:** `w/o SEU` thắng trên mọi bộ đã chạy. **Tốc độ** chỉ nhanh hơn `w/o SEU` trong nội bộ DyG-MF (1,3–4,5×). |
| **BR** *(§4.2, Thm. 2–3, Eq. 13)* | Thêm $\beta\operatorname{Tr}(F^T L_S F)$ trên từng tập con để đồng tối ưu embedding + phân cụm, **lọc cạnh nhiễu** và tăng độ bền (paper báo tăng `+1` đến `+11,1` sạch; `+6,5` đến `+7` ở 30% nhiễu). | **Chưa thấy tác dụng của số hạng BR:** chênh $\approx 0$ ($\le 0,43$ trên SYN, `0,00` trên BD-8K, $\le 0,32$ trên Dublin ở 30% nhiễu). Ở $\beta=20$, gradient BR chỉ bằng `0,4–1,3%` gradient dữ liệu. |
| **TSMF** *(§4.1 & §4.4, Eq. 6–11)* | Chia nút thành $s$ tập con quanh 50% temporal landmarks để **(1) giảm độ phức tạp** từ $O(n^3)$, chạy được 100K–3,2M nút (nhanh hơn `w/o TSMF` 14–20×, nhanh hơn SepNE 44,6%) mà **(2) không giảm NMI** (Theorem 1). | **Giữ được NMI**, nhưng **tốc độ không như paper:** ở đúng $u=0,50$ không thắng ổn định `w/o TSMF (svd)` (`1,00–1,31×`); toàn tuyến chậm hơn `StandardMF (sparse)` **19–30×** do `KMeans + PPMI` chiếm 94–98% thời gian. Chỉ thắng riêng pha phân rã khi hạ $u\le 0,05$ + 4 luồng. |
| **Khung MF trên PPMI + TSMF** *(§3, Eq. 2, Thm. 1)* | Phân rã PMI không âm có chuẩn hóa hàng tương đương spectral clustering, đồng tối ưu embedding và cụm; TSMF giữ nhất quán giữa các tập con. | **Khớp:** khi tắt SEU đạt bằng hoặc hơn paper trên SYN-FIX (`99,90`), SYN-VAR (`99,49`), BD-8K (`100,00`). |

### 2.1. SEU — NMI (0–100) & Recall tìm nút đổi cụm

Nguồn: `results/exp3_ablation_seu.csv`, `results/exp3_seu_recall.csv`, `results/runs.csv`.

| Bộ dữ liệu | Paper: DyG-MF vs w/o SEU | Repo: DyG-MF ($\mu=16\%$) | Recall SEU ($\mu=16\%$) | Repo: DyG-MF ($\mu=20\%$) | Repo: w/o SEU | Chênh (DyG-MF − w/o SEU) | SEU so với $t-1$ *(nhóm)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| SYN-FIX (giữ cạnh) | 100 vs 99,8 (`+0,2`)\* | 90,61 | 92,6% | **99,60** | **99,90** | −9,29 | 99,75 |
| SYN-FIX (sinh lại cạnh) | 100 vs 99,8 (`+0,2`)\* | 68,52 | 63,9% | 74,11 | **99,95** | −31,43 | 99,95 |
| SYN-VAR (giữ cạnh) | 100 vs 96,5 (`+3,5`)\* | 76,74 | 73,0% | 85,02 | **99,49** | −22,75 | 96,46 |
| SYN-VAR (sinh lại cạnh) | 100 vs 96,5 (`+3,5`)\* | 65,92 | 45,0% | 67,83 | **100,00** | −34,08 | 97,41 |
| SYN-FIX (`gen_syn2`, giữ cạnh) | — | 79,92 | 93,9% | 84,04 | **87,63** | −7,71 | 84,84 |
| SYN-FIX (`gen_syn2`, sinh lại) | — | 43,17 | 33,7% | 46,39 | **88,10** | −44,93 | 91,65 |
| Birth-Death mẫu (2.394 nút) | 99,9 vs 98,9 (`+1,0`)† | 71,86 | 19,3% | 72,74 | **100,00** | −28,14 | 91,74 |
| Birth-Death 8K (3 đồ thị, 0% nhiễu) | 99,9 vs 98,9 (`+1,0`)† | 90,42 | 59% | — | **100,00** | −9,58 | 100,00 |
| Dublin Top 5 (`overlap`, 0% nhiễu) | — | 31,52 | 19,6% *(nút mới)* | — | **58,29** | −26,77 | 32,26 |
| Dublin 11K (0% nhiễu, bản sạch tầm thường) | 56,1 vs 54,8 (`+1,3`)‡ | 56,89 | — | — | **82,31** | −25,42 | 65,67 *(PPMI, bỏ t+1)* |
| Dublin 11K (30% nhiễu) | — *(paper không báo w/o SEU ở 30% nhiễu)* | 50,28 | 11–18% *(nút mới)* | — | **69,92** | −19,64 | 51,75 *(PPMI, bỏ t+1)* |

*\*Paper không ghi rõ giữ cạnh hay sinh lại cạnh, nên mốc paper áp dụng chung cho cả hai bản. †Paper chạy bản Birth-Death 30K nút, không so 1-1 với mẫu 2.394 nút hay bản 8K. ‡Paper dùng nhãn DYNMOGA và cách cắt chưa công bố; bản 11K sạch của repo dùng nhãn Louvain gộp (thành phần liên thông đạt 97,6), không so 1-1.*

### 2.2. BR — NMI (0–100) ở mức sạch và 30% cạnh nhiễu

Nguồn: `results/exp3_ablation_seu.csv`, `results/noise.csv`, `results/improve_readout.csv`, `results/runs.csv`.

| Bộ dữ liệu & mức nhiễu | Paper: DyG-MF vs w/o BR | DyG-MF | w/o BR | Chênh BR (DyG-MF − w/o BR) | w/o SEU | w/o SEU, w/o BR | w/o BR (K-means) |
|---|---:|---:|---:|---:|---:|---:|---:|
| SYN-FIX giữ cạnh (0% nhiễu, test 0–4) | 100 vs 99,0 (`+1,0`)\* | 90,61 | 90,61 | **0,00** | 99,90 | — | — |
| SYN-FIX sinh lại cạnh (0% nhiễu, test 0–4) | 100 vs 99,0 (`+1,0`)\* | 68,52 | 68,52 | **0,00** | 99,95 | — | — |
| SYN-VAR giữ cạnh (0% nhiễu, test 0–4) | 100 vs 88,9 (`+11,1`)\* | 76,74 | 76,79 | **−0,05** | 99,49 | — | 77,37 *(local)* |
| SYN-VAR sinh lại cạnh (0% nhiễu, test 0–4) | 100 vs 88,9 (`+11,1`)\* | 65,92 | 65,76 | **+0,16** | 100,00 | — | — |
| SYN-FIX giữ cạnh (30% nhiễu, seed 300–309) | — | 89,51 | 89,57 | **−0,06** | 99,52 | 99,60 | 87,0 *(seed 310–319)* |
| SYN-VAR giữ cạnh (30% nhiễu, seed 300–309) | — | 73,90 | 73,97 | **−0,07** | 97,81 | 97,69 | 72,0 *(seed 310–319)* |
| SYN-FIX `gen_syn2` giữ cạnh (30% nhiễu) | — | 44,84 | 44,41 | **+0,43** | 60,22 | 59,28 | 32,0 *(seed 310–319)* |
| Birth-Death 8K (0% nhiễu, 3 đồ thị) | 99,9 vs 97,3 (`+2,6`)† | 90,42 | 90,42 | **0,00** | 100,00 | 100,00 | 90,49 |
| Birth-Death 8K (30% nhiễu, 3 đồ thị) | ~`+7` (Fig. 6A)† | 90,19 | 90,19 | **0,00** | 99,85 | 99,85 | 90,24 |
| Dublin Top 5 `overlap` (30% nhiễu) | — | 26,26 | 26,42 | **−0,16** | 45,04 | 45,15 | 28,15 |
| Dublin Top 5 `disjoint` (30% nhiễu) | — | 12,98 | 13,30 | **−0,32** | 31,69 | 31,91 | 16,37 |
| Dublin 11K (30% nhiễu) | 52,8 vs 46,3 (`+6,5`, Fig. 6B)‡ | 50,28 | 50,33 | **−0,05** | 69,92 | 69,96 | 46,79 |

*Chú thích: \*paper không ghi giữ/sinh lại; †30K, không so 1-1; ‡khác nhãn & cách cắt, không so 1-1.*

*Lưu ý tách riêng readout (D4):* trên `gen_syn2` 30% nhiễu (seed 310–319), `DyG-MF (42,0)` vs `w/o BR (42,0)` chênh `0,0`, còn đổi sang `K-means (32,0)` tụt `10,0` điểm $\Rightarrow$ lợi ích đến từ **cách đọc cụm hai phía**, không phải số hạng BR.

### 2.3. TSMF — Tốc độ pha phân rã, toàn bước & Bức tường RAM (`buoc11-tsmf-speed`)

Nguồn: `results/tsmf_speed/{core_h_t2_t3,r256_h_t2_t3,large_16k_h_t2_t3,bd8k_acc,scale_ram_h_t4,paper_scale_h_t5}.csv`.

#### Tách thời gian tại $t=1$ (Kaggle CPU 4 vCPU, đơn vị: giây)

| Bộ dữ liệu | Phương pháp | Pha phân rã (`factorize_s`) | Chọn landmark (`landmark_s`) | `PPMI_s` | Toàn bước (`total_step_s`) | NMI |
|---|---|---:|---:|---:|---:|---:|
| **SYN-FIX-4096** ($r=64$) | DyG-MF gốc (paper, $u=0,50$, 10it) | 12,28 | 3,80 | 3,48 | 20,44 | 99,0 |
| | w/o TSMF (svd, mu, 50it) | 1,91 | 3,80 | 3,48 | 10,06 | 99,7 |
| | FastTSMF ($u=0,50$, 4thr, mu) | 1,55 *(1,23×)* | 3,80 | 3,48 | 9,72 | 98,8 |
| | FastTSMF ($u=0,05$, 4thr, mu) | **1,06** *(1,80×)* | 3,80 | 3,48 | 9,22 | 91,2 |
| | StandardMF ($r$, sparse, 30it) | 0,97 | 0,00 | 0,07 | **1,24** | 99,5 |
| **BD-8K** ($r=64$) | DyG-MF gốc (paper, $u=0,50$, 10it) | 78,05 | 82,47 | 20,09 | 183,80 | 100,0 |
| | w/o TSMF (svd, mu, 50it) | 4,37 | 82,47 | 20,09 | 109,88 | 99,9 |
| | FastTSMF ($u=0,50$, 4thr, mu) | 4,39 *(1,00×)* | 82,47 | 20,09 | 109,82 | 99,8 |
| | FastTSMF ($u=0,05$, 4thr, mu) | 1,74 *(2,51×)* | 82,47 | 20,09 | 107,24 | 99,9 |
| | BlockSparseTSMF ($u=0,05$, 4thr, mu) | **1,60** *(2,73×)* | 128,16 | 2,70 | 133,88 | 99,9 |
| | StandardMF ($r$, sparse, 30it) | 3,70 | 0,00 | 2,66 | **7,37** | 100,0 |
| | StandardMF ($k$, sparse, 30it) | 2,57 | 0,00 | 2,67 | **6,02** | 99,9 |
| **BD-8K** ($r=256$) | w/o TSMF (svd, mu, 50it) | 15,64 | 77,00 | 17,98 | 113,62 | 100,0 |
| | FastTSMF ($u=0,50$, 4thr, mu) | 11,96 *(1,31×)* | 77,00 | 17,98 | 109,96 | 99,9 |
| | FastTSMF ($u=0,05$, 4thr, mu) | 7,08 *(2,21×)* | 77,00 | 17,98 | 105,21 | 99,9 |
| | StandardMF ($r$, sparse, 30it) | 12,06 | 0,00 | 2,62 | 18,13 | 100,0 |
| | StandardMF ($k$, sparse, 30it) | **2,57** | 0,00 | 2,63 | **5,88** | 99,9 |
| **BD-16K** ($r=64$) | w/o TSMF (svd, mu, 50it) | 10,32 | 614,15 | 130,82 | 765,63 | 98,2 |
| | FastTSMF ($u=0,50$, 4thr, mu) | 10,15 *(1,02×)* | 614,15 | 130,82 | 765,54 | 98,2 |
| | FastTSMF ($u=0,05$, 4thr, mu) | **3,79** *(2,72×)* | 614,15 | 130,82 | 759,23 | 98,2 |
| | StandardMF ($r$, sparse, 30it) | 16,49 | 0,00 | 6,78 | **25,19** | 100,0 |
| | StandardMF ($k$, sparse, 30it) | 15,10 | 0,00 | 6,82 | **23,51** | 99,5 |

#### Dài hạn 10 snapshot (BD-8K) & Bức tường RAM ở quy mô 30K–100K

| Thí nghiệm | Phương pháp | Trạng thái / RAM đỉnh | Pha phân rã (s) | Toàn bước / Wall (s) | NMI TB (t10) |
|---|---|---|---:|---:|---:|
| **BD-8K × 10 snap** *(TB $t=2..10$)* | FastTSMF ($u=0,50$, 4thr, `no_seu`) | OK | 12,69 | 133,74 | 99,61 (98,71) |
| | FastTSMF ($u=0,05$, 4thr, `no_seu`) | OK | 3,80 | 124,86 | **99,91** (99,98) |
| | FastTSMF ($u=0,05$, 4thr, `full` SEU) | OK | **1,60** | 123,29 | 89,55 (80,35) |
| | StandardMF ($r$, sparse, 30it) | OK | 3,06 | **6,42** | **100,00** (100,00) |
| | StandardMF ($k$, sparse, 30it) | OK | 2,11 | **5,29** | 99,85 (99,70) |
| **BD-30K ($\mu_w=0,2$)** | StandardMF / w/o TSMF (dense) | **OOM (`-9`)** | — | — | — |
| | StandardMF (sparse, f32, $r=64$, 30it) | **OK** (5,73 GB) | 117,7 | **285,3** | — |
| | BlockSparseTSMF ($u=0,05$, $s=50$, 4thr, 20it) | **TIMEOUT** (>900 s) | — | >900,3 | — |
| **BD-100K gốc** | StandardMF / w/o TSMF (dense) | **OOM (`-9`)** | — | — | — |
| | StandardMF (sparse, f32, $r=64$, 30it) | **OK** (1,38 GB) | 65,8 | **177,7** | — |
| | BlockSparseTSMF ($u=0,05$, $s=50$, 4thr, 20it) | **OK** (2,02 GB) | **24,7** | 647,2 *(lm=160,5)* | — |

### 2.4. Phần khớp — Chất lượng phân rã ma trận (`w/o SEU` & TSMF riêng lẻ)

Nguồn: `results/exp2_tsmf_only.csv`, `results/summary_report.md`, `results/runs.csv`.

| Bộ dữ liệu | Paper (`w/o SEU`) | Repo `w/o SEU` | TSMF riêng *(tắt SEU/BR)* | MF toàn ma trận *(cùng mục tiêu)* | MF thường | Spectral | Lưu ý phạm vi |
|---|---:|---:|---:|---:|---:|---:|---|
| SYN-FIX (giữ cạnh) | 99,8\* | **99,90** | 99,90 | 99,85 | 98,71 | 99,90 | Khớp / hơn paper; TSMF giữ nguyên NMI |
| SYN-FIX (sinh lại cạnh) | 99,8\* | **99,95** | 99,95 | 99,95 | 99,33 | 99,95 | Khớp / hơn paper; TSMF giữ nguyên NMI |
| SYN-VAR (giữ cạnh) | 96,5\* | **99,49** | 99,51 | 99,59 | 98,48 | 99,54 | Hơn paper; TSMF lệch −0,08 |
| SYN-VAR (sinh lại cạnh) | 96,5\* | **100,00** | 100,00 | 100,00 | 99,52 | 100,00 | Hơn paper; TSMF giữ nguyên NMI |
| Birth-Death 8K (0% nhiễu) | 98,9† | **100,00** | — | — | 99,85 | — | Có 20% cạnh liên cụm (khác cỡ 30K của paper) |
| Birth-Death mẫu (2.394 nút) | 98,9† | 100,00 | 100,00 | 98,25 | 98,82 | 81,77 | **Không có cạnh liên cụm** (CC = 100) |
| SYN-FIX (`gen_syn2`, giữ cạnh) | — | 87,63 | 88,12 | 89,33 | 85,47 | 93,14 | Dữ liệu khó hơn; TSMF kém toàn ma trận −1,21 |
| SYN-FIX (`gen_syn2`, sinh lại) | — | 88,10 | 88,04 | 89,55 | 88,89 | 92,88 | TSMF kém toàn ma trận −1,51 |
| Dublin 11K (30% nhiễu) | — | 69,92 | — | — | **71,48** | — | `MF thường` cao hơn `w/o SEU` |

*Chú thích: \*paper không ghi giữ/sinh lại; †paper chạy bản 30K, không so 1-1.*

---

## 3. Khả năng chạy 11 bộ dataset của paper theo giới hạn Kaggle CPU

**Giới hạn Kaggle CPU:** 4 vCPU (`Intel Xeon @ 2.20GHz`), **~30 GB RAM**, **12 giờ/phiên** (ngưỡng an toàn dự phòng 30%: **~8,4 giờ/notebook**). Code dùng NumPy/SciPy chạy thuần CPU nên GPU không giúp tăng tốc.

| # | Dataset (Paper Table 1) | Quy mô paper ($N$ / snap) | Khả năng trên Kaggle | Code đặc (`DyGMF`) | Code thưa (`BlockSparseTSMF`) | Hiện trạng & ghi chú thực đo |
|---|---|---|---|---|---|---|
| 1 | **SYN-FIX** | 128 / 10 | **Chạy trọn vẹn** | OK (vài phút) | OK | Đã chạy đủ ablation, nhiễu, giả thuyết. |
| 2 | **SYN-VAR** | 256 / 10 | **Chạy trọn vẹn** | OK (vài phút) | OK | Đã chạy đủ ablation, nhiễu, giả thuyết. |
| 3 | **Wikipedia** | 8.400 / 5 | **Chạy trọn vẹn** *(tách notebook)* | OK (~20–40 phút/notebook) | OK | Đã chạy toàn bộ `wiki-Elec` (7.189 nút); JODIE (9.227 nút) cũng vừa tài nguyên nhưng cần kiểm tra chất lượng nhãn tĩnh trước. |
| 4 | **Dublin** | 11.000 / 5 | **Chạy trọn vẹn** *(tách notebook)* | OK (~10,9 giờ nếu gộp; tách 2–3 notebook an toàn) | OK | Đã chạy toàn bộ 10.972 nút (`buoc10`) và Top 5 ngày nhỏ (`buoc8`, ~25 phút). |
| 5 | **Birth-Death (30K)** | 30K / 10 | **Có điều kiện** *(hoặc hạ cỡ 8K–16K)* | **Không** (OOM `-9`) | **Chạy được 1 seed / 1 method / notebook** | Đo `30K_muw02` ($r=1.000, u=0,50, s=50$, `n_init=1`): `5,70 GB` RAM, ước **~43 phút/snap** (~7,2 giờ cho 10 snap). Đủ ablation nên chạy cỡ **8K** (đã chạy). |
| 6–8 | **Expansion / Hide / Merge-Split (30K)** | 30K / 10 | **Có điều kiện** *(tương tự BD-30K)* | **Không** (OOM `-9`) | Tương tự BD-30K | Cần build thêm 3 generator từ gói `gen-dynamic-20161220` của Derek Greene. Chạy thoải mái ở cỡ **8K**. |
| 9 | **arXiv** | 28.100 / 5 | **Có điều kiện** *(chỉ bản thưa)* | **Không** (OOM) | **Có thể chạy** (5 snap nên nhẹ ~1/2 BD-30K, tách theo method) | Chưa tải vào repo; vẫn phải dùng nhãn thay thế (Louvain thay DYNMOGA). |
| 10 | **Green 100K** *(4 bộ)* | 100K / 20 | **Không chạy trọn vẹn cấu hình paper** | **Không** (OOM: $M_t$ đặc chiếm `37,3–74,5 GiB`) | Chỉ chạy được **probe 1 snapshot** | `100K_muw02` sinh đồ thị đã timeout `>600 s`. Bản 100K gốc tác giả: 1 vòng $r=1.000$ mất `510 s` (`11,63 GB` RAM) $\Rightarrow$ 50 vòng × 20 snap vượt trần 12 giờ. |
| 11 | **Flickr & Youtube** | 2,3M–3,2M / 5 | **Không chạy được trọn vẹn** | **Không** | **Không** (vượt cả RAM 30 GB lẫn 12 giờ) | Riêng 1 ma trận $C$ hoặc $H$ ($3,2\text{M}\times 1.000$, f32) đã chiếm `12,8 GB`. Chỉ chạy được mẫu cắt nhỏ để đo Modularity. |

---

## 4. So sánh bộ Dublin nhóm sử dụng vs bộ Dublin của tác giả

- **Giống nhau hoàn toàn về dữ liệu gốc:** cùng bộ SocioPatterns "Infectious" tại Science Gallery Dublin (`ia-contacts_dublin`, Isella et al. 2011 [17]). File gốc có **10.972 nút**, **415.912 lượt tiếp xúc** (44.517 cạnh duy nhất, 69 ngày) — khớp chính xác với **11.000 nút / 415.900 cạnh** (làm tròn) ở Table 1 của paper.
- **Khác nhau ở cách tiền xử lý, chia snapshot và gán nhãn:**
  1. **Cách chia 5 snapshot:** 100% nút trong dữ liệu gốc chỉ xuất hiện đúng **1 ngày** (304 thành phần liên thông rời nhau, lớn nhất 410 nút). Paper không ghi cách chia 5 snapshot. Repo chạy 2 bản:
     - **Top 5 ngày (`buoc8`):** 5 ngày lớn nhất ($N=272\text{–}410$) làm 5 đồ thị độc lập (`disjoint` và `overlap`).
     - **Dublin 11K (`buoc10`):** cắt mỗi ngày thành 5 cửa sổ chồng lấn (`width=0,40, step=0,15`) rồi gộp cửa sổ thứ $t$ của cả 69 ngày vào snapshot $t$ (5.166–5.846 nút hoạt động, 22–27% nút mới/bước).
  2. **Nhãn vàng (Ground truth):** paper dùng **DYNMOGA** trên đồ thị gộp (code trong repo là `.p` MATLAB mã hóa, không chạy được); repo thay bằng **Louvain** (`resolution=1,0, seed=0`) tạo ra **318 cụm trên 304 thành phần liên thông**.
  3. **Bằng chứng nhãn/snapshot khác hẳn paper:** trên Dublin 11K sạch với nhãn Louvain gộp, chỉ đọc **thành phần liên thông** đã đạt NMI **92,8–97,6** (trên cả 5 cách cắt), trong khi Table 2 của paper không phương pháp nào vượt **56,1**. Vì vậy bản 11K chỉ dùng dòng **30% cạnh nhiễu** để so nội bộ các biến thể, không so 1-1 với số `56,1` của paper.
  4. **Cạnh lặp & tham số:** repo gộp cạnh lặp thành vô hướng không trọng số (paper không nói rõ có giữ trọng số không); bản 11K dùng $r=256, s=10$ thay vì $r=1.000, s=50$.

---

## 5. Tại sao đã biết nguyên nhân nhưng vẫn không "giải quyết" để khớp với paper?

1. **Nguyên tắc tái lập khoa học (Reproduce $\neq$ sửa thuật toán để ép khớp số):**
   - Mọi lỗi code của mình đã sửa hết (bậc SYN, mask nhãn `-1`, đảo chiều SYN-VAR, tối ưu Eq. 11 trong `FastTSMF` nhanh hơn `40–89×`).
   - Các điểm còn lệch nằm ở **chính công thức/tham số công bố trong paper** (Eq. 14 nhìn $t+1$, $\mu=16\%$, landmark 50%, chạy K-means mỗi bước). Sửa công thức đi thì thành biến thể của nhóm, không còn là reproduce DyG-MF.
2. **Nhóm đã thử sửa nhưng đụng giới hạn toán học / bản chất thuật toán:**
   - **SEU:** bỏ $t+1$ (`PPMI, bỏ t+1`, `SEU so với t-1`) đã cứu gần hết NMI bị mất (SYN-FIX `99,8`, BD mẫu `97,6`, BD-8K `100,0`), nhưng ngay cả `oracle_seu` (biết đáp án thật) cũng không thắng `w/o SEU` trên SYN-FIX/SYN-VAR/`gen_syn2`, và trên Dublin có 22–64% nút mới vượt cứng ngân sách 16%.
   - **TSMF:** ở đúng $u=50\%$, tổng khối lượng tính toán có chặn dưới lý thuyết $\rho(0,50) \ge 0,765$ nên không thắng ổn định `w/o TSMF (svd)` (`1,00–1,31×`); hạ xuống $u=5\%$ giúp nhanh hơn ở riêng pha phân rã (`2,2–2,7×`) nhưng tụt NMI trên `SYN-FIX-4096` (`99,7 → 91,2`), và toàn tuyến vẫn thua `StandardMF (sparse)` **19–30×** vì `KMeans + PPMI` chiếm 94–98% thời gian.
   - **BR:** ở $\beta=20$ gradient BR quá yếu (`0,4–1,3%` gradient dữ liệu), nhưng tăng $\beta$ lên `200 → 20.000` lại làm NMI giảm (mục D8).
3. **Khoảng trống từ phía paper và repo MATLAB gốc (`docs/author_question.md`):**
   - `dyesP.m` của tác giả không cài đúng Eq. 14 (dòng 7 có tổng trọng số `1,36/3 ≠ 1`, thiếu số hạng dịch tâm cụm) và dùng biến `realde` chưa có tài liệu để bổ sung nút động.
   - `Initialize*.p` bị mã hóa và nhận trực tiếp nhãn thật `real1`/`real2`.
   - Dữ liệu đã xử lý không được công bố đầy đủ (`birthdeath_100k` có mixing $\approx 0$ khác mô tả 0,2; Dublin không ghi cách cắt).

---

## 6. Bộ SYN giữ cạnh (`edges="keep"`) là từ paper hay nhóm tự tạo?

- **Là do nhóm tự tạo / tự chọn** (hàm `keep_static_edges` trong `reproduction/dataset.py`), **không phải dữ liệu có sẵn từ paper** và **không được paper ghi rõ**.
- **Chi tiết nguồn gốc:**
  - Paper (Appendix C, trích Kim & Han 2009 [21]) chỉ mô tả quy tắc chuyển nút giữa các cụm (SYN-FIX: 128 nút, 4 cụm, mỗi bước chuyển 3 nút/cụm; SYN-VAR: 256 nút, 4→8→4 cụm), **không công bố đồ thị**, **không ghi bậc trung bình** (Table 1 còn ghi nhầm số cạnh 1.248.231 cho 128 nút), và **không nói rõ** giữa các snapshot có giữ lại cạnh của các nút đứng yên hay sinh lại toàn bộ.
  - Bộ sinh MATLAB có sẵn trong repo baseline (`matlab/Baselines/DYNMOGA/gen_syn2.m`) **sinh lại toàn bộ cạnh ở mỗi snapshot** (`edges="regen"`).
  - Nhóm bổ sung chế độ **giữ cạnh (`edges="keep"`)** *sau khi thấy kết quả trên validation*: khi sinh lại toàn bộ cạnh, mọi nút đứng yên đều bị đổi tập láng giềng nên Eq. 14 bị nhiễu nặng; khi giữ cạnh của các nút không đổi cụm, Eq. 14 mới có cơ hội tách nút đổi cụm (giả thuyết H1 trên seed 200–209, $\mu=20\%$: SYN-FIX `99,9` vs `74,6`; SYN-VAR `85,8` vs `67,5`).
  - Vì đây là lựa chọn của nhóm sau khi xem validation và chưa có xác nhận từ tác giả (câu hỏi #1 trong `docs/author_question.md`), mọi bảng kết quả chính trong `results/summary_report.md` đều **báo cáo song song cả hai bản** (`giữ cạnh` và `sinh lại cạnh`) để đảm bảo minh bạch.

---

## 7. Kết quả kiểm chứng trực tiếp mã MATLAB và các file `.p` của tác giả (2026-12-31)

Chạy tự động trên GitHub Actions (`MATLAB R2026b`, commit `c25ce4a`, script `matlab/run_matlab_audit.m`). Toàn bộ CSV gốc đã lưu tại `results/matlab_audit/`:

### 7.1. Rò rỉ nhãn thật trong `Initialize.p` (`results/matlab_audit/init_leak_test.csv`)
- `which_pcode.csv` xác nhận gọi đúng 4 file `.p`: `Initialize.p`, `Initialize2.p`, `Initialize3.p`, `run_DYNMOEAmain.p`.
- Trên test hộp đen (`N = 128`, `k = 4`, 28 landmark trải đều 4 cụm, 4 nút `label1` thuộc 4 cụm, ở cả `KK = 4` và `KK = 20`):
  - Hoán vị tên cụm (`1→2→3→4→1`): `DiffPermH = 0,000`, `DiffPermB = 0,000`.
  - Xáo trộn nhãn `real1` (giữ nguyên `k = 4`) hoặc đổi `k = 2`: **`DiffRandH = DiffRandB = 1,000`**, **`DiffDiffKH = 1,000`**.
  - Với `H1` (`28 × 32`), tập giá trị duy nhất là `[0, 1]`; 4 cột cuối ứng với `label1` khớp **100%** ma trận chỉ thị cùng cụm thật `real1(landmark) == real1(label1)'` và `ExactMatchSameClusterH = 0,8125` (`728/896`) khớp đúng với cấu trúc khối trái `eye(28)` ghép khối phải 0/1 cùng cụm thật (`B1` cùng kích thước `28 × 32` cũng có `DiffPermB = 0`, `DiffRandB = 1,0`).
- `Initialize2.p` (`Unrecognized function or variable 'v1'`) và `Initialize3.p` (`Unrecognized function or variable 'kk'`) báo lỗi runtime trên MATLAB R2026b (nên `dyesP.m` tự rơi về nhánh `catch` khởi tạo ngẫu nhiên).

### 7.2. Ablation trực tiếp trên `dyesP.m` gốc (`results/matlab_audit/dyesp_ablation.csv`, SYN-FIX `gen_syn2`, TB 3 seed)

| Chế độ cạnh | `dyesP` (`realde=0`, BR=20) | `dyesP` (`realde=0`, BR=0) | `dyesP` (`realde=changed`, BR=20) | `dyesP` (`realde=changed`, BR=0) | `standard_MF` |
|---|---:|---:|---:|---:|---:|
| **Sinh lại cạnh (`regen`)** | 26,41 | **27,73** | 46,01 | **53,86** | **89,17** |
| **Giữ cạnh (`keep`)** | 37,43 | **40,91** | 51,29 | **54,25** | **84,97** |

- Chính `dyesP.m` gốc không đạt `100` khi `realde = 0`; bơm nút đổi cụm thật vào `realde` kéo NMI tăng **`+13,3` đến `+26,1` điểm** theo trung bình 4 cặp chế độ (tăng ở **12/12 lượt chạy**, `+9,51` đến `+27,28` điểm từng lượt); bật BR (`alpha = 20`) làm **giảm NMI ở 12/12 cặp chạy**.

### 7.3. `DYNMOGA` (`.p`, mặc định `gen=10, popSize=10`) trên SYN-FIX và Top 5 ngày Dublin (`dynmoga_syn.csv`, `dynmoga_dublin_days.csv`)

| Ngày Dublin (đồ thị gộp) | $N$ | Louvain ($K$ / $Q$) | DYNMOGA ($K$ / $Q$) | NMI (DYNMOGA vs Louvain) |
|---|---:|---:|---:|---:|
| `2009-07-17` | 272 | 5 / `0,6275` | 17 / `0,4895` | 62,21 |
| `2009-07-14` | 279 | 9 / `0,5704` | 17 / `0,4037` | 61,90 |
| `2009-05-03` | 305 | 6 / `0,5850` | 14 / `0,4354` | 61,36 |
| `2009-07-16` | 318 | 6 / `0,6946` | 24 / `0,5740` | 63,46 |
| `2009-07-15` | 410 | 6 / `0,7113` | 20 / `0,5541` | 65,14 |

- Trên `gen_syn2` SYN-FIX (`n = 128, T = 10`), `DYNMOGA` (`gen=10, popSize=10`) đạt TB `42,00` (seed 1) và `40,17` (seed 2).
- Trên Dublin từng ngày, DYNMOGA chia thành 14–24 cụm (gấp `1,9–4,0×` Louvain), modularity $Q$ thấp hơn `0,12–0,17` và chỉ khớp Louvain `61,36–65,14` NMI — giải thích trực tiếp tại sao nhãn DYNMOGA và nhãn Louvain không tương đương.
