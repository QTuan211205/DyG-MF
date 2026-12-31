# Slide Outline — DyG-MF (24 slide, đồng bộ phiên bản hiện tại)

Đồng bộ hoàn toàn với [DESIGN_SYSTEM.md](file:///C:/Users/Admin/Documents/Projects/DyG-MF/presentation/DESIGN_SYSTEM.md) v3.0 và [DyG-MF.html](file:///C:/Users/Admin/Documents/Projects/DyG-MF/presentation/DyG-MF.html).

- **Phần Paper (`1`–`7f`, index `1`–`15`):** trình bày trung thành *Li et al., ACM Web Conference (WWW '25), arXiv:2502.06117*. Rail trên cùng dùng token `--primary` (navy).
- **Phần Kiểm chứng nhóm (`8a`–`8g`, index `16`–`22`):** số liệu từ các CSV hiện hành (`buoc3`–`buoc5`, `buoc7-config-hien-tai`, `buoc8-dublin-days`, `buoc9-birthdeath-8k-noise`, `buoc10-dublin-11k`, `buoc11-tsmf-speed`, `results/exp2_*.csv`, `results/exp3_*.csv`, `results/improve_*.csv`, `results/hypotheses/speed.csv`, `results/real/`, `results/tsmf_speed/`); riêng B14, D6, D8 là đo cục bộ ghi ở `docs/findings.md`. Rail trên cùng dùng token `--group` (teal).
- **Kết luận (`9`, index `23`):** tổng hợp điểm khớp, điểm sai khác và câu hỏi mở gửi tác giả (`docs/author_question.md`).

---

## Bản đồ toàn bộ 24 slide

| `data-go` | Mã | Tiêu đề | Nhóm | Bố cục | Nguồn dữ liệu chính |
|---:|---|---|---|---|---|
| 0 | Bìa | Revisiting Dynamic Graph Clustering via Matrix Factorization | Bìa | Editorial Navy | WWW '25 · arXiv:2502.06117 |
| 1 | `1` | Introduction | Paper | Split 2 cột | §1, Fig. 1 (PNG gốc) |
| 2 | `2` | Input – Dữ liệu đầu vào | Paper | Split + 2 ảnh | §3 (3 PNG gốc) |
| 3 | `3` | Output – Kết quả đầu ra | Paper | Sơ đồ 2 snapshot | §3 (minh họa HS1–HS6) |
| 4 | `4` | Dataset | Paper | Split (bảng + ghi chú) | Table 1 (11 dataset) |
| 5 | `5` | Related Works: hướng phân rã ma trận | Paper | Split 2 cột | §2, App. D (không công thức) |
| 6 | `5b` | Related Works: so sánh theo pipeline | Paper | Booktabs so sánh 5 bước | §2, Table 2–3 |
| 7 | `5c` | Related Works: định vị DyG-MF | Paper | Booktabs toàn rộng | §2, Table 2–3 |
| 8 | `6` | Model: pipeline của DyG-MF | Paper | SVG toàn khung | §4 (SVG `1184×548`) |
| 9 | `6b` | Model: ba thành phần | Paper | 3 cột + Eq. 13 | §4, Eq. 13 |
| 10 | `7` | Thực nghiệm: baseline và thiết lập | Paper | 3 cột (thẻ + bảng siêu tham số) | §5 (14 baseline, grid search) |
| 11 | `7b` | Thực nghiệm: kết quả chính (NMI) | Paper | SVG + 2 KPI | Table 2 |
| 12 | `7c` | Thực nghiệm: chất lượng cụm | Paper | 2 SVG song song | Fig. 4 (Modularity, Density) |
| 13 | `7d` | Thực nghiệm: độ bền với nhiễu | Paper | 2 SVG song song | Fig. 6 (5–30% cạnh nhiễu) |
| 14 | `7e` | Thực nghiệm: scalability | Paper | 2 SVG song song + dải −44,6% | Fig. 5, Table 3 |
| 15 | `7f` | Thực nghiệm: ablation | Paper | Booktabs 11 dataset + 3 ô số | Table 2 (đủ 11 cột), Table 3 |
| 16 | `8a` | Tái lập chính: SYN & mẫu Birth-Death | **Nhóm** | Split (SVG + bảng) | `buoc7-config-hien-tai` (`exp3_ablation_seu.csv`, `exp3_seu_recall.csv`, seeds 0–4), `dublin_full/` (`buoc10`) |
| 17 | `8b` | So sánh TSMF với MF thường | **Nhóm** | Split (bảng NMI + H7 | scaling + bảng tốc độ) | `exp3_ablation_seu.csv`, `exp2_tsmf_only.csv`, `exp2_scaling.csv`, `exp2_mf_comparison.csv`, `hypotheses/speed.csv`, `birthdeath_8k/`, `dublin_days/`, `dublin_full/` |
| 18 | `8c` | Ablation SEU & chẩn đoán Eq. 14 | **Nhóm** | Split (SVG cột + bảng + 3 chẩn đoán) | `improve_syn.csv` (300–309), `improve_birthdeath.csv` (3 seed), `exp3_ablation_seu.csv` & `exp3_seu_recall.csv` (0–4), B14, `dublin_full/` (`buoc10`) |
| 19 | `8d` | Kiểm chứng BR & cách đọc cụm khi có nhiễu | **Nhóm** | Split (SVG BD 8K + bảng tách vai + giới hạn) | `improve_readout.csv` (H12), `exp3_ablation_seu.csv`, D6, D8, `birthdeath_8k/` & `birthdeath_8k_noise/` (`buoc9`), `dublin_full/` (`buoc10`) |
| 20 | `8e` | Dublin toàn bộ 11K nút, có 30% cạnh nhiễu | **Nhóm** | Split (SVG NMI theo snapshot + thiết lập \| bảng) | `real/dublin_full/scores.csv` (`buoc10`, s0–2 MF thường, s0–1 cặp BR/SEU, s0 còn lại) |
| 21 | `8f` | Tốc độ phân rã TSMF (2K–16K) & đánh đổi NMI | **Nhóm** | Split (SVG log-log + SVG stacked bar \| 2 bảng + chẩn đoán) | `tsmf_speed/` (`core_h_t1`, `core_h_t2_t3`, `r256_h_t2_t3`, `large_16k_h_t2_t3`, `bd8k_acc`) |
| 22 | `8g` | Giới hạn RAM & chi phí ở quy mô 30K–100K nút | **Nhóm** | Split (SVG Peak RSS \| 2 bảng H-T4/H-T5 + chẩn đoán) | `tsmf_speed/` (`scale_ram_h_t4`, `paper_scale_h_t5`, `generated_graphs_stats`) |
| 23 | `9` | Kết luận & đối chiếu với paper | Tổng kết | 3 cột đều | `docs/findings.md`, `docs/author_question.md` |

Thanh chip trên slide Bìa trỏ tới 8 mốc chính:
- `Bối cảnh` → `1`
- `Input · Output` → `2`
- `Dataset` → `4`
- `Related Works` → `5`
- `Model` → `8`
- `Thực nghiệm Paper` → `10`
- `Kiểm chứng nhóm` → `16`
- `Kết luận` → `23`

---

## Chi tiết nội dung các slide Nhóm (`8a`–`8e`) và Kết luận (`9`)

Quy ước chung: thời gian mỗi bước **không tính snapshot đầu**; số trong ngoặc ở nhãn cuối đường là trung bình 10 snapshot; biến thể của nhóm luôn gắn nhãn `(nhóm)`; không trộn tập seed trên cùng một biểu đồ.

### Slide `8a` — Tái lập chính: SYN & mẫu Birth-Death (`buoc7-config-hien-tai`)
- **Cấu hình:** `r=32, β=20, α=0,1, μ=16%, subset_c`, seeds `0–4`.
- **SVG (trái, trục Y từ 50):** NMI theo snapshot của `DyG-MF` trên SYN-FIX (TB **90,6 ± 2,1**), SYN-VAR (**76,7 ± 0,9**), Birth-Death mẫu (**71,9 ± 0,5**), và `w/o SEU` trên SYN-VAR (**99,5**).
- **Bảng (phải):** `μ=16%` | `μ=20%` | `w/o SEU` | `Paper`:
  - SYN-FIX (giữ cạnh): `90,6` | `99,6` | `99,9` | `100*`
  - SYN-FIX (sinh lại cạnh): `68,5` | `74,1` | `99,9` | `100*`
  - SYN-VAR (giữ cạnh): `76,7` | `85,0` | `99,5` | `100*`
  - SYN-VAR (sinh lại cạnh): `65,9` | `67,8` | `100,0` | `100*`
  - Birth-Death mẫu: `71,9` | `72,7` | `100,0` *(CC=100)* | `99,9†` (bản 30K, không so 1-1)
  - Birth-Death 8K (3 đồ thị, r=64, 1 seed mô hình; chỉ là quan sát): `90,4` | — | `100,0` | `99,9†`; recall `59,3%`.
  - Dublin 11K (sạch, seed 0, nhãn Louvain): `56,9` | — | `82,3` | `56,1‡` (nhãn khác paper, chỉ trùng số; thành phần liên thông `97,6`). Chỉ `11–18%` nút SEU chọn là nút mới.
- **Chú thích:** `*` Paper không ghi rõ giữ cạnh hay sinh lại cạnh nên mốc `100*` đặt chung cho cả hai bản; `†` Paper bản 30K; `‡` Khác nhãn Louvain/DYNMOGA.
- **Recall của SEU (μ=16%):** SYN-FIX `92,6%` (giữ) / `63,9%` (sinh lại), SYN-VAR `73,0%` / `45,0%`, BD mẫu `19,3%`, BD 8K `59,3%`.
- **Lưu ý (không còn trên slide, xem `presentation/NOTES.md`; chú thích cuối slide chỉ giải nghĩa *, †, ‡):** giữ cạnh vs sinh lại: `90,6` vs `68,5` (SYN-FIX), `76,7` vs `65,9` (SYN-VAR), seeds 0–4. H1 được kiểm chứng riêng ở `μ=20%`, seeds 200–209 (10/10 seed). Mẫu BD không có cạnh nối hai cụm nên thành phần liên thông đã đạt 100.

### Slide `8b` — So sánh TSMF với MF thường
- **Bảng NMI:** `TSMF` | `TSMF s=8` | `MF toàn ma trận` | `MF thường`. TSMF mặc định dùng `s=1` (SYN, Dublin) hoặc `s=10` (Birth-Death). Lệch so với MF toàn ma trận tối đa **1,7** điểm trên 5 bộ tổng hợp. Thêm 2 dòng Dublin 11K (s0–2 MF thường, s0–1 cặp BR/SEU): sạch `82,3` vs `86,5`, 30% nhiễu `69,9` vs `71,5`; `s=8` đổi NMI ≤ 0,1 điểm, chậm gấp `4,7×` ở N=2.048.
- **SVG:** `exp2_scaling.csv` (phải, thang log) và H7 (trái dưới, `hypotheses/speed.csv`, trung vị).
- **Bảng tốc độ (phải dưới):** giây mỗi bước trên SYN-FIX | SYN-VAR | Dublin Top 5 (`overlap`) | BD mẫu | BD 8K | Dublin 11K; chỉ so theo cột vì `r` và kiểu số khác nhau.
  - MF thường: `0,02` | `0,04` | `0,08` | `1,1` | `20,8` | `20,9`
  - w/o TSMF: `0,19` | `0,27` | `0,19` | `4,9` | — | `77,7`
  - DyG-MF: `0,31` | `0,39` | `0,22` | `32,6` | `552` | `362`
  - w/o SEU: `0,38` | `0,72` | `0,29` | `68,7` | `1.075` | `805`
  - DyG-MF / MF thường: `14,1×` | `9,7×` | `2,7×` | `30,4×` | `26,5×` | `17,4×`

### Slide `8c` — Ablation SEU & chẩn đoán Eq. 14
- **SVG cột (trái, trục Y từ 0, chú giải 3 cột dưới biểu đồ, không chữ trong cột):** `improve_syn.csv` (seeds 300–309, có cả `w/o SEU`) và `improve_birthdeath.csv` (3 seed khởi tạo, không chạy `w/o SEU`).
- **Bảng (phải):** ablation gốc `exp3`, seeds 0–4, kèm recall trên BD mẫu.
- **4 chẩn đoán:** (1) số hạng `t+1` chiếm ngân sách (SYN-FIX cần `18,75%`, SYN-VAR `25%`); (2) `dyesP.m` dòng 7 có tổng trọng số `1,36/3` (B14); (3) khởi tạo gọn tăng SYN-VAR `2,1` điểm nhưng giảm BD mẫu `0,7`–`7,7` điểm; (4) Dublin 11K, 30% nhiễu: DyG-MF `50,3` (s0–1), PPMI, bỏ t+1 (nhóm) `51,8` (s0), w/o SEU `69,9` (s0–1); mỗi bước `1.247–1.571` nút mới nhưng μ=16% chỉ cập nhật `895–936` nút.

### Slide `8d` — Kiểm chứng BR & cách đọc cụm khi có nhiễu
- **SVG (trái, trục Y từ 80):** 3 đồ thị BD 8.000 nút từ bộ sinh **Derek Greene và cộng sự (ASONAM 2010, `gen-dynamic-20161220`)**, `r=64, β=20, μ=16%`, 1 seed mô hình mỗi đồ thị (quan sát). TB: `DyG-MF 0%` `90,4`, `DyG-MF 30%` và `w/o BR 30%` `90,2`, `w/o SEU 30%` và MF thường 30% `99,9`, `PPMI, bỏ t+1 (nhóm) 0%` `100,0`.
- **Bảng tách vai:** `Đủ BR` | `w/o BR` | `w/o BR + K-means` | `Δ BR`:
  - SYN-VAR, 30% nhiễu, DyG-MF: `74,2` | `74,2` | `72,3` | `+0,01`
  - SYN-VAR, 30% nhiễu, w/o SEU: `97,7` | `97,7` | `96,9` | `+0,06`
  - SYN-VAR sạch, DyG-MF: `76,7` | `76,8` | `77,4` (D6, đo cục bộ) | `−0,04`
  - BD 8K, 30% nhiễu, DyG-MF: `90,2` | `90,2` | `90,2` | `0,00`
  - BD 8K, 30% nhiễu, w/o SEU: `99,9` | `99,9` | — | `0,00`
- **H12 đạt nhờ cách đọc cụm hai phía, không phải nhờ BR** (SYN-FIX, SYN-VAR, 20–30% nhiễu: đổi sang K-means mất `0,3–2,8` điểm). Lực BR ở `β=20` chỉ bằng `0,4–1,3%` số hạng dữ liệu (D8); tăng β thường làm NMI giảm.
- **Thêm 2 dòng Dublin 11K, 30% nhiễu (s0–1):** DyG-MF `50,3` | `50,3` | `46,8` | `−0,05`; w/o SEU `69,9` | `70,0` | — | `−0,03`.
- **Giới hạn (không còn trên slide, xem `presentation/NOTES.md`):** chưa thử Birth-Death 30K; Dublin 11K mới chạy với nhãn Louvain, không phải nhãn của paper; không kết luận BR vô ích.

### Slide `8e` — Dublin toàn bộ 11K nút, có 30% cạnh nhiễu
- **SVG:** NMI theo snapshot ở 30% nhiễu (TB đa seed), trục Y từ 30: Louvain (mốc) `80–83`, MF thường và w/o SEU `68–74`, PPMI, bỏ t+1 (nhóm) và DyG-MF giảm từ `69` xuống `38–42`. w/o BR không vẽ (lệch DyG-MF ≤ 0,22 điểm).
- **Bảng TB 5 snapshot (30% NMI / Q / 0% NMI):** Louvain `81,6 / 0,762 / 97,7` (s0); thành phần liên thông `0,2 / 0,000 / 97,6` (s0); MF thường `71,5 / 0,619 / 86,5` (s0–2); w/o SEU `69,9 / 0,626 / 82,3` (30%: s0–1, 0%: s0); w/o SEU, w/o BR `70,0 / 0,628 / 83,2` (30%: s0–1, 0%: s0); w/o TSMF `53,3 / 0,369 / 59,9` (s0); PPMI, bỏ t+1 `51,8 / 0,347 / 65,7` (s0); w/o BR `50,3 / 0,337 / 57,1` (s0–1); w/o BR + K-means `46,8 / 0,360 / 51,3` (s0–1); DyG-MF `50,3 / 0,336 / 56,9` (30%: s0–1, 0%: s0).
- **Ghi chú:** Δ BR ở 30% nhiễu `−0,05` (s0 `−0,07`, s1 `−0,03`) và `−0,03` (s0 `+0,04`, s1 `−0,10`), dưới ngưỡng 0,5 đặt trước; chênh tối đa giữa các seed ≤ `0,63` điểm; mỗi bước `1.247–1.571` nút mới nhưng μ=16% chỉ cập nhật `895–936` nút (11–18% là nút mới).
- **Giới hạn (không còn trên slide, xem `presentation/NOTES.md`):** bản sạch tầm thường (thành phần liên thông `97,6`); DyG-MF sạch `56,9` gần `56,1` của paper chỉ là trùng số.
- **Bảng tốc độ ở `8b`** thêm cột Dublin 10.972 nút (0% nhiễu): MF thường `20,9`, w/o TSMF `77,7`, DyG-MF `362`, w/o SEU `805` giây mỗi bước.

### Slide `8f` — Tốc độ phân rã TSMF (2K–16K) & đánh đổi NMI (`buoc11-tsmf-speed`)
- **SVG 1 (trái trên, log-log):** `factorize_s` tại `t=1, r=64, 4 vCPU` (`2K → 16K`): `u=0,05` (`0,79 → 3,79 s`), `u=0,50` (`0,91 → 10,15 s`), `w/o TSMF svd` (`0,87 → 10,31 s`), `MF thường sparse 30it` (`0,43 → 16,49 s`).
- **SVG 2 (trái dưới, thanh chồng):** phân rã `total_step_s` trên BD 8K `r=64, t=1`: `MF thường k/r` (`6,0 / 7,4 s`), `FastTSMF u=0,05` (`107,2 s`, K-means `76,9%`), `BlockSparse u=0,05` (`133,9 s`, K-means `95,7%`).
- **Bảng 1 (`factorize_s` t=1):** `8K r=64`, `8K r=256`, `16K r=64`; ghi chú chẩn đoán `O(n³)` (`exact_eig`, H-T1: `4,1–25,8×`).
- **Bảng 2 (`bd8k_acc.csv`, 3 đồ thị × 10 snapshot):** `FastTSMF u=0,05/0,10` (`w/o SEU`) đạt `99,9–100,0` NMI; ghi chú lỗi nhãn `no_seu` trên hàng `w/o TSMF (variant="no_tsmf", full 16%)`.

### Slide `8g` — Giới hạn RAM & chi phí ở quy mô 30K–100K nút (`buoc11-tsmf-speed`)
- **SVG (trái):** đỉnh RAM cô lập (`VmHWM`, GB = MB/1000) từ `8K` đến `100K` gốc so với giới hạn `30 GB` Kaggle CPU. Điểm `OOM (−9)` vẽ dấu `×` không nối đường. Loại `50K_orig_sub` khỏi đường (bậc TB `1,02`).
- **Bảng H-T4 (`r=64`, hạn `900 s` / `30 GB`):** `9/9` phép thử đặc từ `30K` bị `SIGKILL (-9)`; `MF thường thưa` chạy `30K μw=0,2` (`5,73 GB, 285 s`) và `100K gốc` (`1,38 GB, 178 s`); `BlockSparse u=0,05` timeout `30K` và xong `100K gốc` (`2,02 GB, 647 s`).
- **Bảng H-T5 (`r=1.000, u=0,50, s=50, n_init=1`):** `30K μw=0,2` `L=1/2/5` (`5,70 GB`, ước tính 50 vòng ≈ `36,0` phút phân rã / `43,1` phút tổng mỗi snapshot); `100K gốc L=1` (`11,63 GB, wall 510,2 s`).

### Slide `9` — Kết luận & đối chiếu với paper
- **Điểm khớp:** TSMF giữ NMI gần MF toàn ma trận; SYN-FIX đạt `99,6` khi `μ=20%`; trên Dublin Top 5, `w/o SEU` có NMI cao hơn MF thường ở cả hai cách cắt (`58,3 vs 54,7`; `43,4 vs 40,7`), trên Dublin 11K thì ngược lại (`69,9 vs 71,5`); `PPMI, bỏ t+1 (nhóm)` hơn DyG-MF trên SYN, Birth-Death, Dublin.
- **Điểm sai khác:** SEU giảm NMI so với `w/o SEU`; BR chưa cho lợi ích ở 0–30% nhiễu và quá yếu ở `β=20`; cách đọc cụm tạo khác biệt lớn hơn BR; `u=0,50` không nhanh hơn `w/o TSMF` SVD, `u=0,05` tăng tốc phân rã `2,5–4,4×` nhưng K-means làm tổng bước chậm `16–20×` so với MF thường thưa; ma trận đặc OOM `9/9` từ `30K` nút trên `30 GB` RAM.
- **Giới hạn & câu hỏi** (theo [author_question.md](file:///C:/Users/Admin/Documents/Projects/DyG-MF/docs/author_question.md), bản nháp chưa gửi): `30K–100K` đã đo RAM/tốc độ nhưng chưa chấm NMI 10 snapshot ở `30K` (~7,2 giờ ước tính) và chưa sinh được `100K μw=0,2` trong 600 s; giữ cạnh và μ trên SYN; `realde`, dòng 7 của `dyesP.m`, nhãn thật truyền vào các file `.p`; số cạnh SYN-FIX ở Table 1; cách dựng 5 snapshot Dublin.

- **Slide `8e` cũ (Dữ liệu thực: Dublin Top 5 ngày)** đã bỏ khỏi deck; nội dung chuyển sang `presentation/NOTES.md`.
