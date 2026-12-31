# Kế hoạch chạy lại Reproduce trên Dublin 11K và SYN (dựa trên phát hiện MATLAB `.p`)

Ngày: 2026-12-31 · Trạng thái: **chờ duyệt, chưa chạy thực nghiệm** · Tham chiếu: *Revisiting Dynamic Graph Clustering via Matrix Factorization* (WWW '25 / arXiv:2502.06117), phát hiện Mục I (`docs/findings.md`, `results/matlab_audit/`).

---

## 1. Mục tiêu & Cơ sở từ phát hiện mới

Từ đợt kiểm chứng mã MATLAB `.p` trên GitHub Actions (`results/matlab_audit/`), nhóm xác nhận 3 sự kiện thực nghiệm mới:
1. **`Initialize.p` rò rỉ nhãn thật `real1`:** `H1` được xác minh trực tiếp là ma trận `[0, 1]` có khối non-landmark khớp chỉ thị cùng cụm thật `real1(landmark) == real1(label1)'` (`ExactMatchSameClusterH = 0,8125`), và `B1` cũng rò rỉ `real1` tương tự (`DiffPermB = 0`, `DiffRandB = 1,0`, `init_leak_test.csv`).
2. **`dyesP.m` gốc không đạt 100 khi `realde = 0`**, tăng vọt `+13,3` đến `+26,1` điểm (trung bình 4 cặp chế độ; tăng ở `12/12` lượt chạy) khi bơm nút đổi cụm thật vào `realde`, và bật BR (`alpha = 20`) làm giảm NMI ở `12/12` cặp (`dyesp_ablation.csv`).
3. **Nhãn `DYNMOGA` (`.p`) khác hẳn nhãn `Louvain` trên Dublin:** trên đồ thị gộp của Top 5 ngày Dublin, `DYNMOGA` (`gen=10, popSize=10`) chia thành 14–24 cụm với $Q$ thấp hơn Louvain `0,12–0,17` và chỉ khớp Louvain `61,4–65,1` NMI (`dynmoga_dublin_days.csv`).

**Mục tiêu chính của kế hoạch (Tập trung tái lập công bằng không rò rỉ nhãn):**
- **Giai đoạn 1 (lần chạy này):** chạy tái lập công bằng trên **Dublin 11K (0% nhiễu)** với **nhãn thay hẳn bằng `DYNMOGA` (`.p`)** và trên **SYN-FIX, SYN-VAR (`regen`)** — chỉ chạy **4 ablation đúng như paper** (`DyG-MF`, `w/o TSMF`, `w/o BR`, `w/o SEU`) đặt cạnh 2 baseline **`MF thường`** và **`DYNMOGA` (`.p`)**, **không** chạy các biến thể SEU của nhóm, giữ nguyên bộ siêu tham số khóa hiện tại.
- **Chẩn đoán bổ trợ MATLAB `.p`:** chạy probe cô lập trên `esP.m` / `Initialize.p` (qua wrapper tạm, không sửa file gốc) để định lượng mức NMI bị đẩy lên do rò rỉ nhãn thật ở `t = 1`, và kiểm tra tham số `Initialize2.p`/`Initialize3.p`.
- **Giai đoạn 2 (để sau, chưa chạy đợt này):** chạy lại một lượt có tune lại siêu tham số trên bộ dữ liệu/nhãn mới.

---

## 2. Thiết kế dữ liệu & Quy ước chốt trước

### 2.1. Bộ Dublin 11K (`0%` nhiễu duy nhất)

| Hạng mục | Lựa chọn chốt trước | Lý do sát paper nhất |
|---|---|---|
| **Phạm vi dữ liệu** | Toàn bộ **Dublin 11K** (`ia-contacts_dublin`, 10.972 nút, 415.912 lượt tiếp xúc, 69 ngày). Không chạy Top 5 ngày; chỉ chạy mốc **`0%` nhiễu** (không thêm cạnh nhiễu). | Khớp quy mô Table 1 & Table 2 của paper. |
| **Trọng số cạnh** | **Ma trận kề có trọng số `W_t`** (mỗi phần tử `w_ij` là số lượt tiếp xúc vô hướng giữa `i` và `j` trong cửa sổ snapshot, bỏ khuyên, đối xứng hóa). | Paper §3 & Eq. 14 định nghĩa rõ `W_t` là **weighted adjacency matrix** và Table 1 đếm đủ **415.912 lượt tiếp xúc** (không phải 44.517 cạnh nhị phân). `compute_ppmi` / `compute_ppmi_sparse` trong `reproduction/models.py` đã hỗ trợ sẵn ma trận có trọng số không âm. |
| **Cách chia 5 snapshot** | **Cắt mỗi ngày thành 5 cửa sổ chồng lấn** theo phân vị lượt tiếp xúc (`width = 0,40, step = 0,15`) rồi gộp cửa sổ thứ `t` của cả 69 ngày vào snapshot `t` (`T = 5`). | Vì 100% nút trong dữ liệu gốc chỉ xuất hiện đúng 1 ngày, cắt nối tiếp 5 đoạn trên 69 ngày tạo `98,5–99,8%` nút mới/bước (bất khả thi với SEU `μ = 16%`), còn cắt cộng dồn làm snapshot cuối trùng hệt đồ thị gộp sinh nhãn. Cửa sổ chồng lấn theo ngày giữ được `~73–78%` nút lặp lại qua các bước để SEU vận hành. |
| **Nhãn vàng (Ground truth)** | **Thay hẳn Louvain bằng `DYNMOGA` (`.p`)** ở đúng tham số mặc định của `run_DYNMOGA.m` (`gen = 10, popSize = 10, CrossoverFraction = 0,8, mutationRate = 0,2`), chạy trên **đồ thị gộp tĩnh toàn bộ** (1 snapshot, đúng Appendix C của paper). | Khớp quy trình tạo nhãn của paper (Appendix C), giữ nguyên mặc định không tăng `gen`/`popSize`. |
| **Phương án dự phòng sinh nhãn** | Nếu chạy `run_DYNMOEAmain.p` trực tiếp trên ma trận đặc `10.972 × 10.972` bị tràn RAM hoặc vượt ngưỡng thời gian trên GitHub Actions (`timeout`), **tách chạy độc lập trên từng thành phần liên thông** (304 thành phần rời nhau giữa 69 ngày, lớn nhất 410 nút — mỗi ngày chỉ tốn `~0,5–1,3 s` theo `dynmoga_dublin_days.csv`), rồi ghép mã cụm thành một vector nhãn toàn cục (không trùng ID cụm giữa các thành phần). | Toán học tương đương vì giữa các thành phần liên thông không có cạnh nối (modularity tách cộng theo thành phần liên thông), đồng thời đảm bảo chạy xong trong vài phút trên GitHub Actions. |
| **Kiểm tra cấu trúc trước khi chạy mô hình** | Sau khi có nhãn DYNMOGA, chạy `scripts/diagnose_real_nmi.py` (mở rộng đọc nhãn DYNMOGA) để ghi nhận: tổng số cụm `K`, `k_t` từng snapshot, `Q_gold`, NMI của **thành phần liên thông** (kiểm tra bản sạch còn tầm thường như Louvain `97,6` hay đã hết tầm thường), và tỉ lệ nút mới mỗi bước. | Đảm bảo tuân thủ quy tắc chẩn đoán dữ liệu trước khi chạy mô hình (`AGENTS.md`). |
| **Tham số mô hình (Giai đoạn 1)** | Giữ `β = 20, α = 0,1, μ = 16%, br = "subset_c", landmark_frac = 0,5, n_subsets = 10, n_iter = 50, float32`; **chọn `r` theo quy tắc `choose_r(ks)` (`2^m >= max_k`)** dựa trên số cụm thực tế `k_t` từ nhãn DYNMOGA (bắt buộc kiểm tra `r < min_landmarks` ở mọi snapshot; nếu `r` vượt `1.024` hoặc vượt số landmark thì dừng và báo ngay trước khi chạy Kaggle). | Theo quy tắc DYNMOGA đã chốt; đảm bảo không bị nghẽn chiều `r < k`. |

### 2.2. Bộ SYN (`regen` duy nhất, 2 bộ đúng paper)

| Hạng mục | Lựa chọn chốt trước | Ghi chú |
|---|---|---|
| **Phạm vi dữ liệu** | Chỉ **2 bộ đúng paper**: **`SYN-FIX`** (`N = 128, K = 4, T = 10`) và **`SYN-VAR`** (`N = 256, K = 4→8→4, T = 10`), mức bậc `newman` (`13` trong cụm / `3` ngoài cụm). **Không** chạy `SYN-FIX (gen_syn2)` trong vòng reproduce chính này. | Đúng 2 bộ SYN trong Table 2 của paper. |
| **Chế độ cạnh** | Chỉ **`regen`** (sinh lại toàn bộ cạnh ở mỗi snapshot, khớp hành vi của `gen_syn2.m`). | Đúng lựa chọn đã chốt (không dùng `keep`). |
| **Tham số mô hình (Giai đoạn 1)** | Giữ nguyên `results/config.json`: `r = 32, β = 20, α = 0,1, μ = 16%, br = "subset_c", landmark_frac = 0,5, n_subsets = 1, n_iter = 50, float64`. Chạy thêm dòng **`DyG-MF (μ = 20%)`** (đầu trên khoảng `16–20%` paper nêu ở §5.5). | Không tune lại ở đợt 1; tune lại ở Giai đoạn 2. |

### 2.3. Danh sách phương pháp chạy trên từng bộ (không chạy biến thể SEU của nhóm)

| Phương pháp | SYN-FIX (`regen`) | SYN-VAR (`regen`) | Dublin 11K (`0%` nhiễu, nhãn DYNMOGA) | Nền tảng chạy |
|---|:---:|:---:|:---:|---|
| **`DyG-MF` (`μ = 16%`)** | Có | Có | Có | Kaggle CPU (Python) |
| **`DyG-MF` (`μ = 20%`)** | Có | Có | Không | Kaggle CPU (Python) |
| **`w/o TSMF`** (`landmark = 100%`) | Có | Có | Có | Kaggle CPU (Python) |
| **`w/o BR`** (`β = 0`) | Có | Có | Có | Kaggle CPU (Python) |
| **`w/o SEU`** (`μ = 100%, α = 0,1`) | Có | Có | Có | Kaggle CPU (Python) |
| **`MF thường`** (`StandardMF`, hạng `k`) | Có | Có | Có | Kaggle CPU (Python) |
| **`DYNMOGA` (`.p`, `gen=10, popSize=10`)** | Có | Có | Có *(nếu chạy trực tiếp 5 snap được trên 11K; nếu quá RAM/giờ thì chạy theo thành phần liên thông như bước sinh nhãn)* | GitHub Actions (MATLAB R2026b) |

---

## 3. Chẩn đoán bổ trợ MATLAB `.p` (`esP.m` / `Initialize*.p`)

Chạy trên GitHub Actions (`MATLAB R2026b`), **không sửa đổi file gốc `matlab/Algorithm/esP.m`**:
- Tạo một file wrapper tạm trong `matlab/` (ví dụ `matlab/probe_esp_leak.m`, sao chép thân vòng lặp snapshot đầu của `esP.m` với biến đầu ra `Whole` đầy đủ để tránh lỗi `n1`/`aa1` chưa gán).
- Dữ liệu: **`SYN-FIX (gen_syn2, n = 128, t = 1)`** (3 seed `1, 2, 3`; số landmark chọn sao cho `n - |landmark| = 100` chia hết cho `50` tập con như `esP.m` yêu cầu: `|landmark| = 28, h1 = 2`).
- So sánh 3 điều kiện khởi tạo đầu vào cho `esP`:
  1. `Initialize.p` với nhãn thật `real1` (có rò rỉ nhãn).
  2. `Initialize.p` với nhãn xáo trộn ngẫu nhiên `real_rand` (cùng `k = 4`, phá rò rỉ).
  3. Khởi tạo không giám sát ngẫu nhiên `abs(randn)*0.1 + 0.05` (không dùng nhãn).
- Kiểm tra bổ sung chữ ký/kiểu đầu vào của `Initialize2.p` (lỗi `v1`) và `Initialize3.p` (lỗi `kk`) để xác nhận liệu chúng là lỗi bug cố hữu trong `.p` hay do biến môi trường/workspace.
- Xuất nhãn dự đoán ra CSV và chấm NMI bằng `reproduction/metrics.py`.

---

## 4. Tập seed, Chuẩn hóa chỉ số & Giả thuyết chốt trước

### 4.1. Tập seed (chốt trước)
- **SYN-FIX & SYN-VAR (`regen`):** **5 seed test `0–4`** (khớp toàn bộ thí nghiệm chính của repo). Xuất chính xác ma trận kề `W_Cube` của 5 seed `0–4` từ `reproduction/dataset.py` sang file `.mat`/`.csv` (ghi `Data_hash`) để `DYNMOGA` (`.p`) trên MATLAB chạy trên **đúng cùng 5 đồ thị** với Python.
- **Dublin 11K (`0%` nhiễu):** **3 seed khởi tạo mô hình `0–2`** (phù hợp ngân sách thời gian Kaggle CPU ~8,4 giờ an toàn/notebook; tách notebook theo nhóm phương pháp).

### 4.2. Chuẩn hóa chỉ số (thống nhất đa ngôn ngữ)
- Mọi phương pháp — cả Python (`DyG-MF`, `MF thường`) lẫn MATLAB (`DYNMOGA`, probe `esP`) — đều **lưu nhãn dự đoán từng snapshot ra CSV** (đánh chỉ số nút `0..N-1`, nút cô lập gắn `-1`).
- Mọi chỉ số đều được tính thống nhất bằng **một nguồn duy nhất `reproduction/metrics.py`**:
  - **NMI** (thang 0–100, chính), **NF1** (cdlib), **ARI**, **Modularity `Q`** (không phụ thuộc nhãn), và **Thời gian mỗi bước `Step_s`** (bỏ snapshot đầu `t = 0`).
  - Nút có nhãn thật `-1` (cô lập) bị bỏ qua ở mọi chỉ số giám sát theo đúng quy ước `tests/test_metrics.py`.

### 4.3. Giả thuyết & Ngưỡng ĐẠT / KHÔNG ĐẠT (chốt trước khi chạy)

| Mã | Giả thuyết kiểm chứng | Ngưỡng ĐẠT (chốt trước) |
|---|---|---|
| **H-R1 (SYN `regen` — SEU vs `w/o SEU`)** | Trên `SYN-FIX` và `SYN-VAR` (`regen`), `w/o SEU` vẫn vượt `DyG-MF (μ = 16%)` (trái với tuyên bố tăng NMI của paper). | `w/o SEU − DyG-MF ≥ +0,5` NMI trên ít nhất **`4/5` seed** ở cả 2 bộ. |
| **H-R2 (SYN `regen` — BR)** | Trên `SYN-FIX` và `SYN-VAR` (`regen`, `0%` nhiễu), số hạng BR (`β = 20`) không tạo chênh lệch đáng kể (`≥ 0,5` NMI). | `|DyG-MF − w/o BR| < 0,5` NMI (hoặc `DyG-MF` thắng `< 4/5` seed) ở cả 2 bộ. |
| **H-R3 (SYN `regen` — DyG-MF vs Baselines)** | So sánh `DyG-MF (μ = 16%)` và `w/o SEU` với `MF thường` và `DYNMOGA` (`.p`, mặc định `10/10`) trên đúng cùng 5 đồ thị `0–4`. | Ghi nhận thắng khi hơn `≥ 0,5` NMI trên **`≥ 4/5` seed** (báo cáo trung thực cả hai chiều, không chốt kỳ vọng thắng). |
| **H-R4 (Dublin 11K — Tác động đổi nhãn sang DYNMOGA)** | Đổi nhãn từ Louvain sang `DYNMOGA` (`.p`, `10/10`) làm bản Dublin 11K `0%` nhiễu **hết tầm thường** (NMI thành phần liên thông giảm rõ rệt dưới mức `97,6` của Louvain), và cho thấy xu hướng `w/o SEU` vs `DyG-MF` vs `w/o BR` vs `MF thường` (quan sát 3 seed, không kiểm định thống kê). | Kiểm tra chẩn đoán: `NMI(CC, DYNMOGA) < 85,0`; báo cáo chênh lệch từng seed `0–2` (ngưỡng ghi nhận tín hiệu: chênh `≥ 0,5` NMI ở cả `3/3` seed). |
| **H-R5 (Probe `esP.m` / `Initialize.p`)** | Dùng `Initialize.p` với `real_true` đẩy NMI snapshot đầu `t = 1` của `esP` cao hơn rõ rệt so với `real_rand` và khởi tạo ngẫu nhiên. | `NMI(real_true) − NMI(real_rand) ≥ +5,0` điểm ở **`3/3` seed**. |

---

## 5. Phân bổ hạ tầng, Ước tính thời gian & Quy trình thực thi

### 5.1. Phân bổ nền tảng & Ước tính thời gian

| Bước | Nền tảng | Nội dung | Ước tính thời gian & căn cứ |
|---|---|---|---|
| **Bước 1: Chuẩn bị dữ liệu SYN + Probe `esP` + `DYNMOGA` SYN** | Local (xuất `.mat`/`.csv`) $\rightarrow$ **GitHub Actions (MATLAB R2026b)** | Xuất 2 bộ SYN (`regen`, seeds `0–4`); chạy `DYNMOGA` (`.p`, `10/10`) trên 10 đồ thị (2 bộ × 5 seed) và chạy probe `esP` / `Initialize*.p` (3 seed). | `dynmoga_syn.csv`: `7–29 s`/đồ thị 128 nút $\Rightarrow$ 5 seed SYN-FIX `~2 phút`, 5 seed SYN-VAR (256 nút) `~8–15 phút`; probe `esP` `~1 phút`. **Tổng ~20 phút** (rất nhỏ so với trần 90 phút workflow). |
| **Bước 2: Sinh nhãn `DYNMOGA` & chạy baseline `DYNMOGA` trên Dublin 11K** | **GitHub Actions (MATLAB R2026b)** | Xây dựng đồ thị gộp có trọng số `W_agg` và 5 snapshot chồng lấn có trọng số `W_0..W_4` của Dublin 11K; chạy `run_DYNMOEAmain.p` (`10/10`) lấy nhãn vàng (toàn bộ 10.972 nút trước, fallback 304 thành phần liên thông nếu quá RAM/giờ), sau đó chạy `DYNMOGA` trên 5 snapshot. | `dynmoga_dublin_days.csv`: `0,5–1,3 s`/ngày (`N = 272–410`) $\Rightarrow$ nhánh fallback 69 ngày (304 CC) chỉ mất **`~1–3 phút`** cho nhãn tĩnh và **`~5–10 phút`** cho 5 snapshot. Dư lớn dưới trần 90 phút. |
| **Bước 3: Chẩn đoán dữ liệu Dublin 11K nhãn DYNMOGA** | Local (Python) | Kiểm tra `K`, `k_t`, `choose_r(ks)`, `min_landmarks`, `NMI(CC)`, `Q_gold`, tỉ lệ nút mới; khóa `Data_hash` và `r`. | `< 1 phút`. **Điểm dừng kiểm tra:** nếu `choose_r` vượt `min_landmarks` hoặc quá lớn cho 12h Kaggle, dừng lại báo trước khi chạy Bước 4. |
| **Bước 4: Chạy Python `DyG-MF` & ablations trên SYN (`regen`)** | **Kaggle CPU** (1 notebook private, `enableGpu: false`) | 2 bộ (`SYN-FIX`, `SYN-VAR`) × `regen` × 6 phương pháp Python × 5 seed (`0–4`). | Theo `exp3_ablation_seu.csv` (`buoc7-config-hien-tai`): `0,2–0,7 s`/bước $\times 10$ snap $\times 5$ seed $\times 6$ method $\times 2$ bộ $\approx$ **`~5 phút`** (rất xa trần 12 giờ). |
| **Bước 5: Chạy Python `DyG-MF` & ablations trên Dublin 11K (`0%` nhiễu, có trọng số)** | **Kaggle CPU** (**tách 3 notebook private**, `enableGpu: false`) | • **NB1:** `DyG-MF` + `w/o BR` (seeds `0–2`)<br>• **NB2:** `w/o SEU` (seeds `0–2`)<br>• **NB3:** `w/o TSMF` + `MF thường` (seeds `0–2`) | Căn cứ `buoc10-dublin-11k` (`r = 256`, 5 snap): `DyG-MF` `362 s/bước`, `w/o BR` `284 s`, `w/o SEU` `805 s`, `w/o TSMF` `78 s`, `MF thường` `21 s`. Với 3 seed × 5 snap:<br>• NB1: `~2,7 giờ` (nếu `r` tăng lên `512`, nhân ~2–2,5× $\approx$ `6–7 giờ`, vẫn dưới ngưỡng an toàn `8,4 giờ`).<br>• NB2: `~3,4 giờ` (nếu `r = 512` $\Rightarrow$ tách tiếp thành 1–2 seed/notebook để luôn dưới `8,4 giờ`).<br>• NB3: `~0,5 giờ`.<br>*(Luôn smoke-test 1 snapshot cục bộ với `OPENBLAS_NUM_THREADS=4` và đo lại ước tính sau khi biết chính xác `r` ở Bước 3.)* |
| **Bước 6: Tổng hợp, chấm điểm thống nhất & ghi nhật ký** | Local (Python) | Tải toàn bộ nhãn dự đoán từ GitHub Actions & Kaggle; chạy bộ chấm điểm thống nhất `reproduction/metrics.py`; ghi thêm vào `results/runs.csv` (`Where = Kaggle` / `GitHub Actions`), lưu CSV chi tiết vào `results/reproduce_pcode/`, và cập nhật `docs/findings.md` (Mục J). | `< 2 phút`. |

---

## 6. Checklist chuẩn bị code trước khi thực thi (chưa làm ở bước lên kế hoạch)

1. Mở rộng `reproduction/real_dataset.py` hỗ trợ tùy chọn `weighted=True` cho `cut_overlapping_snapshots` (cộng dồn trọng số tương tác thay vì gán `1`), kèm unit test xác nhận tổng trọng số khớp lượt tiếp xúc gốc.
2. Viết script xuất đồ thị SYN (`regen`, seeds `0–4`) và Dublin 11K có trọng số (`Data_hash` khóa sẵn) cho MATLAB đọc thống nhất.
3. Viết script MATLAB (chạy qua GitHub Actions workflow) cho: (a) `DYNMOGA` tạo nhãn & chạy baseline trên Dublin 11K (có nhánh fallback theo thành phần liên thông), (b) `DYNMOGA` trên 10 đồ thị SYN (`regen`, seeds `0–4`), (c) wrapper probe `esP.m` / `Initialize*.p` trên `gen_syn2` (không sửa `esP.m` gốc).
4. Viết script chạy Kaggle cho Dublin 11K nhãn DYNMOGA (in điểm sau từng snapshot, lưu nhãn dự đoán ra CSV, kiểm SHA-256 CRLF-safe bằng `reproduction/runlog.py` trước khi chạy).
5. Chạy `python scripts/lint.py` và `python -m pytest tests -q` trước khi đẩy lên GitHub Actions / Kaggle.

---

## 7. Giai đoạn 2 (sau khi hoàn tất Giai đoạn 1)

- Sau khi có đầy đủ số liệu nền Giai đoạn 1 với cấu hình giữ nguyên, sẽ lập nhánh thực nghiệm riêng để **tune lại siêu tham số** (`r`, `β`, `α`, `μ` trên validation seeds `100–102` cho SYN `regen`, và đánh giá độ nhạy `r`/`β` cho Dublin 11K nhãn DYNMOGA) rồi đối chiếu với Giai đoạn 1 mà không ghi đè dữ liệu cũ trong `results/runs.csv`.
