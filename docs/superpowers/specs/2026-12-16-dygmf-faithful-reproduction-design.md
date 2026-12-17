# Thiết kế: viết lại bản reproduce DyG-MF theo paper

Ngày 2026-12-16 · Trạng thái: **chờ duyệt** · Paper: arXiv:2502.06117

## 1. Mục đích

Bản Python hiện tại đạt NMI 41,3 (SYN-FIX) và 37,7 (SYN-VAR), paper báo 100 trên cả hai. Cần một bản cài đặt đúng phương pháp của paper, để ba thí nghiệm của nhóm có ý nghĩa:

1. Reproduce trên 2 đồ thị động.
2. So TSMF với MF thường.
3. Ablation SEU.

**Mục tiêu**
- Mỗi thành phần trong code trỏ được về một công thức của paper.
- Mọi chỗ paper không ghi rõ đều được liệt kê là lựa chọn của nhóm (mục 5).
- Số liệu là trung bình ± độ lệch chuẩn trên 5 seed, có mốc "trước / sau khi sửa".

**Không làm**
- Không tái lập số của paper trên Flickr, Youtube, arXiv: mẫu Flickr trong repo không có nhãn.
- Không chạy `Dirth-Death/`: khoảng 100 nghìn nút, code ma trận đặc không chứa nổi.
- Không sửa code MATLAB, không viết lại 14 baseline.

**Coi là thất bại, kể cả khi số đẹp**
- Chỉnh tham số trên chính các seed dùng để báo cáo.
- Chọn độ khó của dữ liệu sau khi đã xem kết quả DyG-MF.
- Báo cáo có câu nhận xét viết sẵn, không sinh từ số liệu.

## 2. Các hướng đã cân nhắc

| Hướng | Được | Mất |
|---|---|---|
| **A. Viết lại theo paper (đã chọn)** | Gọi được là "reproduce", ablation có ý nghĩa | Nhiều việc hơn, phải tự quyết vài chỗ |
| B. Vá code hiện tại | Ít sửa; thử nhanh đạt 91 (có SEU), 99,7 (không SEU) | Là biến thể của nhóm, khó bảo vệ là đúng paper |

## 3. Dữ liệu

### SYN-FIX (128 nút, 4 cụm, 10 snapshot)
- Từ snapshot 2, mỗi cụm chuyển 3 nút, mỗi nút sang một cụm khác, nên cỡ cụm giữ nguyên 32. Đây là Appendix C và cách làm của `gen_syn2.m` với `nbChange=1`.
- Mỗi snapshot sinh lại toàn bộ cạnh, như `gen_syn2.m`.

### SYN-VAR (256 nút, 10 snapshot)
- Bắt đầu với 4 cụm 64 nút. Ở mỗi snapshot 2–5, lấy 8 nút từ mỗi cụm **gốc** để tạo một cụm mới 32 nút.
- Số cụm theo snapshot: **4, 5, 6, 7, 8, 8, 7, 6, 5, 4**. Snapshot 6–10 là bản sao đảo ngược của 5–1.
- Đây là cách hiểu khớp số học với Appendix C: ở snapshot 5 có 8 cụm × 32 = 256 nút. Code cũ dùng cố định 4 cụm nên sai.

### Cạnh giữa các snapshot (sửa sau khi kiểm chứng giả thuyết)
Cấu hình chính giữ cạnh của nút không đổi cụm và dùng 20% nút động, thay cho "sinh lại toàn bộ cạnh" và 16% ở các mục khác của tài liệu này. Lý do và ngưỡng kiểm chứng: `docs/superpowers/plans/2026-12-16-hypothesis-validation.md`; kết quả: `results/hypotheses/report.md`. Lựa chọn này có sau khi đã xem kết quả trên validation, nên bản sinh lại cạnh vẫn được báo cáo song song.

**Cập nhật 2026-12-17 (gộp với nhánh `tuan`):** cấu hình chính quay về 16% nút động, 20% là dòng phụ. BR tính theo từng tập con trên `P^i`. Thêm Birth-Death (2.394 nút), bỏ qua nút không có cạnh và nút không có nhãn. Các mục khác của tài liệu mô tả bản trước khi gộp.

### Mật độ cạnh
Paper không ghi bậc. Số cạnh ở Table 1 (1.248.231 với 128 nút) là bất khả thi: 10 snapshot chứa tối đa 81.280 cạnh. Vì vậy chốt trước hai mức:

| Mức | Bậc trong cụm / ngoài cụm | Vai trò |
|---|---|---|
| `newman` | 13 / 3 | **Chính**: đúng định nghĩa `z=3`, bậc 16 |
| `gen_syn2` | khoảng 9,3 / 5,9 | Phụ, khó hơn: đúng hành vi thực của `gen_syn2.m` (chỉ SYN-FIX) |

## 4. Thuật toán

Giữ trạng thái giữa các bước: `C` (n×r) và `H` (r×n) cho **mọi** nút. Nhờ vậy nút nào cũng có thể trở thành landmark ở bước sau.

Với mỗi snapshot t:

1. **PMI** (Sec. 3): ma trận PPMI `M_t`.
2. **Chọn landmark** (Eq. 6–7):
   - Eq. 6 tương đương K-means thường trên `(M_t + λ·M_{t-1}) / (1+λ)`, với λ = 0,2.
   - Với mỗi tâm, lấy `|U|/k` nút gần nhất; tổng |U| = 50% số nút. Cụm thiếu nút thì bù bằng nút gần tâm nhất còn lại.
   - Chọn lại ở **mỗi** snapshot.
3. **Chọn nút động** (Eq. 14): điểm = thay đổi cấu trúc + dịch chuyển so với tâm cụm, tính trên 3 snapshot liền nhau. Lấy 16% nút điểm cao nhất (21/128 và 41/256). **Landmark cũng có thể là nút động**; code cũ loại landmark ra, đó là lỗi chính. Snapshot đầu tiên cập nhật mọi nút.
4. **Phân rã landmark** (Eq. 8, 15): `M00 ≈ Φ·Ψ`. Landmark tĩnh giữ giá trị từ bước trước, chỉ cập nhật landmark động.
5. **Phân rã từng tập con** (Eq. 10, 11, 16): chia nút còn lại thành `s` tập, `C^i = P^i·Φ`, `H^i = Ψ·Q^i`. Chỉ cập nhật nút động. `s = 1` cho SYN như Sec. 5.5; code hỗ trợ `s > 1`.
6. **Bi-clustering regularization** (Theorem 2, Eq. 13): thêm `β·Tr(FᵀLF)`, `F` là k vector riêng nhỏ nhất của Laplacian **chuẩn hóa**.
7. **Đọc cụm** (Algorithm 1, dòng 20): nếu đồ thị hai phía của `C` có đúng k thành phần liên thông thì lấy luôn làm cụm; nếu không thì K-means trên các hàng `F` của nút.

Ràng buộc `C ≥ 0, C·1 = 1` giữ bằng phép chiếu simplex; repo tác giả có sẵn `EProjSimplex_new.m`. Hàm mục tiêu phải không tăng qua các vòng lặp khi `F` cố định.

**Biến thể cho ablation**

| Tên | Khác bản đầy đủ |
|---|---|
| w/o TSMF | Phân rã cả ma trận n×n, vẫn có BR và SEU |
| w/o BR | β = 0 |
| w/o SEU | Cập nhật mọi nút, thêm phạt làm mượt `α‖C_t − C_{t-1}‖²` (Eq. 13) |
| SEU ngẫu nhiên | Cùng số nút nhưng chọn ngẫu nhiên |
| SEU biết trước đáp án | Chọn đúng nút đổi cụm; chỉ để chẩn đoán cận trên, không đưa vào bảng so với paper |

Mốc so sánh: MF thường + K-means, spectral clustering từng snapshot (đo độ khó dữ liệu), và DyG-MF bản cũ.

## 5. Chỗ paper không rõ và lựa chọn của nhóm

| Chỗ | Lựa chọn |
|---|---|
| Công thức tâm Eq. 7 có vẻ sai hệ số so với Eq. 6 | Dùng nghiệm đúng của Eq. 6; đối chiếu lại bản PDF khi cài |
| Cửa sổ PMI: Sec. 3 ứng với 1, `dyesP.m` gọi `PMI(A2,2)` | Dùng 2, chạy thêm 1 để xem độ nhạy |
| Tâm cụm trong Eq. 14 nằm ở không gian nào | Trung bình hàng của `W_t` theo phân cụm ở bước 2 |
| Số cụm k: paper dùng elbow | Cho mọi phương pháp dùng k thật, ghi rõ trong báo cáo |
| r = 1.000 không áp dụng được cho 128 nút | Tìm trên tập validation: r ∈ {k, 16, 32} |
| β = 20 được chỉnh trên đồ thị 30 nghìn nút | Tìm trên validation: β ∈ {0,1; 1; 20; 100} |
| α không được ghi | Tìm trên validation: α ∈ {0,1; 1; 10} |
| Bậc của SYN | Hai mức ở mục 3 |
| Cạnh giữa các snapshot | Giữ cạnh của nút không đổi cụm; báo cáo cả bản sinh lại |
| Tỉ lệ nút động: paper thấy 16–20% tốt nhất, dùng 16% | 20% |
| β ở mức khó `gen_syn2` | Chọn riêng trên validation |

**Validation:** dữ liệu sinh từ seed 100, 101, 102. Chọn tham số theo NMI trung bình ở mức `newman`, rồi **khóa lại**. Paper cũng chỉnh tham số bằng NMI trên một tập riêng. **Test:** seed 0–4, chỉ chạy sau khi khóa.

## 6. Chỉ số

- **NMI** là chỉ số chính, vì so trực tiếp được với Table 2. Giữ ARI.
- F1 hiện tại đổi nhãn thành "Macro-F1 (Hungarian)", không gọi là NF1.
- Thêm **NF1** (Rossetti) nếu đối chiếu được công thức với nguồn gốc hoặc thư viện `cdlib`. Không đối chiếu được thì bỏ và ghi lý do.
- **Recall của SEU:** tỉ lệ nút đổi cụm được chọn, so với chọn ngẫu nhiên.
- Flickr: chỉ Modularity, không đặt cạnh số của paper.

## 7. Thay đổi trong repo

| File | Việc |
|---|---|
| `reproduction/legacy.py` | Mới: giữ nguyên generator và `DyGMF` cũ làm mốc "trước khi sửa" |
| `reproduction/dataset.py` | Viết lại generator theo mục 3 |
| `reproduction/landmarks.py` | Mới: chọn landmark (Eq. 6–7), chọn nút động (Eq. 14) |
| `reproduction/dygmf.py` | Mới: phân rã, BR, đọc cụm, các biến thể |
| `reproduction/models.py` | Còn PPMI, MF thường, spectral |
| `reproduction/metrics.py` | Theo mục 6 |
| `reproduction/run_experiments.py` | Chỉnh tham số, 3 thí nghiệm, nhiều seed, báo cáo sinh từ số liệu |
| `tests/` | Mới: pytest |
| `results/` | Ghi đè; số cũ còn trong git |
| `kaggle_dygmf_reproduction.ipynb` | Dùng cùng code với `reproduction/` qua ô `%%writefile` |
| `presentation/DyG-MF.html`, `SLIDE_OUTLINE.md` | Cập nhật slide 17–18 theo `DESIGN_SYSTEM.md`. Thư mục chưa có trong git nên sao lưu trước |

Không đụng file `.pptx`, `.pdf`, và không khôi phục hai script notebook đã xóa. Không commit, không upload Kaggle nếu chưa được yêu cầu. Báo cáo và console giữ tiếng Việt không dấu như hiện tại.

## 8. Các bước và điều kiện qua bước

| # | Việc | Qua bước khi |
|---|---|---|
| 1 | Generator | Bậc, cỡ cụm, số nút đổi cụm đúng mục 3; spectral đạt NMI ≥ 0,95 ở mức `newman` |
| 2 | Landmark + phân rã, một snapshot | Hàm mục tiêu không tăng; ràng buộc của `C` đúng; NMI ≥ 0,95 trên validation |
| 3 | Nhiều snapshot, chưa có SEU | NMI không giảm dần theo thời gian trên validation |
| 4 | SEU | Nút tĩnh không đổi embedding; landmark động có cập nhật; đo recall |
| 5 | Chỉnh tham số và khóa | Cấu hình ghi ra file trước khi chạy test |
| 6 | Chạy 3 thí nghiệm trên test | Chạy lại lần hai ra cùng NMI |
| 7 | Báo cáo, notebook, slide | Mọi số khớp CSV; notebook chạy hết trên máy local |

Thí nghiệm 2 đo thời gian ở N = 128, 512, 2.048, để kiểm tra TSMF có thật sự nhanh hơn MF thường không. Kết quả ngược với paper vẫn báo cáo.

## 9. Rủi ro

- **SEU có thể không đạt 100.** SYN sinh lại toàn bộ cạnh mỗi bước, nên phần "thay đổi cấu trúc" của Eq. 14 lẫn với nhiễu. Ngân sách là 21 nút trong khi 12 nút đổi cụm. Nếu bản đầy đủ dưới 95, báo cáo đúng số đó kèm recall và cận trên "biết trước đáp án", không chỉnh thêm trên test.
- **Phần suy diễn cập nhật của paper chưa được đọc hết.** Bước 2 tự suy ra gradient từ hàm mục tiêu và kiểm bằng sai phân số, nên không phụ thuộc vào phần đó.
- **SYN-VAR đổi số cụm giữa các bước.** `r` cố định cho cả chuỗi (≥ 8), chỉ k ở bước BR và đọc cụm thay đổi. Vì vậy r = k chỉ thử trên SYN-FIX.

## 10. Hoàn thành khi

- Test pass, 7 điều kiện ở mục 8 được ghi lại kết quả (đạt hoặc không đạt).
- Báo cáo có bảng: paper · bản cũ · bản mới · MF thường · spectral, trên 5 seed.
- Báo cáo có bảng lựa chọn ở mục 5 và nói rõ chỗ nào chưa khớp paper.
