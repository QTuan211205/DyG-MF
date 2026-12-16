# Dàn ý slide — DyG-MF (WWW '25)

> Áp dụng `presentation/DESIGN_SYSTEM.md`. Deck hiện hành: `presentation/DyG-MF.html` (sửa tại chỗ).
> Số slide: **19** · Footer mọi slide nội dung: `DyG-MF` (trái) — `X / N` (phải).
> Mục 5 (Related Works) và phần cuối kì (6–8) đã theo DESIGN_SYSTEM hiện hành. Slide 1 (Bìa) và 2 (Động lực) bên dưới là bản nháp cũ: phần *Takeaway* và *Speaker notes* không đưa lên slide. Mục 2–4 (Input · Output · Dataset) đã có trong deck.

| Trang | Mục | Slide | Mẫu |
|---|---|---|---|
| 1 | — | Bìa | Bìa |
| 2 | 1 | Introduction | Mẫu 1 |
| 3 | 2 | Input – Dữ liệu đầu vào | Mẫu 2 |
| 4 | 3 | Output – Kết quả đầu ra | Mẫu 3 |
| 5 | 4 | Dataset | Mẫu 4 |
| 6 | 5 | Related Works: hướng phân rã ma trận | Mẫu 2 (không công thức) |
| 7 | 5b | Related Works: so sánh theo pipeline (tùy chọn) | Mẫu 5 · B |
| 8 | 5c | Related Works: định vị DyG-MF | Mẫu 5 · A |
| 9 | 6 | Model: pipeline của DyG-MF | Mẫu 2 (sơ đồ) |
| 10 | 6b | Model: ba thành phần | Mẫu 2 |
| 11 | 7 | Thực nghiệm: baseline và thiết lập | Mẫu 4 (3 thẻ) |
| 12 | 7b | Thực nghiệm: kết quả chính (NMI) | Mẫu 4 |
| 13 | 7c | Thực nghiệm: chất lượng cụm | Mẫu 4 |
| 14 | 7d | Thực nghiệm: độ bền với nhiễu | Mẫu 4 |
| 15 | 7e | Thực nghiệm: scalability | Mẫu 4 |
| 16 | 7f | Thực nghiệm: ablation | Mẫu 4 |
| 17 | 7g | Chạy thử của nhóm: NMI theo snapshot | Mẫu 4 |
| 18 | 7h | Chạy thử của nhóm: TSMF và SEU | Mẫu 4 |
| 19 | 8 | Kết luận | Mẫu 1 |

---|---|---|---|
| 1 | — | Bìa | Bìa |
| 2 | Bối cảnh | [1] Động lực | Mẫu 1 |
| 3 | Bối cảnh | [5] Related Works: hướng phân rã ma trận | Mẫu 2 (không công thức) |
| 3b | Bối cảnh | [5b] Related Works: so sánh theo pipeline, nhánh phân rã ma trận (tùy chọn) | Mẫu 5 · B |
| 3c | Bối cảnh | [5c] Related Works: định vị DyG-MF | Mẫu 5 · A |
| 4 | Nền tảng | [3] Bài toán & Temporal MF | Mẫu 2 |
| 5 | Phương pháp | [4] Tổng quan DyG-MF | Mẫu 2 |
| 6 | Phương pháp | [5] Temporal Separated MF | Mẫu 2 |
| 7 | Phương pháp | [6] Bi-clustering Regularization | Mẫu 3 |
| 8 | Phương pháp | [7] Selective Embedding Updating | Mẫu 3 |
| 9 | Thực nghiệm | [8] Datasets & Setup | Mẫu 4 |
| 10 | Thực nghiệm | [9] Kết quả chính | Mẫu 4 |
| 11 | Thực nghiệm | [10] Scalability & Robustness | Mẫu 1 |
| 12 | Thực nghiệm | [11] Ablation Study | Mẫu 4 |
| 13 | Kết luận | [12] Kết luận & Hướng phát triển | Mẫu 1 |

---

## Slide 1 — Bìa

- **Tiêu đề:** Revisiting Dynamic Graph Clustering via Matrix Factorization
- **Dòng phụ:** Dongyuan Li, Satoshi Kosugi, Ying Zhang, Manabu Okumura, Feng Xia, Renhe Jiang
  WWW '25 · Sydney, Australia · arXiv:2502.06117 · DOI 10.1145/3696410.3714646
- **Thanh mục lục đáy:** Bối cảnh · Nền tảng · Phương pháp · Thực nghiệm · Kết luận
- **Hình/màu:** Nền trắng. Tiêu đề `#0F172A` bold. Dòng phụ `#64748B`. Có thể đặt một hình mờ nhỏ gồm 3 snapshot đồ thị (node xám `#94A3B8`) ở góc. Chỉ dùng màu nhấn cho chữ "DyG-MF", nếu có.
- **Speaker notes:** Bài này "revisit" hướng Matrix Factorization cho bài toán phân cụm đồ thị động. Bài chỉ ra hai điểm yếu của MF là chậm và dễ nhiễu, rồi đề xuất DyG-MF để giải quyết cả hai.

---

## Slide 2 — [1] Động lực

- **Header:** `1  Động lực`
  *Takeaway:* MF-based clustering chính xác nhưng **không scale** và **không robust** với dữ liệu thực.
- **Mẫu:** 1 (2 cột)
- **Cột trái (văn bản):**
  - **Bài toán:** phát hiện và theo dõi community thay đổi theo thời gian trên chuỗi snapshot.
  - **Hạn chế của MF-based:**
    - *Weak scalability:* MF có độ phức tạp thời gian $O(n^3)$, bộ nhớ $O(n^2)$. Mất khoảng 40.000 s trên arXiv (khoảng 30K node).
    - *Low robustness:* thêm cạnh nhiễu → NMI giảm mạnh.
  - **Cải tiến của DyG-MF:**
    - **TSMF:** chia ma trận lớn thành nhiều ma trận nhỏ → nhanh hơn.
    - **Bi-clustering Reg.:** lọc feature nhiễu → robust hơn.
    - **SEU:** chỉ cập nhật node động (16%) → nhanh và chính xác hơn.
- **Cột phải (hình):** Tái tạo Fig. 1 của paper
  - (a) Bar chart running time trên arXiv: DYNMOGA, jLMDC, RDMA tô `#94A3B8`; **Ours** tô `#DB2777`.
  - (b) Line chart NMI theo % cạnh nhiễu: 3 baseline dùng `#0284C7`, `#16A34A`, `#EA580C`; **Ours** `#DB2777`, nét đậm hơn.
  - Chú thích dưới hình: *"(a) Trục Y: thời gian chạy (s). (b) Trục X: % cạnh nhiễu, trục Y: NMI."*
- **Speaker notes:** MF-based method hay hơn NN-based vì tối ưu đồng thời embedding và clustering, nhưng lại bị nghẽn ở chi phí $O(n^3)$. Hình bên phải cho thấy hai vấn đề này rất rõ, và mỗi vấn đề được giải bằng một thành phần của DyG-MF.

---

## Mục 5 — Related Works (slide 5 · 5b · 5c)

> Trong deck HTML hiện hành (`DyG-MF.html`), Related Works là mục **5** (sau Introduction · Input · Output · Dataset). Đặc tả dưới đây thay cho Slide 3 và 3b cũ.

Tuân theo `presentation/DESIGN_SYSTEM.md`. Không có takeaway, không có ghi chú người nói, không có dòng chốt `→`. Văn phong trung tính: mô tả bằng số liệu và nguồn (Table/Fig/§/App. D). Tiêu đề slide là tên mục, không viết thành câu kết luận.

**Riêng mục Related Works:**
- **Không có công thức, không có ký hiệu toán** (không G₁…G_τ, Z_t, C_t, O(n³)…). Mọi ý viết bằng từ ngữ; định lượng bằng số liệu từ paper (giây, NMI, số nút).
- Chỉ giữ slide đi sâu cho hướng dẫn tới DyG-MF (phân rã ma trận). Hướng mạng nơ-ron (Ghép cặp, GNN 2 giai đoạn, Embedding từng snapshot) không có slide riêng, chỉ xuất hiện trong bảng định vị 5c.

Thứ tự:
- `5`  Hướng phân rã ma trận (Mẫu 2, không công thức)
- `5b` So sánh theo pipeline, nhánh phân rã ma trận (Mẫu 5 · biến thể B), tùy chọn. Bỏ slide này thì slide tổng hợp thành `5b`.
- `5c` Định vị DyG-MF (Mẫu 5 · biến thể A)

Slide 5 và 5b giới thiệu trước SepNE, RTSC, NE2NMF, jLMDC để slide tổng hợp dùng lại mà không phải giải thích thêm.

### Kiểm chứng với paper
- Khớp: CSEA / DSCPCD có NMI trên arXiv 28,3 / 31,8. SepNE chạy arXiv 5.602 s, NMI trên Flickr 40,3. RNNGCN chạy Youtube 294.360 s. Các MF trên arXiv mất 38.433 – 98.382 s, cả 6 phương pháp MF đều N/A từ 100K nút. DyG-MF nhanh hơn SepNE 44,61%. DyG-MF bỏ SEU: SYN-VAR NMI 100 → 96,5 (Table 2–3).
- Không có trong paper, không dùng: "NSGA-II", "Modularity" của DYNMOGA (App. D: cực tiểu NMI giữa hai snapshot rồi K-means); "song song / bầy đàn" của PMOEO, MODPSO (§2 chỉ ghi chung là thuật toán tiến hóa cực tiểu NMI).
- "RTSC → SEU": paper không nêu DyG-MF mượn từ RTSC → ghi "tương đồng", viền đứt, dấu △.
- RTSC có chữ "Robust" trong tên ("Robust Dynamic Clustering for Temporal Networks", CIKM '21) → ô ④ của họ phân rã ma trận ghi △ cho cả RDMA và RTSC.

---

### Slide 5 — Related Works: hướng phân rã ma trận
Mẫu 2, không công thức: 2 cột chiến lược (trên) → 3 thẻ hạn chế kèm số (dưới).

**2 cột chiến lược làm mượt theo thời gian** (§2, App. D):
- Cột A — theo thay đổi cấu trúc đồ thị (NMF). Xếp theo phạm vi làm mượt, mỗi mức 1 dòng:
  - Toàn chuỗi: PisCES (tối ưu độ trôi cụm trên mọi snapshot; NMF tương đương spectral clustering)
  - Snapshot trước và hiện tại: sE-NMF, NE2NMF (NMF 2 tầng)
  - Ba snapshot liền kề (trước, hiện tại, sau): RTSC (NMF trên đặc trưng chung, rồi K-means)
  - Từng nút: jLMDC (chia nút động / tĩnh, chỉ cập nhật nút động). Viền `#94A3B8` để đánh dấu là phương pháp gần DyG-MF nhất về cơ chế.
- Cột B — theo độ đo phân cụm / thuật toán tiến hóa:
  - DynaMo: tăng dần modularity giữa hai đồ thị liền kề (§2)
  - DYNMOGA: cực tiểu NMI giữa hai snapshot liền kề, phân rã ma trận kề rồi K-means (App. D)
  - PMOEO, MODPSO: thuật toán tiến hóa cực tiểu NMI giữa các thời điểm (§2)
  - RDMA: thuật toán memetic, không cần biết trước số cụm (App. D)

**3 thẻ hạn chế** (thẻ hạn chế, mỗi thẻ 1 dòng mô tả + 1 dòng số):
1. Chi phí: phân rã toàn bộ ma trận nút × nút; thời gian tăng theo bậc ba, bộ nhớ theo bậc hai của số nút. arXiv (28K nút): 38.433 – 98.382 s. Từ 100K nút trở lên: 6/6 phương pháp N/A (Table 2–3).
2. Nhiễu: cạnh nhiễu đi thẳng vào ma trận được phân rã. NMI giảm khi thêm 5–30% cạnh nhiễu (Fig. 1b, Fig. 6).
3. Phạm vi làm mượt: áp chung cho toàn đồ thị, trừ jLMDC (§2: "lack fine-grained node-level temporal smoothing").

---

### Slide 5b (tùy chọn) — Related Works: so sánh theo pipeline
Mẫu 5 · biến thể B. **Chỉ nhánh phân rã ma trận dẫn tới DyG-MF.** 5 cột: Đầu vào → Tiền xử lý → Biểu diễn / Phân rã → Xử lý thời gian → Phân cụm. Mọi ô viết bằng từ ngữ, không ký hiệu.

| Hàng | Đầu vào | Tiền xử lý | Biểu diễn / Phân rã | Xử lý thời gian | Phân cụm |
|---|---|---|---|---|---|
| **SepNE** ('19, separated MF) | Ma trận lân cận (proximity) của một snapshot | Chọn nút mốc (landmark), chia các nút còn lại thành nhiều khối | Phân rã từng khối nhỏ | ✕ **Xử lý từng snapshot độc lập** · Flickr NMI 40,3 vs 52,3 | K-means sau khi phân rã |
| **Phân rã ma trận tiến hóa** (PisCES, NE2NMF) | Ma trận kề của các snapshot liên tiếp (trước và hiện tại; PisCES dùng cả chuỗi) | Không có | NMF trên toàn bộ ma trận kề | ✕ **Làm mượt chung cho mọi nút** · DyG-MF bỏ SEU: SYN-VAR NMI 100 → 96,5 | Đọc trực tiếp từ ma trận phân rã |
| **jLMDC** ('23) | Ma trận kề của snapshot trước và snapshot hiện tại | Chia nút thành nhóm động và nhóm tĩnh | ✕ **Phân rã toàn bộ ma trận nút × nút, không có bước lọc nhiễu** · arXiv 38.433 s vs 2.717 s; N/A từ 100K nút | Chỉ cập nhật nút động | Đọc trực tiếp từ ma trận phân rã |
| **DyG-MF** ('25) | Ba snapshot liền kề (trước, hiện tại, sau), đổi sang ma trận PMI | Chọn nút mốc có xét snapshot trước, chia nút thành các tập con | **TSMF + BR**: phân rã theo khối quanh nút mốc, lọc nhiễu · ứng với ✕ của jLMDC | **SEU**: chỉ cập nhật ~16% nút thay đổi nhiều nhất · ứng với ✕ của SepNE và Phân rã ma trận tiến hóa | Đọc trực tiếp từ ma trận phân rã (học chung với embedding) |

- Mỗi hàng baseline có đúng một ✕ (nền trắng, viền đứt, huy hiệu ✕, số dưới ✕).
- Hàng DyG-MF đặt cuối, ngăn với các hàng trên bằng đường kẻ. Chỉ 2 ô tương ứng với ✕ tô `#DB2777`; các ô còn lại nền `#F1F4F7`.
- Chú giải ở đáy: Bước thông thường · Mắt xích yếu (✕) · Thành phần của DyG-MF · "Số: Table 2–3, DyG-MF đứng sau vs".

---

### Slide 5c — Related Works: định vị DyG-MF
Mẫu 5 · biến thể A.

**Dòng kế thừa** (5 ô; nhãn trên mũi tên):
NE2NMF '21 → jLMDC '23 + [SepNE '19, viền đứt] + [RTSC '21, viền đứt, △] —+ BR→ DyG-MF '25
- NE2NMF: embedding + NMF học chung · làm mượt giữa snapshot trước và hiện tại
- jLMDC: + nút động / tĩnh · vẫn phân rã toàn bộ ma trận, không lọc nhiễu
- SepNE: nút mốc + chia khối · bỏ qua thời gian → tương ứng TSMF
- RTSC: dùng ba snapshot liền kề · tương đồng với cách đo mức thay đổi của nút trong SEU (△: paper không nêu quan hệ này)
- DyG-MF: TSMF · BR · SEU (nền `#DB2777`, chữ trắng)
- Chữ nhỏ dưới dòng: "NE2NMF và jLMDC cùng tác giả thứ nhất (Dongyuan Li) với DyG-MF [26, 28]."

**Bảng định vị** (6 cột, chữ căn trái, không kẻ dọc; dưới tiêu đề cột ghi "liên quan: X"):

| Họ phương pháp | ① Học chung embedding + phân cụm? | ② Làm mượt mức từng nút? | ③ Chạy được 100K–3M nút? | ④ Có cơ chế lọc nhiễu? | Số liệu (Table 2–3) |
|---|---|---|---|---|---|
| Ghép cặp (CSEA, DSCPCD) | ✗ | ✗ gộp snapshot | ✓ | ✗ | arXiv NMI 28,3 – 31,8 |
| GNN 2 giai đoạn (RNNGCN, ROLAND) | ✗ K-means tách rời | ✗ mức snapshot | ✓ | ✗ | Youtube RNNGCN 294.360 s |
| Embedding từng snapshot (SepNE, node2vec) | ✗ | ✗ bỏ qua thời gian | ✓ | ✗ | Flickr NMI SepNE 40,3 |
| Phân rã ma trận (PisCES, NE2NMF) | ✓ | ✗ toàn đồ thị | ✗ N/A | △ RDMA, RTSC | N/A từ 100K nút (6/6) |
| jLMDC | ✓ | ✓ | ✗ N/A | ✗ | arXiv 38.433 s |
| DyG-MF | ✓ joint MF | ✓ SEU | ✓ TSMF | ✓ BR | Flickr NMI 52,3 · arXiv 2.717 s |

- Tiêu đề cột nối sang phần Phương pháp: ① "liên quan: MF", ② "liên quan: SEU", ③ "liên quan: TSMF", ④ "liên quan: BR".
- Ký hiệu: ✓ `#14304F` đậm · ✗ / △ `#94A3B8` · hàng DyG-MF nền `#DB2777` 7%, chữ `#DB2777`.
- Lý do của ✗ viết 2–4 từ ngay cạnh dấu.

---

### Kiểm tra trước khi bàn giao
- Render ở 1280 × 720, không tràn chữ. Slide 5 mỗi thẻ ≤ 2 dòng / ý.
- Không còn công thức hay ký hiệu toán trong 3 slide Related Works.
- Mọi con số khớp Table 2–3. Mọi ý không có trong paper được đánh △.

---

## Phần cuối kì — Model · Thực nghiệm · Kết luận (slide 6 → 8)

> Nội dung lấy từ section **CUOI KI** của `Revisiting_Dynamic_Graph_Clustering_v6(1).pptx` (slide 7–17), đánh số lại nối tiếp deck hiện hành (`DyG-MF.html`: 1–4, Related Works 5 · 5b · 5c). Chuyển sang quy tắc của `DESIGN_SYSTEM.md`: bỏ câu kết luận ở dòng phụ, dòng dẫn chỉ mô tả, văn phong trung tính, ghi nguồn cho mọi số.

| Số trong v6 | Số mới | Slide |
|---|---|---|
| 5 (Pipeline) | `6` | Model: pipeline của DyG-MF |
| 5 (Ba thành phần) | `6b` | Model: ba thành phần |
| 6.2 | `7` | Baseline và thiết lập |
| 6.3 | `7b` | Kết quả chính: NMI |
| 6.4 | `7c` | Chất lượng cụm |
| 6.5 | `7d` | Độ bền với nhiễu |
| 6.6 | `7e` | Scalability: thời gian chạy |
| 6.7 | `7f` | Ablation |
| 6.8 | `7g` | Chạy thử của nhóm: NMI theo snapshot |
| 6.9 | `7h` | Chạy thử của nhóm: TSMF và SEU |
| 7 | `8` | Kết luận |

### Kiểm chứng với paper
- Khớp Table 2: NMI thực của RNNGCN / ROLAND / TGC / DyG-MF (slide 7b); toàn bộ bảng ablation (slide 7f); DyG-MF cải thiện NMI 5% (Flickr) và 3,8% (Youtube) so với RNNGCN, ROLAND (§5.1).
- Khớp Table 3 và §5.3: −44,61% so với SepNE; −52,27% trên đồ thị tổng hợp, −37,00% trên đồ thị thực; w/o TSMF trên arXiv 55.282 s, DyG-MF 2.717 s.
- Lưu ý: cột trung bình đồ thị thực của Table 3 cho SepNE 22.491 s, DyG-MF 16.012 s (≈ −28,8%), khác con số 37,00% trong văn bản. Slide ghi "theo §5.3".
- Siêu tham số khớp §5: s = 50, r = 1.000, tỉ lệ landmark 0,5, μ = 0,16, λ = 0,2, β = 20.
- Số trên biểu đồ 7c, 7d, 7e đọc từ Fig. 4–6 nên là xấp xỉ; giữ dòng ghi chú "giá trị đọc từ hình nên là xấp xỉ".
- Hàm mục tiêu ở 6b là Eq. 13 (còn số hạng α). Bản cuối sau khi áp SEU là Eq. 16: 𝒪ₜ = L̃ᵢₙₜᵣₐ + L̃ᵢₙₜₑᵣ + β L̃ᴮᶜʳ (không còn số hạng α). Ghi rõ số phương trình trên slide.

---

### Slide 6 — Model: pipeline của DyG-MF
Mẫu 2 · chỉ có sơ đồ (theo Fig. 2). Vẽ lại bằng HTML/SVG, không chụp hình.

5 khối nối bằng mũi tên `#94A3B8`, mỗi khối có nhãn trên cùng (thẻ trung tính, chữ đậm `#14304F`):
- **Đầu vào — Dynamic Graphs:** 3 snapshot liền kề (trước, hiện tại, sau), nút xám `#94A3B8`.
- **(a) Temporal Landmark Selection:** các cụm (nền pastel `#BFDBFE`), nút tâm cụm là landmark.
- **(b) Randomly Subset Separation:** chia nút còn lại thành 3 tập con (minh họa; trong paper s = 50) → ma trận PMI dạng khối.
- **(c) Separated Matrix Factorization:** lưới khối 4 × 4 gồm M¹¹ … M³³, cột Ψ và hàng Φ của landmark; khối landmark M⁰⁰ giữ cố định.
- **(d) Bi-clustering Regularization:** đồ thị hai phía Nút ↔ Đặc trưng, trước (nhiều cạnh chéo) → sau (k cụm tách rời).
- **(e) Selective Embedding Updating:** embedding chia nhóm động C_x / tĩnh C_y; khối M³³ tách thành 4 khối động / tĩnh.

Màu: phần thay đổi của DyG-MF (khối landmark cố định, nút động trong (e)) dùng `#DB2777`. Không dùng cam/vàng như hình gốc của v6. Mũi tên xám, không dùng mũi tên đỏ.

---

### Slide 6b — Model: ba thành phần
Mẫu 2: 3 thẻ chính (trên) → công thức (dưới).
- **Dòng dẫn:** "Mỗi thành phần ứng với một hạn chế của phân rã ma trận (§4)".
- **Thẻ TSMF (a)–(c) · scalability:**
  - Chọn landmark: các nút gần tâm cụm nhất (50% số nút).
  - Chia ngẫu nhiên các nút còn lại thành s = 50 tập con.
  - Phân rã độc lập từng khối; landmark giữ embedding nhất quán giữa các tập con và các thời điểm.
  - Một bài toán O(n³) thành nhiều bài toán nhỏ.
- **Thẻ BR (d) · chống nhiễu:**
  - Dựa trên lý thuyết bi-clustering, thêm vào hàm mục tiêu dưới dạng số hạng điều chuẩn.
  - Ràng buộc rank để đồ thị hai phía nút – đặc trưng có đúng k thành phần liên thông.
  - Tối ưu đồng thời embedding và phân cụm.
  - Tách được theo từng tập con (Theorem 3).
- **Thẻ SEU (e) · hiệu quả và tốc độ:**
  - Làm mượt theo thời gian ở mức từng nút.
  - Nút động: cấu trúc hoặc embedding thay đổi nhiều (Δε lớn); μ = 0,16.
  - Chỉ cập nhật embedding nút động; nút tĩnh giữ cố định qua các thời điểm.
  - Không đưa nhiễu từ nút tĩnh vào, giảm chi phí tính toán.
- **Công thức (thẻ trung tính, Eq. 13):** 𝒪ₜ = ℒᵢₙₜᵣₐ + ℒᵢₙₜₑᵣ + α Σᵢ ‖Cᵢₜ − Cᵢₜ₋₁‖²_F + β ℒᴮᶜʳ
  Chú thích: hai số hạng đầu là phân rã ma trận trong và giữa các tập con; số hạng α làm mượt theo thời gian; số hạng cuối là bi-clustering regularization; α, β là siêu tham số (β = 20).

---

### Slide 7 — Thực nghiệm: baseline và thiết lập
Mẫu 4 · 3 thẻ ngang, không bảng.
- **Dòng dẫn:** "So sánh với 14 baseline, trung bình 5 lần chạy với seed khác nhau (§5)".
- **Thẻ 14 baseline:** Neural network (8): ghép cặp CSEA, DSCPCD; hai giai đoạn SepNE, node2vec, LINE, RNNGCN, ROLAND, TGC. Phân rã ma trận (6): PisCES, DYNMOGA, NE2NMF, RTSC, RDMA, jLMDC.
- **Thẻ chỉ số đánh giá:** NMI, NF1 so cụm dự đoán với nhãn; Modularity, Density đánh giá cụm không cần nhãn; thời gian chạy (giây) đo scalability.
- **Thẻ thiết lập:** trung bình 5 lần chạy, t-test (p < 0,005); grid search trên Birth-Death-30K; s = 50, r = 1.000, tỉ lệ landmark 0,5, μ = 0,16, λ = 0,2, β = 20.

---

### Slide 7b — Thực nghiệm: kết quả chính (NMI)
Mẫu 4 · biểu đồ cột (~70%) + ô số liệu bên phải.
- **Dòng dẫn:** "NMI trên 5 đồ thị thực (Table 2)".
- **Biểu đồ cột nhóm**, trục X: dataset, trục Y: NMI (%):

  | Method | Wikipedia | Dublin | arXiv | Flickr | Youtube |
  |---|---:|---:|---:|---:|---:|
  | RNNGCN | 40,3 | 52,2 | 45,4 | 48,5 | 47,6 |
  | ROLAND | 42,2 | 53,6 | 46,8 | 47,5 | 48,4 |
  | TGC | 41,3 | 52,8 | 45,8 | 47,8 | 47,9 |
  | DyG-MF | 50,4 | 56,1 | 51,8 | 52,3 | 51,8 |

  Màu: RNNGCN `#0284C7`, ROLAND `#16A34A`, TGC `#EA580C`, DyG-MF `#DB2777`.
- **Ô số liệu:** "11/11 dataset (6 tổng hợp + 5 thực) có NMI và NF1 cao nhất là DyG-MF (Table 2)".
- **Ghi chú đáy:** biểu đồ chỉ vẽ 3 baseline neural network trong 14 baseline. So với RNNGCN và ROLAND, DyG-MF cải thiện NMI 5% (Flickr) và 3,8% (Youtube), p < 0,005 (§5.1).

---

### Slide 7c — Thực nghiệm: chất lượng cụm
Mẫu 4 · 2 biểu đồ cột cạnh nhau.
- **Dòng dẫn:** "Modularity và Density trên Flickr, Youtube (Fig. 4)".
- **Trái — Modularity:** Flickr / Youtube: SepNE 0,395 / 0,332 · ROLAND 0,450 / 0,375 · RNNGCN 0,465 / 0,400 · DyG-MF 0,515 / 0,443.
- **Phải — Density:** SepNE 0,089 / 0,073 · ROLAND 0,107 / 0,091 · RNNGCN 0,130 / 0,105 · DyG-MF 0,151 / 0,132.
- **Ghi chú đáy:** NMI/NF1 phụ thuộc nhãn ground-truth; Modularity và Density không cần nhãn. So với 3 baseline tốt nhất trên 2 đồ thị lớn. Giá trị đọc từ Fig. 4 nên là xấp xỉ.

---

### Slide 7d — Thực nghiệm: độ bền với nhiễu
Mẫu 4 · 2 biểu đồ đường cạnh nhau, trục X: % cạnh nhiễu (0–30%), trục Y: NMI.
- **Dòng dẫn:** "NMI khi thêm 5–30% cạnh nhiễu vào mỗi snapshot (Fig. 6)".
- **Trái — Birth-Death-30K:** DyG-MF 99,9 → 95,8 · DYNMOGA (baseline tốt nhất) 98,2 → 91,2 · w/o BR 97,3 → 88,6.
- **Phải — Dublin:** DyG-MF 56,1 → 52,8 · DYNMOGA 53,8 → 47,7 · w/o BR 52,1 → 46,3.
- Đầy đủ 7 mốc (0, 5, …, 30%): Birth-Death-30K DyG-MF 99,9 / 98,9 / 98,2 / 97,9 / 97,5 / 96,6 / 95,8; DYNMOGA 98,2 / 97,6 / 95,8 / 94,5 / 94,6 / 93,6 / 91,2; w/o BR 97,3 / 95,5 / 93,3 / 92,8 / 91,9 / 90,8 / 88,6. Dublin DyG-MF 56,1 / 55,5 / 55,0 / 54,3 / 53,8 / 53,2 / 52,8; DYNMOGA 53,8 / 51,8 / 51,6 / 51,0 / 49,2 / 48,0 / 47,7; w/o BR 52,1 / 51,4 / 50,3 / 49,8 / 48,5 / 47,4 / 46,3.
- Màu: DyG-MF `#DB2777`, DYNMOGA `#0284C7`, w/o BR `#94A3B8` nét đứt.
- **Ghi chú đáy:** theo paper, bỏ BR làm NMI giảm nhiều hơn khi tăng nhiễu (§5.2). Giá trị đọc từ Fig. 6 nên là xấp xỉ.

---

### Slide 7e — Thực nghiệm: scalability
Mẫu 4 · 2 biểu đồ đường + ô số liệu ở đáy.
- **Dòng dẫn:** "Thời gian chạy (giờ) theo số snapshot và số nút (Fig. 5, Table 3)".
- **Trái — theo số snapshot (0, 10, …, 50):** SepNE 0 / 2,65 / 3,39 / 4,45 / 5,74 / 7,68 · node2vec 0 / 1,95 / 2,67 / 3,66 / 5,22 / 7,36 · ROLAND 0 / 3,40 / 4,36 / 5,71 / 7,54 / 10,10 · DyG-MF 0 / 0,61 / 0,74 / 0,88 / 1,15 / 1,37.
- **Phải — theo số nút (1K, 10K, 100K, 1M):** SepNE 1,31 / 1,95 / 2,53 / 16,70 · node2vec 1,79 / 3,78 / 5,33 / 28,04 · ROLAND 2,58 / 4,94 / 6,93 / 41,03 · DyG-MF 0,93 / 1,16 / 1,45 / 10,28.
- Màu: SepNE `#0284C7`, node2vec `#16A34A`, ROLAND `#EA580C`, DyG-MF `#DB2777`.
- **Ô số liệu:** "−44,6% thời gian chạy so với SepNE (baseline nhanh nhất): −52,3% trên đồ thị tổng hợp, −37,0% trên đồ thị thực (§5.3)".
- **Nguồn:** Table 3 và Fig. 5; giá trị trên đường đọc từ hình nên là xấp xỉ.

---

### Slide 7f — Thực nghiệm: ablation
Mẫu 4 · bảng (trên) + 3 ô số liệu (dưới).
- **Dòng dẫn:** "NMI khi bỏ từng thành phần (Table 2) và thời gian chạy (Table 3)".
- **Bảng NMI (%):**

  | Biến thể | Birth-30K | Hide-100K | Wikipedia | Dublin | arXiv | Flickr | Youtube |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | DyG-MF | 99,9 | 94,3 | 50,4 | 56,1 | 51,8 | 52,3 | 51,8 |
  | w/o TSMF | 99,9 | N/A | 50,6 | 56,4 | 52,0 | N/A | N/A |
  | w/o BR | 97,3 | 90,8 | 45,8 | 52,1 | 45,8 | 48,2 | 48,5 |
  | w/o SEU | 98,9 | 93,1 | 48,2 | 54,8 | 48,6 | 50,3 | 50,6 |

  Hàng DyG-MF theo quy tắc mục 3.1 (nền hồng 7%, chữ hồng đậm). N/A chữ `#94A3B8`.
- **3 ô số liệu:**
  - **45,8 so với 51,8:** NMI trên arXiv khi bỏ BR.
  - **48,6 so với 51,8:** NMI trên arXiv khi bỏ SEU.
  - **55.282 s so với 2.717 s:** thời gian chạy trên arXiv khi bỏ TSMF; bỏ TSMF thì Flickr, Youtube N/A.
- **Nguồn:** Table 2 và Table 3. N/A: không chạy được do giới hạn bộ nhớ hoặc thời gian.

---

### Slide 7g — Chạy thử của nhóm: NMI theo snapshot
Mẫu 4 · biểu đồ đường (~65%) + thẻ ghi chú bên phải.
- **Dòng dẫn:** "Kết quả chạy của nhóm trên SYN-FIX, SYN-VAR (N = 128, 10 snapshot); không phải số trong paper".
- **Biểu đồ NMI theo snapshot (0–9):**
  - SYN-FIX: 0,529 / 0,538 / 0,530 / 0,473 / 0,376 / 0,347 / 0,342 / 0,357 / 0,307 / 0,326
  - SYN-VAR: 0,529 / 0,452 / 0,355 / 0,376 / 0,379 / 0,459 / 0,361 / 0,308 / 0,269 / 0,281
  - Màu: SYN-FIX `#0284C7`, SYN-VAR `#16A34A` (không dùng `#DB2777` vì đây không phải kết quả của paper).
- **Thẻ ghi chú:**
  - NMI trung bình: SYN-FIX 0,413 · SYN-VAR 0,377.
  - NMI giảm dần theo snapshot: từ 0,529 (snapshot 0) xuống 0,326 (SYN-FIX) và 0,281 (SYN-VAR) ở snapshot 9.
  - Paper (Table 2): DyG-MF đạt NMI 100 (thang 0–100) trên cả hai dataset.
  - Thời gian mỗi snapshot khoảng 0,04 s. Độ đo của nhóm: NMI, ARI, F1 (paper dùng NMI, NF1).
- **Nguồn:** báo cáo kết quả chạy của nhóm (2026-11-03).

---

### Slide 7h — Chạy thử của nhóm: TSMF và SEU
Mẫu 4 · 2 bảng cạnh nhau + ghi chú đáy.
- **Dòng dẫn:** "Kết quả chạy của nhóm; N là số nút của đồ thị tổng hợp".
- **Bảng trái — TSMF so với phân rã ma trận thường (N = 128):**

  | Dataset | Phương pháp | NMI | s/bước |
  |---|---|---:|---:|
  | SYN-FIX | DyG-MF (TSMF) | 0,413 | 0,0401 |
  | SYN-FIX | MF thường | 0,491 | 0,0128 |
  | SYN-VAR | DyG-MF (TSMF) | 0,377 | 0,0379 |
  | SYN-VAR | MF thường | 0,471 | 0,0127 |

- **Bảng phải — SEU: có chọn lọc so với cập nhật toàn bộ:**

  | Dataset | Biến thể | NMI | s/bước | Tăng tốc |
  |---|---|---:|---:|---:|
  | SYN-FIX (N = 128) | có SEU | 0,413 | 0,0389 | 3,23× |
  | SYN-FIX (N = 128) | w/o SEU | 0,443 | 0,1258 | 1,00× |
  | SYN-VAR (N = 128) | có SEU | 0,377 | 0,0387 | 3,18× |
  | SYN-VAR (N = 128) | w/o SEU | 0,394 | 0,1230 | 1,00× |
  | SYN-FIX (N = 512) | có SEU | 0,205 | 0,3444 | 15,98× |
  | SYN-FIX (N = 512) | w/o SEU | 0,161 | 5,5021 | 1,00× |

- **Ghi chú đáy:**
  - Ở N = 128, MF thường cho NMI cao hơn và chạy nhanh hơn DyG-MF (TSMF); chưa thử TSMF ở quy mô lớn hơn.
  - SEU tăng tốc 3,2× (N = 128) và 16,0× (N = 512). Bỏ SEU thì NMI cao hơn ở N = 128 nhưng thấp hơn ở N = 512 (0,161 so với 0,205).
  - Paper (Table 2): bỏ SEU làm NMI giảm; kết quả N = 128 của nhóm không cùng chiều.
- **Nguồn:** báo cáo kết quả chạy của nhóm (2026-11-03); s/bước: giây mỗi bước thời gian.

---

### Slide 8 — Kết luận
Mẫu 1 (biến thể): 3 ô số liệu (trên) → thẻ chính tóm tắt (dưới).
- **Dòng dẫn:** "Tóm tắt ba thành phần và kết quả (Table 2–3, Fig. 4–6)".
- **3 ô số liệu** (số lớn teal, chú thích dưới):
  - **11/11** dataset có NMI và NF1 cao nhất (Table 2).
  - **−44,6%** thời gian chạy so với SepNE, baseline nhanh nhất (§5.3).
  - **16%** nút động được cập nhật mỗi snapshot (μ = 0,16).
- **Thẻ chính "Ba thành phần":**
  - **TSMF:** chia ma trận lớn thành nhiều ma trận nhỏ phân rã độc lập; chạy được tới đồ thị 3,2 triệu nút (Youtube).
  - **BR:** lọc đặc trưng nhiễu khỏi embedding; NMI giảm ít nhất khi thêm 5–30% cạnh nhiễu (Fig. 6).
  - **SEU:** chỉ cập nhật nút động (16%), giảm thời gian chạy.
  - **Kết quả:** NMI và NF1 cao nhất trên 11 dataset; Modularity và Density cao hơn 3 baseline trên Flickr, Youtube (Fig. 4).
