# Design System — Slide thuyết trình DyG-MF

Bộ tiêu chuẩn bắt buộc cho mọi slide, hình vẽ, biểu đồ và bảng kết quả trong thư mục `presentation/` (và mọi hình xuất từ `reproduction/` dùng để đưa vào slide).

**Style gốc:** `Revisiting_Dynamic_Graph_Clustering_v7.pptx`. Mọi màu, font, kích thước và hình khối dưới đây lấy từ file này (đo trên slide 13,33 × 7,5 in, quy đổi sang canvas HTML 1280 × 720 px: 1 pt ≈ 1,33 px, 1 in = 96 px).

**Nguyên tắc gốc:** mỗi slide trả lời một câu hỏi của người nghe và nối sang bước tiếp theo của bài. Văn phong trung tính, mô tả bằng số liệu và nguồn (xem mục 4).

---

## 1. Khung sườn chuẩn (Master Layout)

### Slide bìa (Title Slide)
- **Nền:** trắng, có một hình tròn lớn viền mảnh `#EFEFEF` kèm bóng mờ, căn giữa, cao tràn slide (rộng ~82% slide).
- **Tiêu đề:** tên bài báo, căn giữa trong hình tròn, font tiêu đề (mục 4) đậm, ~81 px, màu `#14304F`, 3 dòng.
- **Ngay dưới tiêu đề:** hàng chip mục lục, gồm 4–5 phần. Chip là hình viên thuốc (bo tròn 50%), nền `#E4F2F3`, chữ `#0E7C86` đậm ~19 px. Bản HTML: bấm vào chip thì nhảy tới slide đầu của phần đó.
- **Dưới chip:** dòng nguồn `Li et al. · ACM Web Conference (WWW '25) · arXiv:2502.06117`, ~21 px, màu `#6B7785`.

### Slide nội dung (Cấu trúc 3 tầng)
| Tầng | Vị trí (trên 1280 × 720) | Nội dung |
| --- | --- | --- |
| **Header** | top 29 px, cao ~64 px | **Huy hiệu tròn** đường kính 60 px, nền `#0E7C86`, số mục màu trắng (font tiêu đề, đậm, 29 px) + **tiêu đề mục** (font tiêu đề, đậm, 40 px, `#14304F`), đặt cạnh huy hiệu. Không kẻ đường phân cách dưới header. **Không có dòng takeaway.** |
| **Dòng dẫn** *(tùy chọn)* | top ~104 px | 1 dòng mô tả nội dung slide (định nghĩa, số lượng, nguồn), 21–24 px. Cụm từ khóa in đậm màu `#0E7C86` hoặc `#14304F`. **Chỉ mô tả, không kết luận.** VD: "**11 dataset:** 6 đồ thị tổng hợp và 5 đồ thị thực (Table 1)". |
| **Body** | từ ~155 px đến ~660 px | Theo đúng 1 trong 5 mẫu bố cục ở mục 2. Lề trái/phải 48 px. |
| **Footer** | top ~674 px | Trái: `DyG-MF`, 13 px, `#6B7785`. Phải: `X / N`, 15 px, `X` đậm `#14304F`, `/ N` màu `#6B7785`. Không kẻ đường phân cách. |

**Quy tắc header:**
- Tiêu đề là tên mục, ngắn gọn (VD: "Related Works", "Input – Dữ liệu đầu vào"), không viết thành câu kết luận.
- **Một mục trải trên nhiều slide** thì giữ cùng số mục và thêm hậu tố chữ: `5`, `5b`, `5c`. Không đánh số lại các mục sau.

### Thẻ (card)
Mọi khối nội dung là thẻ bo góc ~12 px, **không viền**. Tiêu đề thẻ đậm ~21 px, màu theo loại thẻ. Gạch đầu dòng cùng màu với tiêu đề thẻ.

| Loại thẻ | Nền | Tiêu đề / bullet | Dùng cho |
| --- | --- | --- | --- |
| **Thẻ hạn chế** | `#FCEFE0` | `#C86A1A` | Hạn chế, vấn đề của phương pháp cũ |
| **Thẻ chính** | `#E4F2F3` | `#0E7C86` | Cải tiến của DyG-MF, khái niệm chính, đầu ra |
| **Thẻ trung tính** | `#F1F4F7` | `#14304F` | Chú thích hình, khối đầu vào, công thức |
| **Thẻ ghi chú** | `#F8FAFC`, viền 1 px `#E2E8F0` | `#0E7C86` | Khối *Ghi chú* cạnh bảng (Mẫu 4) |

---

## 2. Năm mẫu bố cục (Layout Patterns)

Mỗi slide nội dung chọn đúng 1 mẫu:

| Loại nội dung | Cấu trúc bố cục | Quy tắc trình bày |
| --- | --- | --- |
| **1. Đặt vấn đề & Động lực** *(Introduction)* | **2 cột:** trái là thẻ hạn chế (trên) → thẻ chính "Cải tiến" (dưới); phải là 1–2 biểu đồ thực nghiệm + thẻ trung tính chú thích ngay dưới. | Bullet tối đa 1–2 dòng. Chú thích hình mở đầu bằng nhãn đậm `#14304F` ("(a) So sánh thời gian chạy") rồi giải thích trục X/Y. |
| **2. Quy trình / Đầu vào & Toán học** *(Method / Input)* | **Tổng quan → Chi tiết:** sơ đồ khối/chuỗi dữ liệu → ví dụ cụ thể → công thức chốt. | Hình có chú thích nhỏ "Hình n: …" ngay dưới. Công thức đặt trong thẻ trung tính hoặc khung trắng, ngay dưới có 1 dòng chú thích ký hiệu (`#6B7785`). |
| **3. Trực quan hóa Trước – Sau** *(Output / Ablation)* | **Thẻ chính trên cùng** (1–2 thẻ ngang nêu đầu ra) + **chia đôi ngang** trạng thái 1 / trạng thái 2, có mũi tên chuyển đổi. | Tối đa 1–2 dòng ghi chú ở đáy. Phần thay đổi (VD: nút động) là thứ duy nhất được dùng màu DyG-MF. |
| **4. Dữ liệu & Kết quả** *(Dataset / Benchmark)* | **Bảng (~60%) + thẻ ghi chú** bên phải. | Xem quy tắc bảng ở mục 3.3. |
| **5. Định vị Related Works** | Xem **mục 2.1**. Không dùng sơ đồ cây phân loại. | Không có dòng chốt `→` hay thanh banner kết luận ở cuối slide; bảng và sơ đồ tự thể hiện vị trí của DyG-MF. |

Ánh xạ cho DyG-MF:
- Introduction (chi phí MF, nhiễu) → Mẫu 1
- Input (snapshot → W → PMI) · pipeline TSMF / BR / SEU → Mẫu 2
- Output (embedding → nhãn, nút động/tĩnh) · ablation SEU on/off → Mẫu 3
- Dataset · bảng NMI / ARI / F1 → Mẫu 4
- Related Works → các slide đi sâu từng hướng dùng Mẫu 2 nhưng không có công thức (xem 2.1); slide định vị dùng Mẫu 5 (biến thể A, có thể thêm B)

### 2.1. Mẫu 5: Related Works định vị DyG-MF so với các hướng trước

Thay vì liệt kê phân loại, slide cho thấy mỗi hướng trước xử lý được gì, chưa xử lý được gì, và thành phần nào của DyG-MF liên quan tới điểm đó.

**Quy tắc chung cho mọi slide Related Works:**
- **Không có công thức, không có ký hiệu toán** (VD: không viết G₁…G_τ, Z_t, C_t, O(n³)). Mô tả bằng từ ngữ ("chuỗi snapshot", "ma trận kề của snapshot trước và hiện tại", "thời gian tăng theo bậc ba của số nút"); định lượng bằng số liệu từ paper.
- **Slide đi sâu một hướng** chỉ có sơ đồ: tên phương pháp, cơ chế và hạn chế nằm trong sơ đồ (đầu làn, trên mũi tên, hộp ✕), không có thẻ chữ hay công thức riêng.

**Biến thể A (mặc định): Dòng kế thừa + Bảng định vị ✓/✗**
1. **Dòng kế thừa (trên):** 3–5 ô ngang nối bằng `→` (quan hệ kế thừa) hoặc `+` (mượn ý tưởng). Mỗi ô ghi tên + năm, 1 dòng đóng góp và 1 dòng hạn chế (`#6B7785`). Ô thường nền `#F1F4F7`; nhánh được mượn ý tưởng (VD: SepNE) nền trắng, viền đứt `#94A3B8`. Ô DyG-MF nền `#DB2777`, chữ trắng.
2. **Bảng định vị (giữa):** mỗi hàng là một *họ* phương pháp, mỗi cột là một *tiêu chí* viết dạng câu hỏi. Dưới tiêu đề cột có thể ghi chữ nhỏ "liên quan: X" (X là thành phần của DyG-MF).
   - Mỗi họ chỉ ghi 1–2 tên đại diện, chữ nhỏ màu `#94A3B8`, đặt trong ngoặc.
   - Lý do của dấu ✗ viết ngắn (2–4 từ) ngay cạnh dấu, không xuống dòng.
   - Hàng DyG-MF đặt cuối, mỗi ô ✓ ghi tên thành phần tương ứng (SEU, TSMF, BR).

**Biến thể B (tùy chọn): Mắt xích yếu trên cùng pipeline**
- Chỉ giữ các hướng dẫn tới DyG-MF (VD: nhánh phân rã ma trận: SepNE, MF tiến hóa, jLMDC). Các hướng khác chỉ xuất hiện ở slide đi sâu và bảng định vị.
- Các họ là những dải ngang đi qua *cùng* các bước (VD: Đầu vào → Tiền xử lý → Biểu diễn / Phân rã → Xử lý thời gian → Phân cụm). Các bước thẳng cột để so theo chiều dọc. Mỗi ô, kể cả ô Đầu vào, giải thích bằng từ ngữ (VD: "ma trận kề của snapshot trước và hiện tại").
- Ô thường nền `#F1F4F7`. Mỗi dải chỉ có **một** mắt xích yếu: nền trắng, viền đứt `#94A3B8` + huy hiệu ✕ nền `#14304F`, kèm 1 con số bằng chứng nhỏ.
- Hàng DyG-MF cách các hàng trên bằng một đường kẻ. Chỉ các ô tương ứng với một ✕ mới tô `#DB2777`, mỗi ô ghi "ứng với ✕ của [họ nào]".

**Bằng chứng:** mọi ✓ / ✗ / ✕ và mọi con số phải truy được về paper (Table/Fig/§). Ô nào chỉ là suy luận thì dùng `△`.

---

## 3. Hệ thống màu (Color System)

Cố định cho toàn bộ bài: slide, sơ đồ, biểu đồ matplotlib, bảng.

### 3.1. Bảng màu
| Nhóm màu | Vai trò | Mã màu |
| --- | --- | --- |
| **Nền** | Nền slide; nền thẻ ghi chú, ô phụ. | `#FFFFFF` · `#F8FAFC` · `#F1F4F7` |
| **Chữ** | Tiêu đề, nhãn đậm trong chú thích; chữ thân bài; chữ phụ (chú thích, footer, nguồn). | Tiêu đề `#14304F` · thân bài `#26323F` · phụ `#6B7785` |
| **Màu chủ đạo (teal)** | Huy hiệu số mục, chip mục lục, tiêu đề thẻ chính / thẻ ghi chú, từ khóa trong dòng dẫn. | `#0E7C86` · nền nhạt `#E4F2F3` |
| **Màu hạn chế (cam đất)** | Chỉ dùng cho thẻ hạn chế (tiêu đề + bullet). | `#C86A1A` · nền nhạt `#FCEFE0` |
| **Trung tính (Baseline)** | Phương pháp cũ, ô giá trị 0, thành phần giữ nguyên (VD: nút tĩnh), đường kẻ, mũi tên, ✗. | `#E2E8F0`, `#94A3B8` |
| **Phân nhóm (Semantic)** | Phân biệt cụm/nhóm dữ liệu hoặc các đường baseline. | **Sơ đồ (pastel):** `#BFDBFE`, `#BBF7D0` · **Biểu đồ:** `#0284C7`, `#16A34A`, `#EA580C` |
| **Màu DyG-MF** | DyG-MF **bên trong hình dữ liệu**: chuỗi/cột trong biểu đồ, hàng trong bảng kết quả/định vị, ô trong sơ đồ pipeline, phần thay đổi trong hình Trước–Sau. Khớp màu "Ours" trong Fig. 1 của paper. | `#DB2777` · hàng bảng: nền `#DB2777` độ mờ 7% + chữ `#DB2777` đậm |

> Phân vai: **teal** = khung trình bày (cấu trúc, nhãn, thẻ). **`#DB2777`** = DyG-MF trong dữ liệu. Trong văn bản và thẻ, "DyG-MF" dùng màu teal (VD: thẻ "Các cải tiến của DyG-MF"), không dùng hồng. Không dùng `#DB2777` cho bất kỳ baseline nào. Cam đất `#C86A1A` chỉ cho thẻ hạn chế, không dùng trong biểu đồ. Không dùng đỏ cho lỗi hay ✗.

### 3.2. Ký hiệu đánh giá
| Ký hiệu | Màu | Ý nghĩa |
| --- | --- | --- |
| ✓ | `#14304F` đậm | Đạt |
| ✗ | `#94A3B8` | Không đạt |
| △ | `#94A3B8` | Đạt một phần / chưa có bằng chứng rõ |
| ✕ (huy hiệu tròn) | nền `#14304F`, chữ trắng | Mắt xích yếu trong sơ đồ pipeline |

### 3.3. Bảng
- **Hàng tiêu đề:** nền `#0F172A`, chữ trắng đậm.
- **Thân bảng:** nền trắng, chữ `#1E293B` ~19 px. Cột tên (VD: tên dataset) in đậm. Chữ căn trái, số căn phải.
- **Phân nhóm hàng:** nhóm thứ hai tô nền `#EFF6FF`. Không kẻ dọc, không tô xen kẽ (zebra).
- **Hàng DyG-MF** (bảng kết quả, bảng định vị): theo mục 3.1.

---

## 4. Chữ, kích thước và định dạng số

- **Hai font, theo v7:**
  - **Font tiêu đề (serif):** Cambria (dự phòng web: Georgia, "Times New Roman", serif). Chỉ dùng cho tiêu đề bìa, tiêu đề slide, số mục trong huy hiệu.
  - **Font nội dung (sans):** Calibri (dự phòng web: Carlito, "Segoe UI", Arial, sans-serif). Dùng cho mọi chữ còn lại.
  - Phân cấp bằng font, độ đậm và cỡ chữ; không đổi màu chữ liên tục.
- **Thang cỡ chữ** trên canvas 1280 × 720 (pt trong v7 → px):

| Vai trò | Font | Cỡ | Độ đậm / màu |
| --- | --- | ---: | --- |
| Tiêu đề bìa | tiêu đề | 81 px (61 pt) | đậm · `#14304F` |
| Tiêu đề slide | tiêu đề | 40 px (30 pt) | đậm · `#14304F` |
| Số mục trong huy hiệu | tiêu đề | 29 px (22 pt) | đậm · trắng |
| Dòng dẫn | nội dung | 21–24 px (16–18 pt) | thường; từ khóa đậm |
| Tiêu đề thẻ | nội dung | 21 px (16 pt) | đậm · màu theo loại thẻ |
| Thân bài, ô bảng | nội dung | 19 px (14 pt) | thường; nhãn đầu ý in đậm |
| Ý phụ trong thẻ | nội dung | 17 px (13 pt) | thường |
| Chú thích hình, nguồn ký hiệu | nội dung | 16–17 px (12–13 pt) | `#6B7785` |
| Footer | nội dung | 13 px (10 pt) | `#6B7785` |
| Chữ nhỏ nhất (tên đại diện, bằng chứng dưới ✕) | nội dung | ≥ 13 px | `#94A3B8` / `#6B7785` |

- **Định dạng số:** trong văn bản tiếng Việt, chấm phân cách hàng nghìn và phẩy thập phân (`40.000 giây`, `NMI 28,3`). Bảng trích từ paper được giữ định dạng gốc, nhưng trong một bảng chỉ dùng một quy ước.
- **Văn phong trung tính:** mô tả bằng số liệu và nguồn, không dùng từ khẳng định mạnh như *duy nhất, tất yếu, sống còn, vượt trội, hoàn toàn, chắc chắn, chứng minh*. VD: ✗ "DyG-MF là phương pháp duy nhất đạt cả 4 tiêu chí" → ✓ "DyG-MF: ✓ ở cả 4 cột (Table 2–3)".
- **Không dùng ẩn dụ, hình ảnh so sánh:** gọi đúng tên cơ chế hoặc nêu số liệu. VD: ✗ "cài cắm hạt giống SepNE" → ✓ "giới thiệu SepNE trước để dùng ở slide tổng hợp"; ✗ "trần độ chính xác" → ✓ "NMI trên Flickr ≤ 48,5 (Table 2)"; ✗ "phá rào cản O(n³)", "nút thắt chí mạng", "sụp đổ ở quy mô lớn" → ✓ "N/A từ 100K nút (Table 2–3)".
- **Văn bản:** tiếng Việt có dấu. Thuật ngữ kỹ thuật giữ tiếng Anh (embedding, snapshot, landmark…). Lần đầu viết tắt TSMF / BR / SEU thì ghi kèm tên đầy đủ.

---

## 5. Hình ảnh

1. **Ưu tiên vẽ lại** sơ đồ bằng HTML/SVG theo bảng màu ở mục 3. Chụp hình gốc từ paper hay từ các baseline sẽ phá bảng màu.
2. **Hình chụp từ paper** chỉ dùng khi DyG-MF trong hình đã có màu hồng, còn baseline dùng màu khác (VD: Fig. 1). Bắt buộc có thẻ trung tính chú thích trục X/Y bằng tiếng Việt ngay dưới hình.
3. **Hình có màu đánh dấu DyG-MF khác `#DB2777`** (VD: viền cam đánh dấu nút động) phải vẽ lại, không được dùng nguyên hình.
4. **Không dùng hình nền tối** (VD: sơ đồ nền đen). Mọi hình nền trắng.
5. Số liệu minh họa không lấy từ paper phải ghi rõ: *"Số liệu chỉ để minh họa."*

---

## 6. Định dạng bàn giao (HTML deck)

- **Một file `.html` tự chứa:** ảnh nhúng base64, không phụ thuộc file ngoài.
- **Canvas cố định 1280 × 720 px.** Cả khối được scale cho vừa màn hình, không viết layout responsive riêng cho từng slide.
- **Điều khiển:** `← →` chuyển slide · `F` toàn màn hình · `#số` trên URL để mở thẳng một slide. Nút điều hướng ẩn, chỉ hiện khi rê chuột, và không được che footer.
- **Không có ghi chú người nói** trong file.
- **In:** `Ctrl+P` cho mỗi slide một trang 1280 × 720 để xuất PDF.
- **Một file duy nhất, sửa tại chỗ:** deck hiện hành là `Revisiting_Dynamic_Graph_Clustering_v9.html`. Mọi lần cập nhật slide (nội dung, bố cục, thêm/bớt slide) đều chỉnh sửa trực tiếp trên file này. Không tạo file mới, không tăng số phiên bản, không tạo bản sao. Lịch sử thay đổi lưu bằng git.

---

## 7. Checklist cho mỗi slide

- [ ] Header: huy hiệu tròn teal có số mục (hoặc `5b`…) + tiêu đề serif navy; không có takeaway
- [ ] Dòng dẫn (nếu có) chỉ mô tả, không kết luận
- [ ] Footer có `DyG-MF` bên trái, `X / N` bên phải
- [ ] Body theo đúng 1 trong 5 mẫu bố cục. Related Works dùng biến thể A/B, không dùng cây phân loại
- [ ] Thẻ đúng loại: hạn chế = cam đất, chính = teal, trung tính = xám
- [ ] `#DB2777` chỉ xuất hiện cho DyG-MF bên trong biểu đồ / bảng / sơ đồ
- [ ] ✓ / ✗ / △ / ✕ đúng màu ở mục 3.2; mọi ký hiệu và con số có nguồn trong paper
- [ ] Văn phong trung tính, không có từ khẳng định mạnh, không có ẩn dụ
- [ ] Biểu đồ có chú thích trục. Bảng: hàng tiêu đề nền tối, chữ căn trái, số căn phải, không kẻ dọc
- [ ] Hai font (Cambria cho tiêu đề, Calibri cho nội dung), nền trắng, không có chữ nhỏ hơn 13 px
- [ ] **Render thử ở 1280 × 720:** không tràn chữ, không có chữ bị cắt, footer không bị che
- [ ] Không có ghi chú người nói, không có dòng chốt `→` / banner kết luận
- [ ] Sửa trực tiếp trên file deck hiện hành, không tạo file HTML mới
