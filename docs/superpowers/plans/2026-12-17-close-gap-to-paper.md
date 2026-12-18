# Kế hoạch thu hẹp khoảng cách kết quả với paper DyG-MF

Ngày: 2026-12-17, sửa lần 2 cùng ngày · Trạng thái: **bước 1 và 2 đã chạy; H8 không đạt** · Paper: WWW '25 / arXiv:2502.06117

**Mục tiêu:** chạy bản sát paper nhất trước, biết rõ phần nào không khớp và vì sao, rồi mới thử cải tiến. Cải tiến luôn là dòng riêng, không thay dòng `DyG-MF`.

**Phạm vi:** SYN-FIX, SYN-VAR, Birth-Death; so với MF thường; ablation SEU. Không làm Wikipedia, Dublin, ablation landmark (Table 4).

## Quy tắc chung

- **Seed:** 100–102 để chọn thiết kế và tham số; **300–309** để kiểm chứng giả thuyết mới (200–209 đã dùng cho H1–H7); 0–4 chỉ chạy sau khi khóa cấu hình.
- Không chọn tham số trên đồ thị 8.000 nút, kể cả đồ thị pilot.
- Môi trường: Kaggle qua MCP, chỉ CPU, notebook private. Trước mỗi lần chạy: ước tính thời gian, kiểm tra quota, đối chiếu giới hạn 12 giờ mỗi phiên (xem `AGENTS.md`).
- Ngưỡng của mỗi bước chốt trước khi xem kết quả. Không đạt thì ghi là không đạt, không chỉnh thêm cho đến khi đạt.
- Mọi lần chạy ghi vào `results/runs.csv`.

## 1. Chẩn đoán

### Eq. 14 bỏ sót nút đổi cụm (nguyên nhân chính)

Code tính cả hai số hạng của Eq. 14 trên ma trận kề. Đây **không phải lỗi cài đặt**: paper ghi `w` là hàng của `W_t`, và `dyesP.m` của tác giả cũng tính phần đổi cạnh trên ma trận kề. Paper chỉ không rõ ở tâm cụm `θ`: Eq. 6–7 định nghĩa tâm trong không gian PPMI, còn Eq. 14 trừ tâm cho `w`.

Tỉ lệ tìm đúng nút đổi cụm, μ = 16%, cụm K-means như trong mô hình. SYN: seed 100–102. Birth-Death: mẫu 2.394 nút, trung bình 9 bước. Chưa đo NMI.

| | Eq. 14 (ma trận kề) | Chỉ tâm cụm | Eq. 14 trên PPMI | PPMI, bỏ t+1 |
|---|---|---|---|---|
| SYN-FIX giữ cạnh | 91% | 91% | 93% | 100% |
| SYN-VAR giữ cạnh | 73% | 73% | 73% | 100% |
| SYN-FIX sinh lại cạnh | 65% | 92% | 90% | 100% |
| SYN-VAR sinh lại cạnh | 45% | 73% | 70% | 100% |
| Mẫu Birth-Death | 19% | 55% | 70% | 97% |

- PPMI giúp nhiều khi cạnh thay đổi mạnh, gần như không giúp SYN giữ cạnh là cấu hình chính.
- Trên mẫu Birth-Death, PPMI dao động từ 29% đến 100% giữa các bước.
- Công thức nhìn cả t+1 cần ngân sách 18,75% cho SYN-FIX và 25% cho SYN-VAR, nên không thể tìm đủ ở μ = 16%.

### Tham số rời khỏi paper mà không có lợi

Trên validation (`results/tuning.csv`), β = 20 của paper gần như ngang giá trị đang dùng: SYN 84,52 so với 84,53 (β = 0,1); mẫu Birth-Death đều 100 (β = 0, tức BR đang tắt). NMI tăng theo `r` đến tận mép khoảng đã thử: 82,6 (8), 83,5 (16), 84,5 (32).

### BR chưa theo Theorem 2–3

Mặc định `br="subset"` tính trên `P^i`, theo `dyesP.m`. Theorem 2–3 tính trên `C^i`, đã có sẵn là `br="subset_c"`. Paper chứng minh BR bằng cách thêm cạnh nhiễu (Fig. 6), repo chưa có phép thử này.

### SYN-VAR còn lỗi ngay cả khi chọn đúng nút

Bản biết trước đáp án chỉ đạt 96,2 trên seed 0–4, trong khi bỏ SEU đạt 99,5. Giả thuyết: khởi tạo `C` trải trên mọi cột làm cụm mới trùng cột với nút tĩnh. **Chưa được kiểm chứng độc lập.**

### Dữ liệu Birth-Death

Mẫu 2.394 nút có 7 cụm, gần như không có cạnh giữa các cụm, và 3 trong 9 bước đổi 16–17% nút. Bộ 8.000 nút sinh theo mô tả của paper (39 cụm, 20% cạnh ra ngoài cụm, khoảng 5% nút đổi mỗi bước). Chạy thử 1 seed: DyG-MF 91,9; bỏ SEU 100; SEU so với t-1 100; MF thường 99,9.

## 2. Các bước

### Bước 1. Đưa tham số về sát paper (seed 100–102)

- [x] Đặt β = 20 cho mọi bộ và `br="subset_c"` làm mặc định của thí nghiệm. β không chọn lại nữa.
- [x] Thử `r` = 32, 64, 128 trên SYN-FIX, SYN-VAR và gen_syn2, cho `DyG-MF` và `w/o SEU`.
- [x] **Quy tắc chọn:** lấy `r` có NMI trung bình của `DyG-MF` trên SYN-FIX + SYN-VAR cao nhất; nếu chênh dưới 0,5 điểm thì lấy `r` nhỏ hơn.
- [x] Báo cáo cả mức thay đổi do đổi β và cách tính BR, kể cả khi điểm giảm.

**Notebook:** một. Đo trên máy local với 4 luồng: cả bước mất khoảng 3,5 phút.

**Kết quả (Kaggle, 3 phút, NMI trên seed 100–102):** `results/tuning.csv`

| `r` | SYN-FIX | SYN-VAR | gen_syn2 | SYN-VAR bỏ SEU | gen_syn2 bỏ SEU |
|---|---|---|---|---|---|
| 32 | 91,1 | 78,0 | 77,0 | 99,9 | 84,8 |
| 64 | 91,1 | 79,4 | 75,7 | 99,8 | **62,5** |
| 128 | 91,1 | 79,3 | 73,8 | 99,8 | 79,3 |

- Theo quy tắc, `r` = 64 được chọn: hơn `r` = 32 trung bình 0,7 điểm, nhờ SYN-VAR.
- Đổi β và cách tính BR không làm thay đổi đáng kể `DyG-MF`: SYN chênh dưới 0,1, gen_syn2 tăng 0,8. Bản bỏ SEU trên gen_syn2 giảm từ 87,9 xuống 84,8 (3 seed).
- **Điểm rơi ở `r` = 64 là do `r` bằng số landmark**, không phải do BR (β = 0 vẫn rơi). Chạy chẩn đoán trên máy local, gen_syn2, seed 100–105, bỏ SEU: với 48, 64, 96 landmark, NMI thấp nhất lần lượt ở `r` = 48, 64–80, 96. Paper dùng `r` = 1.000 với khoảng 15.000 landmark, nên không gặp trường hợp này.
- **Đã chốt `r` = 32** (người dùng duyệt). Quy tắc thêm điều kiện `r` nhỏ hơn số landmark của mọi bộ SYN. Đây là thay đổi **sau khi xem kết quả validation**, trước khi chạy seed test; phải ghi rõ trong báo cáo.

### Bước 2. Thử cạnh nhiễu cho BR (seed 300–309)

- [x] Thêm hàm tạo nhiễu: cộng 5, 10, 15, 20, 25, 30% số cạnh ngẫu nhiên vào mỗi snapshot của SYN-FIX và SYN-VAR. Viết test: đúng số cạnh, đồ thị đối xứng, không có khuyên.
- [x] Chạy 4 tổ hợp có/không BR × có/không SEU, kèm MF thường. Cần cả cặp bỏ SEU vì lỗi của SEU có thể che tác dụng của BR.
- [x] **H8 (chốt trước khi chạy):** lấy NMI trung bình ở mức 20, 25, 30% cho từng seed; đạt khi `DyG-MF` thắng `w/o BR` ít nhất 9/10 seed trên **cả** SYN-FIX và SYN-VAR, hòa không tính. Cặp bỏ SEU và bộ gen_syn2 chỉ báo cáo thêm.
- [x] Nếu H8 không đạt: ghi là chưa tái lập được tác dụng của BR, rồi đối chiếu cách cập nhật trong `dyesP.m`.

**Notebook:** một, `dyg-mf-step2-noise`, 1.050 lần chạy trong 15,5 phút (ước tính trước là 4–10 phút).

**Kết quả: H8 không đạt.** NMI, seed 300–309, `results/noise.csv`

| | Không nhiễu | 30% nhiễu | Có BR trừ không BR, mức 20–30% | Thắng / thua |
|---|---|---|---|---|
| SYN-FIX, DyG-MF | 92,3 | 89,5 | -0,02 | 0 / 3 |
| SYN-VAR, DyG-MF | 78,2 | 73,9 | -0,01 | 7 / 3 |
| gen_syn2, DyG-MF | 78,0 | 44,8 | +0,20 | 6 / 4 |
| SYN-FIX, bỏ SEU | 100 | 99,5 | -0,06 | 3 / 5 |
| SYN-VAR, bỏ SEU | 99,4 | 97,8 | +0,04 | 7 / 3 |
| gen_syn2, bỏ SEU | 87,1 | 60,2 | -0,17 | 4 / 6 |

**Vì sao BR gần như vô hại và vô ích ở đây** (chẩn đoán trên máy local, seed 100–102, 30% nhiễu, chưa phải kết luận):
- Với β = 20, số hạng BR chỉ bằng 1–2% sai số phân rã. Tăng β lên 200 hoặc 2.000 không giúp, đa số làm giảm điểm.
- Bản `w/o BR` của mình vẫn **đọc cụm** bằng vector kỳ dị của `C`, tức vẫn dùng một nửa ý tưởng bi-clustering. Thay bằng K-means trên `C` thì gen_syn2 bỏ SEU rơi từ 60,0 xuống 40,4; SYN-FIX từ 98,4 xuống 96,8; SYN-VAR từ 98,7 xuống 98,2. Paper không nói `w/o BR` đọc cụm bằng cách nào; `dyesP.m` dùng K-means trên `C`.
- Paper đo trên Birth-Death 30K và Dublin, không phải SYN: có BR hơn khoảng 2,6 điểm khi không nhiễu và khoảng 7 điểm khi 30% nhiễu (đọc từ Fig. 6).
- **Giả thuyết mới H12 (chưa chạy):** bỏ cả BR lẫn cách đọc cụm bằng vector kỳ dị làm giảm NMI ở mức nhiễu 20–30% trên ít nhất 9/10 seed. Cần seed mới 310–319, vì ý này có sau khi xem kết quả.

### Bước 3. Cải tiến của nhóm

Thiết kế chọn trên seed 100–102. Code: `reproduction/improve.py`; tùy chọn mới của `DyGMF`: `seu_space`, `init`, `readout`, mặc định vẫn là bản theo paper.

**Kết quả lúc thiết kế** (NMI, máy local, seed 100–102):

| | SYN-FIX | SYN-VAR | SYN-FIX sinh lại | SYN-VAR sinh lại | gen_syn2 | gen_syn2 sinh lại |
|---|---|---|---|---|---|---|
| DyG-MF | 91,1 | 78,0 | 70,1 | 66,4 | 77,0 | 41,4 |
| DyG-MF, gọn | 91,1 | 82,2 | 70,1 | 68,8 | 81,3 | 44,6 |
| Eq. 14 trên PPMI | 92,2 | 74,8 | 89,6 | 71,2 | 78,1 | 49,4 |
| PPMI, bỏ t+1 | 100 | 97,4 | 100 | 97,9 | 84,8 | 86,1 |
| PPMI, bỏ t+1, gọn | 100 | 99,5 | 100 | 99,9 | 88,3 | 86,7 |
| SEU so với t-1 | 100 | 96,8 | 100 | 98,0 | 83,4 | 91,3 |
| SEU so với t-1, gọn | 100 | 99,8 | 100 | 99,9 | 87,1 | 94,2 |
| Biết trước đáp án | 100 | 97,0 | 100 | 97,7 | 84,0 | 88,0 |
| Biết trước đáp án, gọn | 100 | 99,8 | 100 | 100 | 86,8 | 89,9 |
| Bỏ SEU | 100 | 99,9 | 99,9 | 100 | 84,8 | 88,9 |

"Gọn": ở snapshot đầu, k cột đầu của `C` khởi tạo ngẫu nhiên, các cột còn lại bắt đầu **bằng 0** nên luôn giống hệt nhau (hạng nhiều nhất k + 1); landmark động được khởi tạo lại ở mỗi bước. Nếu các cột còn lại có nền 0,01 thay vì 0 thì không còn tác dụng (96,3). Paper không nói khởi tạo thế nào.

**Giả thuyết, chốt trước khi chạy:** thắng ít nhất 9/10 seed trên mọi bộ ghi ở cột cuối, hòa không tính.

| | Tốt hơn | Đối chứng | Phải thắng trên |
|---|---|---|---|
| H9 | Eq. 14 trên PPMI | DyG-MF | SYN-FIX và SYN-VAR sinh lại cạnh |
| H10 | PPMI, bỏ t+1 | SEU so với t-1 | SYN-VAR giữ cạnh và sinh lại cạnh |
| H11 | Biết trước đáp án, gọn | Biết trước đáp án | SYN-VAR |
| H11b | SEU so với t-1, gọn | SEU so với t-1 | SYN-VAR giữ cạnh và sinh lại cạnh |
| H12 | DyG-MF | DyG-MF tắt BR và đọc cụm bằng K-means | SYN-FIX, SYN-VAR, gen_syn2 với 20–30% nhiễu |
| H13 | SEU so với t-1, gọn | Bỏ SEU | gen_syn2 giữ cạnh và sinh lại cạnh |

- [x] H9–H11b, H13: seed 300–309. H12: seed 310–319.
- [x] Mẫu Birth-Death: 3 seed khởi tạo, chỉ là quan sát vì chỉ có một đồ thị.

**Kết quả (2026-12-17):** H9, H11, H11b, H12 đạt; H10 và H13 không đạt. H12 đạt nhờ cách đọc cụm, không nhờ số hạng BR. Khởi tạo gọn làm giảm điểm trên mẫu Birth-Death ở cả ba cách chọn nút. Chi tiết: B9–B12 và D4 trong `docs/findings.md`.

**Notebook:** một cho code, một cho SYN, một cho Birth-Death, hai cái sau chạy song song.

### Bước 4. Thêm hai đồ thị Birth-Death 8.000 nút

- [x] Sinh hai đồ thị mới với seed sinh 2 và 3, cùng cờ như pilot. Tham số giữ như pilot (r = 64, β = 20, `subset_c`, μ = 16%).
- [x] Chạy DyG-MF, bỏ SEU, SEU so với t-1, MF thường trên hai đồ thị mới.
- [x] Thêm "PPMI, bỏ t+1" trên cả ba đồ thị. Bản này thay cho "Eq. 14 trên PPMI" ghi ban đầu, vì bước 3 cho thấy bỏ t+1 mới là phần có tác dụng lớn nhất. Không chạy khởi tạo gọn: nó làm giảm điểm trên mẫu Birth-Death.
- [x] Không đặt ngưỡng đạt/không đạt: 3 đồ thị là quá ít. Chỉ báo số từng đồ thị và trung bình.
- [x] Báo cáo trung bình trên 3 đồ thị.

**Notebook:** tách theo đồ thị và phương pháp. Theo pilot, mỗi đồ thị mất khoảng 1,9 giờ cho DyG-MF, 2,7 giờ cho bỏ SEU, 1,4 giờ cho SEU so với t-1 kèm MF thường. "PPMI, bỏ t+1" ước tính bằng SEU so với t-1 (chưa đo). Một notebook sinh dữ liệu, năm notebook chạy song song, dài nhất khoảng 4,3 giờ. Đã thử 3 phiên CPU song song; chưa rõ giới hạn tối đa của Kaggle.

**Kết quả (2026-12-17, `buoc4-birthdeath-8k`, NMI trung bình 3 đồ thị):** DyG-MF 90,4 (91,9 / 89,6 / 89,8), tìm đúng 59% nút đổi cụm; bỏ SEU 100,0; SEU so với t-1 100,0; PPMI, bỏ t+1 100,0; MF thường 99,8. Giây mỗi bước: 552, 1.075, 426, 499, 21. Thời gian thực tế dài hơn ước tính khoảng 10–30%; notebook dài nhất (r5) mất 4,7 giờ. Xem B13, C4 trong `docs/findings.md`.

Không dùng bản 4.000 nút 40 cụm: mỗi cụm chỉ có 100 nút, trong khi nút bậc 200 với 20% cạnh ra ngoài cần khoảng 160 hàng xóm cùng cụm.

### Bước 5. Khóa cấu hình và chạy test (seed 0–4)

- [ ] Ghi `results/config.json`, báo kết quả H8–H11, rồi mới chạy test.
- [ ] Chạy hai lần, NMI phải trùng.
- [ ] Cập nhật `results/summary_report.md`, `docs/findings.md`, `docs/versions.md`, notebook và slide.
- [ ] Bảng chính: `DyG-MF` (Eq. 14 trên ma trận kề, μ = 16%) cạnh số của paper. Cải tiến nằm ở bảng riêng.

**Notebook:** tách Birth-Death khỏi SYN, vì lần chạy đầy đủ trước mất khoảng 3 giờ 15 phút và phần lớn là Birth-Death.

## 3. Khi nào chia nhiều notebook

| Trường hợp | Cách chia |
|---|---|
| Cả bước dưới khoảng 1 giờ | Một notebook: mọi cấu hình dùng chung máy, code và dữ liệu |
| Một cấu hình mất từ 1 giờ trở lên | Tách theo đồ thị hoặc phương pháp, chạy song song |
| Ước tính vượt 12 giờ kể cả 30% dự phòng | Bắt buộc tách |
| Cần so tốc độ giữa các phương pháp | Cùng một notebook, chạy lần lượt |

Khi tách: mọi notebook lấy code từ một notebook code đã kiểm tra hash, và cùng một nguồn dữ liệu.

## 4. Hoãn lại

- **Tối ưu hạng `r` cho TSMF:** thay `M00` trong Eq. 11 bằng `ΦΨ`, tức đổi công thức của paper. Chỉ làm nếu thời gian chạy cản trở bước 4, và phải chứng minh điểm không đổi.
- **PPMI bằng ma trận thưa:** không đổi kết quả, làm khi cần tốc độ.
- **Wikipedia, Dublin, ablation landmark:** ngoài phạm vi đề bài.

## 5. Không kỳ vọng

- Đưa SYN-VAR lên 100 ở μ = 16% bằng Eq. 14 đúng công thức: ngân sách không đủ.
- PPMI kéo SYN giữ cạnh lên gần 100: số nút tìm đúng gần như không đổi.
- Kết luận được gì về Birth-30K và Birth-100K từ bộ 8.000 nút, ngoài xu hướng.
