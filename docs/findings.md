# Những điều đã xác nhận qua thực nghiệm

Cập nhật: 2026-12-17, nhánh `merge-tuan`. Số là NMI (0-100), trung bình theo seed. Khi sửa code hoặc chạy lại, số trong CSV là chuẩn, không phải file này.

**Nguồn**
- **[K]** Chạy trên Kaggle, seed test 0-4, hai lần chạy cho điểm giống hệt nhau: `results/*.csv`.
- **[H]** Kiểm chứng giả thuyết, seed 200-209, ngưỡng chốt trước khi chạy: `results/hypotheses/`. Chạy bằng bản trước khi gộp (BR trên toàn bộ C).
- **[X]** Chạy chéo code của Tuan (`47a0e78`) và code của mình trước khi gộp (`6b772d3`) trên cùng đồ thị, 5 seed: `results/cross_run/`.
- **[N]** Thử cạnh nhiễu trên Kaggle, seed 300-309, r = 32, β = 20, BR trên C của từng tập con: `results/noise.csv`.
- **[I]** Kiểm chứng các cải tiến của nhóm trên Kaggle, cùng cấu hình với [N], ngưỡng chốt trước khi chạy (thắng ít nhất 9/10 seed): `results/improve_syn.csv` (seed 300-309), `results/improve_readout.csv` (seed 310-319), `results/improve_birthdeath.csv` (một đồ thị, 3 seed khởi tạo, chỉ là quan sát).
- **[B8K]** Ba đồ thị Birth-Death 8.000 nút sinh bằng bộ sinh có trong repo của tác giả (seed sinh 1, 2, 3; 39 cụm, 20% cạnh ra ngoài cụm), chạy trên Kaggle, 1 seed mô hình, tham số chốt trước khi xem điểm: `results/birthdeath_8k/` (đồ thị 1 ở thư mục gốc, đồ thị 2, 3 ở `seed2/`, `seed3/`).

**Đọc số Birth-Death cẩn thận:** chỉ có một đồ thị, 5 seed chỉ đổi khởi tạo mô hình. Đây là mẫu 2.394 nút trích từ bản 100K, không phải bản 30K của paper, nên không so trực tiếp với 99,9.

**Birth-Death quá dễ với phân cụm từng snapshot.** Trong mẫu, không có cạnh nào nối hai cụm khác nhau (giữa các nút có nhãn), nên chỉ cần lấy thành phần liên thông là đạt NMI 100 ở cả 10 snapshot. Bản gốc 100K cũng vậy: 0,003% cạnh nối hai cụm, thành phần liên thông đạt 98,5-98,6. Paper mô tả tham số trộn 0,2. Vì vậy điểm 100 của bản bỏ SEU trên bộ này không chứng minh phần phân rã tốt; bộ này chỉ cho biết SEU có giữ được nhãn đúng qua các bước hay không.

"Giữ cạnh": cạnh giữa các nút không đổi cụm được giữ lại. "Sinh lại": mọi cạnh được sinh lại ở mỗi snapshot.

## A. Mức độ khớp với paper

**A1. SYN-FIX đạt mức của paper khi μ = 20%, không đạt khi μ = 16%.** [K], giữ cạnh

| | Paper | μ = 16% | μ = 20% | Bỏ SEU |
|---|---|---|---|---|
| SYN-FIX | 100 | 90,6 | 99,6 | 99,9 |
| SYN-VAR | 100 | 76,8 | 85,0 | 99,5 |
| Birth-Death (mẫu) | không so được | 71,8 | 72,7 | 100 |

**A2. Trên SYN-FIX, kết quả này không phải do riêng code của mình.** [X] Trên cùng đồ thị giữ cạnh, μ = 20%, code của Tuan đạt 99,9 và code của mình đạt 99,8.

**A3. Cách sinh cạnh ảnh hưởng mạnh đến kết quả.** [H1] Với μ = 20%, giữ cạnh thắng sinh lại cạnh 10/10 seed trên cả hai bộ: SYN-FIX 99,9 so với 74,6; SYN-VAR 85,8 so với 67,5. Paper không ghi dùng cách nào.

## B. SEU (Eq. 14)

**B1. Với μ = 16%, SEU theo Eq. 14 làm giảm độ chính xác.** [K] Bỏ SEU thắng 5/5 seed trên cả 7 bộ, hơn 8,6 đến 44,8 điểm. Paper báo ngược lại. Ở μ = 20%, hai bản gần bằng nhau trên SYN-FIX giữ cạnh (chênh 0,3), bỏ SEU vẫn thắng 5/5 ở 6 bộ còn lại.

**B2. Trên SYN giữ cạnh, μ phải đủ cho cả nút đổi cụm ở t và nút đổi ở t+1.** [H2, H2b] Khi đủ, Eq. 14 tìm đúng 100% nút đổi cụm ở 815/815 bước; khi thiếu, trung bình 79,9%. Quy tắc vẫn đúng khi gấp đôi số nút chuyển (200/200 bước). Mức cần: SYN-FIX 18,75%, SYN-VAR 25%, trong khi paper dùng 16%.

**B3. Nguyên nhân của B2 là Eq. 14 nhìn cả snapshot t+1.** [H3] Bỏ t+1 thì μ = 16% đã tìm đúng 100% nút đổi cụm trên cả SYN-FIX và SYN-VAR giữ cạnh.

**B4. "SEU so với t-1" (biến thể của nhóm) tốt hơn Eq. 14 ở μ = 16%.** [K] Thắng 5/5 seed trên cả 7 bộ, hơn 4,8 đến 48,3 điểm: SYN-VAR 96,4 so với 76,8; Birth-Death 91,8 so với 71,8. Biến thể được chọn trên SYN, nên Birth-Death là dữ liệu mới đối với nó. Đây không phải phương pháp của paper.

**B5. "SEU so với t-1" vẫn không hơn bản bỏ SEU trên các bộ giữ cạnh và Birth-Death.** [K] Thua 3,1 điểm trên SYN-VAR và 8,2 trên Birth-Death (0/5 seed thắng); ngang nhau trên SYN-FIX. [H6] Trên dữ liệu khó giữ cạnh: thắng 0/10 seed, 83,0 so với 87,7.

**B6. Trên mẫu Birth-Death, Eq. 14 thua chọn nút ngẫu nhiên.** [K] 71,8 so với 76,9, thua 5/5 seed. Eq. 14 chỉ tìm được 19% nút đổi nhãn.

**B7. Chuẩn hóa hai số hạng của Eq. 14 (cách của Tuan) giúp trên Birth-Death và khi sinh lại cạnh, không giúp khi giữ cạnh.** [K] Hơn 9,8 điểm trên Birth-Death và 8,9 đến 30,7 điểm trên ba bộ sinh lại cạnh, đều 5/5 seed. Trên ba bộ giữ cạnh: -0,2, +0,2 và -3,1 điểm, không nhất quán giữa các seed.

**B8. SEU giảm thời gian mỗi bước.** [K] Ở 2.048 nút: 3,9 giây so với 25,4 giây khi bỏ SEU, nhanh khoảng 6,5 lần. Một đồ thị, trung vi 3 lần đo.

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

## C. Phân rã ma trận và TSMF

**C1. Phần phân rã không phải nguyên nhân điểm thấp.** [K] Bỏ SEU đạt 99,5 đến 100 trên SYN-FIX, SYN-VAR (cả hai cách sinh cạnh) và Birth-Death. Cả ba bộ đều dễ khi phân cụm từng snapshot (spectral đạt 99,5 đến 100 trên SYN; xem lưu ý về Birth-Death ở đầu file); trên gen_syn2 khó hơn, bỏ SEU đạt 88,0.

**C2. TSMF giữ được độ chính xác so với phân rã toàn ma trận.** [K] Tắt SEU, BR và làm mượt: chênh không quá 0,1 điểm trên SYN-FIX và SYN-VAR; hơn 1,8 trên Birth-Death; kém 1,2 và 1,5 trên hai bộ gen_syn2.

**C3. Trong code của mình, TSMF với 50% landmark chậm hơn phân rã toàn ma trận.** [H7] Ở 4.096 nút: 15,0 giây so với 4,1 giây; với 5% landmark là 3,0 giây. Chỉ đo tới 4.096 nút, không nói gì về cỡ 30K trở lên.

**C4. Ở 8.000 nút, MF thường nhanh hơn mọi bản DyG-MF hơn 20 lần với NMI gần bằng.** [B8K] MF thường 21 giây/bước, NMI 99,8; DyG-MF nhanh nhất (SEU so với t-1) 426 giây/bước, NMI 100,0. Vậy lợi ích tốc độ của SEU chỉ đúng khi so trong DyG-MF (có và không SEU), không đúng khi so với MF thường. Đây là code của mình, chưa tối ưu, và chưa đo cỡ 30K.

## D. BR

**D1. Trên dữ liệu không thêm nhiễu, BR theo từng tập con không tạo khác biệt đáng kể trên SYN.** [K] Chênh lệch trung bình giữa có và không có BR dưới 0,1 điểm ở bốn bộ SYN-FIX và SYN-VAR, dưới 0,6 điểm ở hai bộ gen_syn2.

**D2. BR quá mạnh làm hỏng kết quả trên dữ liệu khó (gen_syn2), khi tính trên toàn bộ C.** [H5] β = 100 cho 40,5, β = 0 cho 81,3.

**D3. Thêm cạnh nhiễu, vẫn không thấy BR giúp trên SYN.** [N] Giả thuyết H8, ngưỡng chốt trước, không đạt: với 20–30% cạnh nhiễu, có và không BR chênh không quá 0,2 điểm trên SYN-FIX, SYN-VAR và gen_syn2, dù có hay không có SEU. Paper báo BR hơn khoảng 7 điểm ở 30% nhiễu, nhưng trên Birth-Death 30K và Dublin. Bản `w/o BR` của mình vẫn đọc cụm bằng vector kỳ dị của C, nên chưa loại hết phần bi-clustering (xem D4).

**D4. Cách đọc cụm qua đồ thị hai phía có ích; số hạng BR trong hàm mục tiêu thì chưa thấy.** [I] H12 đạt: với 20-30% cạnh nhiễu, DyG-MF hơn bản vừa tắt BR vừa đọc cụm bằng K-means trên C 0,4 điểm (SYN-FIX, 9/10 seed), 1,4 (SYN-VAR, 10/10) và 9,8 (gen_syn2, 10/10). Tách từng phần: chỉ tắt BR đổi không quá 0,1 điểm; chỉ đổi cách đọc mất 0,5, 1,2 và 9,2 điểm. Vậy gần như toàn bộ chênh lệch đến từ cách đọc cụm, không được viết H12 là bằng chứng cho `β·Tr(FᵀLF)`.

## Giả thuyết đã bị bác bỏ

- **H4:** "số hạng cấu trúc của Eq. 14 chỉ gây hại khi sinh lại cạnh". Không đạt ngưỡng đã chốt: trên SYN-FIX bỏ số hạng này chỉ thắng 4/10 seed.
- **H6:** "SEU làm tăng độ chính xác" (xem B5).
- **H8:** "BR giúp khi có 20-30% cạnh nhiễu" trên SYN (xem D3).
- **H10:** "Eq. 14 trên PPMI, bỏ t+1, hơn SEU so với t-1". Trên SYN-VAR thắng 5/10 (giữ cạnh) và 3/10 (sinh lại). Trên gen_syn2 sinh lại cạnh còn thua 9,2 điểm, 0/10 seed. Trên mẫu Birth-Death thì hơn, 97,6 so với 91,9, nhưng đó là một đồ thị.
- **H13:** "SEU so với t-1, gọn, hơn bỏ SEU trên gen_syn2" (xem B12).

## Chưa đủ bằng chứng, không được trình bày như kết luận

- **Bản SEU nào của nhóm tốt nhất.** "SEU so với t-1" tốt hơn trên gen_syn2 sinh lại cạnh, "PPMI, bỏ t+1" tốt hơn trên mẫu Birth-Death. Trên 3 đồ thị 8.000 nút cả hai cùng chạm trần (B13), nên vẫn chưa phân định được.
- **BR không có tác dụng nói chung.** Chỉ mới thấy không giúp trên SYN (D1, D3). Chưa thử cạnh nhiễu trên Birth-Death, là bộ paper dùng. Trong các kết quả test hiện có, Birth-Death chạy với β = 0: BR bị tắt, không phải đã thử và thấy vô ích.
- **Eq. 14 kém trên Birth-Death của paper.** Mẫu của mình có 3/9 bước đổi 17-18% nhãn; bản gốc 100K khoảng 5% mỗi bước. Cả hai đều khác mô tả trong paper: 499 cụm thay vì 40-60, bậc trung bình 39 thay vì 100, gần như không có cạnh giữa các cụm.
  - Trên 3 đồ thị 8.000 nút sinh gần mô tả của paper (39 cụm, 20% cạnh giữa các cụm, khoảng 5% nút đổi nhãn mỗi bước), Eq. 14 đạt trung bình 90,4 và tìm đúng 59% nút đổi cụm (B13). Cùng hướng với mẫu nhỏ nhưng nhẹ hơn. Vẫn chưa phải bản 30K của paper.
- **Bỏ qua nút cô lập làm bản bỏ SEU tăng từ 95,8 lên 100.** Nhiều thứ cùng đổi khi gộp, chưa tách riêng.
- **Bỏ TSMF giúp trên gen_syn2.** Trung bình hơn 7,2 điểm nhưng dao động từ -2,6 đến +17,8 và chưa rõ vì sao.
- **Khớp paper trên các bộ thực và bộ 30K/100K.** Chưa chạy.
