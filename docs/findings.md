# Những điều đã xác nhận qua thực nghiệm

Cập nhật: 2026-12-20, nhánh `merge-tuan`. Số là NMI (0-100), trung bình theo seed. Khi sửa code hoặc chạy lại, số trong CSV là chuẩn, không phải file này.

**Nguồn**
- **[K]** Chạy trên Kaggle, seed test 0-4, hai lần chạy cho điểm giống hệt nhau: `results/*.csv`.
- **[H]** Kiểm chứng giả thuyết, seed 200-209, ngưỡng chốt trước khi chạy: `results/hypotheses/`. Chạy bằng bản trước khi gộp (BR trên toàn bộ C).
- **[X]** Chạy chéo code của Tuan (`47a0e78`) và code của mình trước khi gộp (`6b772d3`) trên cùng đồ thị, 5 seed: `results/cross_run/`.
- **[N]** Thử cạnh nhiễu trên Kaggle, seed 300-309, r = 32, β = 20, BR trên C của từng tập con: `results/noise.csv`.
- **[I]** Kiểm chứng các cải tiến của nhóm trên Kaggle, cùng cấu hình với [N], ngưỡng chốt trước khi chạy (thắng ít nhất 9/10 seed): `results/improve_syn.csv` (seed 300-309), `results/improve_readout.csv` (seed 310-319), `results/improve_birthdeath.csv` (một đồ thị, 3 seed khởi tạo, chỉ là quan sát).
- **[B8K]** Ba đồ thị Birth-Death 8.000 nút sinh bằng `bench_birthdeath` (bộ sinh của Greene và cộng sự, không phải của tác giả DyG-MF; xem [B8K-nguồn]) (seed sinh 1, 2, 3; 39 cụm, 20% cạnh ra ngoài cụm), chạy trên Kaggle, 1 seed mô hình, tham số chốt trước khi xem điểm: `results/birthdeath_8k/` (đồ thị 1 ở thư mục gốc, đồ thị 2, 3 ở `seed2/`, `seed3/`).
- **[B8K-nguồn]** `data/birthdeath_100k/bench_birthdeath` là bản build Linux (GCC 8.2.1) của bộ sinh đồ thị động của Derek Greene: "Dynamic Benchmark Network Generator - Non-Overlapping Version", gói `gen-dynamic-20161220.tgz` tải từ http://mlg.ucd.ie/dynamic/ (GPL v2), viết dựa trên bộ sinh LFR của Lancichinetti và Fortunato. Trích dẫn: D. Greene, D. Doyle, P. Cunningham, "Tracking the evolution of communities in dynamic social networks", ASONAM 2010. Kiểm chứng 2026-12-20: 110/111 chuỗi văn bản dài trong file chạy có nguyên văn trong `src/` của gói (chuỗi còn lại thuộc thư viện C++), có `bench_birthdeath.cpp` và lớp `BirthDeathGenerator`. Tác giả DyG-MF chỉ để sẵn file chạy trong repo của họ. Paper gọi bộ này là "Green datasets [13]" nhưng [13] là Folino và Pizzuti (DYNMOGA), không phải Greene. Cờ của đồ thị 8K theo Appendix C của paper (bậc trung bình 100, tối đa 200, 40-60 cụm, hệ số trộn 0,2, 10 snapshot, mỗi bước 5% cụm sinh/mất), thu nhỏ còn 8.000 nút. Bộ 100K của tác giả thì khác mô tả đó: file `.stats` cho thấy cụm 200 nút (khoảng 500 cụm) và hệ số trộn topo bằng 0.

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

**D5. Đổi β từ 0,1 (SYN) và 0 (Birth-Death, BR tắt) sang β = 20 với BR `subset_c` gần như không đổi NMI.** [K] Chạy lại exp1-3 trên seed 0-4 ngày 2026-12-20 (`buoc7-config-hien-tai`, notebook `dyg-mf-rerun-config`, code `bb050e2`, 197 phút trên Kaggle CPU 4 nhân). 84/84 dòng trong `runs.csv` có cùng `Data_hash` với `v4-merge`. DyG-MF: SYN-FIX 90,61 → 90,61, SYN-VAR 76,78 → 76,74, Birth-Death 71,85 → 71,86, SYN-VAR sinh lại 65,77 → 65,92. Chênh lớn nhất trong mọi phương pháp là 0,69 điểm, đều trên gen_syn2 (vốn đã dùng β = 20, chỉ đổi BR `subset` → `subset_c`), nhỏ hơn độ lệch chuẩn giữa seed ở đó (3,9-4,7). Bật BR trên mẫu Birth-Death 2.394 nút không thay đổi gì (71,85 → 71,86). Giới hạn: một lần chạy; mẫu Birth-Death không có cạnh giữa các cụm nên không thử được BR ở nơi paper nói nó có ích; không nói được gì về Birth-Death 30K hay Dublin. Bảng "Known result" trong AGENTS.md giờ lấy từ lần chạy này.

## E. Dữ liệu thực

**E1. Dublin trong paper không có nút nào lặp lại qua các ngày.** Bản `ia-contacts_dublin` khớp đúng số của paper (10.972 nút, 415.912 lượt tiếp xúc), nhưng 100% nút chỉ xuất hiện trong một trong 69 ngày, và đồ thị gộp có 304 thành phần, lớn nhất 410 nút. Vậy "415.900 cạnh" trong Bảng 1 là số lượt tiếp xúc (44.517 cạnh duy nhất). Chia thành 5 snapshot thì gần như không nút nào xuất hiện ở hai snapshot, nên paper không thể đang đo việc theo dõi nút qua thời gian trên bộ này; chưa rõ paper chia snapshot thế nào. Số: `data/real/README.md`.

**E2. Wikipedia: nguồn theo mô tả của paper (JODIE) quá thưa, dùng wiki-Elec theo quy tắc đã chốt.** JODIE: 9.227 nút, 18.257 cạnh duy nhất, bậc trung bình 3,96. wiki-Elec: 7.189 nút, 106.835 cạnh, bậc 29,7. Không bộ nào khớp 8.400 nút / 162.000 cạnh của paper.

**E3. Trên wiki-Elec, mỗi snapshot có 55–65% nút mới, nên SEU với μ = 16% không thể cập nhật hết các nút mới.** Kiểm tra cấu trúc, chưa chạy mô hình nào (`scripts/prepare_real.py`, `data/real/wiki_elec/summary.json`). Cắt 5 đoạn rời theo phân vị thời gian: toàn đồ thị có 2.077–2.452 nút có cạnh mỗi snapshot, tỉ lệ nút mới 57–64% mỗi bước. Nút mới không được chọn giữ khởi tạo ngẫu nhiên (`dygmf.py`), nên dự kiến trước: DyG-MF và hai cải tiến (cùng μ = 16%) kém bản bỏ SEU trên bộ này vì giới hạn ngân sách, không vì cách chấm điểm Eq. 14.

**E4. Cách lấy mẫu A2 không cho 3 mẫu độc lập trên wiki-Elec.** Louvain (resolution 2,0) cho 53 cụm, 8 cụm lớn 618–999 nút, và các cụm gắn với giai đoạn thời gian (năm hoạt động trung vị 2005–2007). 20 seed lấy mẫu chỉ ra hai vùng gần như trùng nhau; 3 mẫu chọn được có Jaccard 0,98 (bậc 2), mỗi mẫu chỉ 6 cụm. Với mốc thời gian chung, snapshot đầu của mẫu chỉ có 30–42 nút, nên r = 32 không nhỏ hơn số landmark (15): quy tắc dừng đã chốt bị kích hoạt.

**E5. Trên wiki-Elec, nhãn Louvain tính trên đồ thị gộp không mô tả được cấu trúc trong từng snapshot, nên NMI ở đây không đánh giá được phương pháp nào.** Kiểm tra sau khi chạy, không dùng điểm mô hình. Modularity của chính các nhãn này trong từng snapshot là 0,002 / 0,153 / 0,015 / 0,165 / −0,001: ở snapshot 0, 2, 4 nhãn gần như ngẫu nhiên so với cạnh. Louvain chạy riêng trên từng snapshot đạt Q 0,27–0,35 nhưng chỉ khớp nhãn ở NMI 3,6 / 13,2 / 7,1 / 24,0 / 8,8 (trung bình 11,3). Lý do có thể: các cụm của đồ thị gộp gắn với giai đoạn thời gian (E4), mà mỗi snapshot chỉ nằm trong một giai đoạn. Hệ quả: không so được với 50,4 NMI của paper; modularity (không phụ thuộc nhãn) là thước đo đáng tin hơn trên bộ này.

**E6. Kết quả 7 phương pháp × seed 0–4 trên toàn bộ wiki-Elec** (`results/real/wiki_elec_full/`, `runs.csv` version `buoc5-real-wiki-elec`, Kaggle). NMI và modularity trung bình 5 snapshot:

| Phương pháp | NMI | Modularity | Giây/snapshot (sau t0) |
|---|---|---|---|
| MF thường | 8,4 | **0,208** | 1,4 |
| Bỏ SEU | 7,8 | 0,199 | 101 |
| Bỏ BR, đọc cụm K-means | 7,4 | 0,085 | 49 |
| PPMI bỏ t+1 (nhóm) | 5,0 | 0,073 | 44 |
| Bỏ TSMF | 5,0 | 0,100 | 34 |
| DyG-MF | 4,4 | 0,101 | 57 |
| Bỏ BR | 4,4 | 0,101 | 49 |
| SEU so với t-1 (nhóm) | 3,9 | 0,070 | 50 |

- **Dự đoán E3 đúng.** Mọi bản có SEU kém bản bỏ SEU ở cả 5 seed. Ở t0 (chưa có SEU) mọi phương pháp có Q khoảng 0,3; sau đó bản có SEU tụt xuống 0,01–0,09 còn bản bỏ SEU giữ 0,12–0,23. Chỉ 11% nút mới được DyG-MF chọn cập nhật; "PPMI bỏ t+1" chọn 6%, "SEU so với t-1" gần 1% (nút mới không có tâm cụm ở t-1 để so). NMI_new: DyG-MF 3,3, bỏ SEU 11,5.
- **Mục tiêu 1 (cải tiến hơn DyG-MF) không đạt.** "PPMI bỏ t+1" hơn ≥ 0,5 NMI ở 3/5 seed (ngưỡng 4/5), modularity thấp hơn (0,073 so với 0,101). "SEU so với t-1" kém hơn DyG-MF.
- **TSMF không đạt tiêu chí:** bản bỏ TSMF nhanh hơn (34 so với 57 giây/snapshot) và NMI cao hơn 0,6. Dự đoán trước "bỏ TSMF nhanh hơn 20 lần" đúng chiều nhưng sai độ lớn: trên Kaggle chỉ 1,7 lần (đo trên máy: 20 lần).
- **BR:** bỏ BR gần như trùng DyG-MF (−0,02 NMI, cùng Q). Đọc cụm bằng K-means tăng NMI 3 điểm ở 5/5 seed nhưng giảm modularity; với nhãn kém tin cậy (E5), không kết luận.
- **MF thường tốt nhất về cả NMI lẫn modularity** và nhanh hơn DyG-MF khoảng 40 lần. Trên bộ này không thấy lợi ích của thành phần nào của DyG-MF so với MF thường.
- Giới hạn: một đồ thị, nhãn thay thế không đáng tin (E5), 5 seed chỉ đổi khởi tạo.
- Thời gian thực trên Kaggle ngắn hơn ước tính nhiều (20–40 phút mỗi notebook so với 5–6 giờ ước tính): hệ số "Kaggle chậm 4 lần so với máy" không đúng với lần chạy này, Kaggle nhanh hơn máy khoảng 3 lần.

**E7. NMI thấp trên wiki-Elec do dữ liệu và nhãn, không do DyG-MF; bộ Wikipedia của paper nhiều khả năng là JODIE.** Chẩn đoán không chạy DyG-MF, chỉ dùng nhãn, Louvain riêng từng snapshot (làm trần cấu trúc) và MF thường, seed 0 (`scripts/diagnose_real_nmi.py`, Kaggle `dyg-mf-diagnose-nmi` v3, kết quả ở `results/real/diagnose_nmi/`). NMI trung bình 5 snapshot:

| | Q của nhãn vàng trong snapshot | NMI Louvain từng snapshot | NMI MF thường |
|---|---|---|---|
| wiki-Elec, cắt rời (đang dùng) | 0,07 | 10,8 | 8,4 |
| wiki-Elec, cộng dồn | 0,28 | 44,6 | 28,9 |
| JODIE, cắt rời | 0,66 | 48,7 | 36,5 |
| JODIE, cộng dồn | 0,64 | 67,0 | 41,9 |

- **Không do mô hình.** Ở t0 (chưa có SEU) mọi bản đều có NMI 3,1. Ngay cả Louvain chạy trên từng snapshot cũng chỉ khớp nhãn ở mức 10,8, và mọi phương pháp ở E6 (3,9–8,4) đều nằm sát trần này.
- **wiki-Elec: nhãn tĩnh gắn với giai đoạn thời gian.** Trong mỗi snapshot rời, một cụm chiếm 41–87% số nút hoạt động (số cụm hiệu dụng 1,7–3,8, dù k truyền vào là 5–19), và Q của nhãn bằng khoảng 0 ở snapshot 0, 2, 4. Cắt cộng dồn nâng trần lên 44,6, nhưng paper không nói cách cắt snapshot.
- **JODIE khớp mô tả của paper hơn.** Paper (Appendix C) mô tả "mạng chỉnh sửa hai phía user–trang", đúng là JODIE. Bảng 1 đếm theo lượt tương tác: Dublin khớp đúng 415.912 lượt, và JODIE có 157.474 lượt ≈ 162.000. Số nút: JODIE 9.227, paper 8.400. Quy tắc đổi nguồn ở bước 1 lại tính bậc trên cạnh duy nhất, nên đã loại JODIE. Trên JODIE, nhãn không gắn với thời gian (mỗi cụm lớn giữ cùng tỉ lệ qua 5 snapshot), Q của nhãn là 0,66, mỗi bước có 30–47% nút mới. MF thường đạt 36,5, nằm trong khoảng baseline của paper (28,6–44,6); trần Louvain 48,7, gần với 50,4 của DyG-MF trong paper.
- **Bản thân nhãn vàng phụ thuộc thuật toán.** Trên đồ thị gộp, Louvain với seed khác chỉ khớp nhãn ở 61–71 (wiki-Elec) và 72–78 (JODIE); label propagation 63 và 58; greedy modularity 48 và 48. Nhãn DYNMOGA của paper cũng sẽ có sai khác cỡ này so với nhãn Louvain.
- Cách chuẩn hóa NMI chỉ đổi vài điểm (wiki-Elec, MF thường, cắt rời: 6,6 với max, 11,9 với min), không giải thích được khoảng cách 40 điểm.
- Giới hạn: chưa chạy DyG-MF trên JODIE. "Wikipedia của paper = JODIE" mới là suy luận, chưa được tác giả xác nhận. Đổi sang JODIE là quyết định sau khi đã thấy điểm wiki-Elec, nên phải ghi rõ như vậy.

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
