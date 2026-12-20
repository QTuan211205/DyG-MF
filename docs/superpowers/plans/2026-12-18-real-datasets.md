# Thêm dataset thực tế

## Mục tiêu

Chạy DyG-MF trên mẫu của đồ thị thực mà paper dùng, để trả lời ba câu hỏi:

1. Cải tiến của nhóm ("PPMI, bỏ t+1", "SEU so với t-1") có còn hơn DyG-MF trên dữ liệu thật không.
2. Kết quả reproduce đặt cạnh số của paper thì ra sao (cùng mức điểm, cùng thứ tự giữa các bản; không kỳ vọng trùng số).
3. Các thành phần của DyG-MF (TSMF, BR, SEU) có ích hơn MF thường không.

**Không làm:** chọn nguồn dữ liệu, cách cắt, cách lấy nhãn, cách lấy mẫu hay tham số sau khi đã xem điểm mô hình. Kết quả ngược với paper thì báo đúng như vậy. Mọi kết quả là quan sát trên mẫu của **một** đồ thị, không phải kiểm định thống kê.

**Khi thiếu tài nguyên:** giảm seed mô hình từ 5 xuống 3 trước, vẫn giữ đủ 3 mẫu và 7 phương pháp. Không bỏ "bỏ SEU": nó là mốc đối chiếu của cả mục tiêu 1 và 3. Không bỏ "bỏ TSMF": nó rẻ (C3: ở 4.096 nút, 4,1 giây so với 15,0 giây của DyG-MF).

## Dataset

| | Nút | Cạnh | Snapshot | Paper NMI: DyG-MF / bỏ TSMF / bỏ BR / bỏ SEU |
|---|---|---|---|---|
| Wikipedia | 8.400 | 162.000 | 5 | 50,4 / 50,6 / 45,8 / 48,2 |
| Dublin | 11.000 | 415.900 | 5 | 56,1 / 56,4 / 52,1 / 54,8 |

Làm Wikipedia trước. Dublin chỉ làm khi Wikipedia xong và còn tài nguyên: khách bảo tàng hầu như chỉ đến một ngày, nên mỗi snapshot gần như toàn nút mới, vượt xa ngân sách μ = 16%.

arXiv (28K nút), Flickr, Youtube: không chạy. Code dùng ma trận đặc, không vừa RAM và giới hạn 12 giờ mỗi phiên của Kaggle.

## Thiết kế đã chốt

Mọi quy tắc dưới đây chốt trước khi chạy mô hình.

### Các cách lấy mẫu đã cân nhắc

| Phương án | Cách làm | Được | Mất | Trạng thái |
|---|---|---|---|---|
| **Không lấy mẫu (toàn đồ thị)** | Chạy trọn bộ 7–9K nút (như `wiki-Elec` 7.189 nút), 3 seed. | Không méo cấu trúc đồ thị, giữ nguyên toàn bộ cạnh giữa cụm và tỉ lệ nút động gốc; gần thiết lập paper nhất. | Ước ~24 giờ CPU (mỗi notebook 1 seed mất dưới 8 giờ) so với ~10–18 giờ cho 3 mẫu; tốn tài nguyên hơn khi chạy 5 seed × 7 phương pháp và khó lặp thêm cấu hình nhiễu ở Bước 6. | Không chọn (ghi để tham khảo) |
| **A. Cụm chọn ngẫu nhiên** | Chọn ngẫu nhiên các cụm Louvain đến khi đủ 3.500–4.500 nút (tương tự cách cắt mẫu Birth-Death 2.394 nút). | Giữ nguyên thành viên bên trong từng cụm; đơn giản, dễ tái lập. | Các cụm chọn ngẫu nhiên ít cạnh nối với nhau nên mất gần hết cạnh giữa các cụm → mẫu quá dễ (như mẫu Birth-Death 2.394 nút, nơi thành phần liên thông đạt NMI 100), không phân biệt được các phương pháp. | Loại |
| **A2. Cụm liền kề** | Bắt đầu từ 1 cụm ngẫu nhiên trong thành phần liên thông lớn nhất, tham lam thêm cụm có nhiều cạnh nối nhất sang phần đã chọn (chỉ xét cụm có ≥ 1 cạnh nối) tới 3.500–4.500 nút; chọn 3 mẫu với mốc ≥ 80% tỉ lệ cạnh giữa cụm và Jaccard ≤ 0,7. | Giữ trọn thành viên mỗi cụm (không cắt vụn nhãn), bảo toàn phần lớn cạnh giữa các cụm kề nhau để giữ độ khó gần đồ thị gốc; 3 mẫu × 5 seed × 7 phương pháp tốn ~10–18 giờ CPU (mỗi notebook ~1,5–4 giờ). | Chỉ là vùng cục bộ của một đồ thị; với đồ thị gốc ~7,2K nút (`wiki-Elec`), 3 mẫu ~4K nút dễ chồng lấp (không phải 3 đồ thị độc lập); cạnh nối ra ngoài vùng chọn bị cắt nên tỉ lệ cạnh giữa cụm vẫn có thể thấp hơn đồ thị gốc; không tạo được mẫu nếu thành phần lớn nhất quá nhỏ (như Dublin chỉ 410 nút). | **Đã chọn** |
| **B. Nút hoạt động nhiều nhất (bậc cao nhất)** | Chọn top-N nút có bậc hoặc số tương tác lớn nhất (như `load_flickr` và bước chạy thử 1.000 nút ở bản nháp đầu). | Đơn giản, đồ thị con dày đặc, tỉ lệ nút lặp lại qua các snapshot cao, ít nút cô lập. | Chỉ lấy lõi dày đặc (rich-club / core), bỏ vùng biên và cộng đồng nhỏ; phân bố bậc và độ khó phân cụm lệch xa đồ thị gốc. | Loại |
| **C. Cắt khoảng thời gian ngắn** | Chỉ lấy các cạnh/nút trong một cửa sổ thời gian con rồi chia thành 5 snapshot. | Giữ nguyên cấu trúc không gian nút trong khoảng thời gian đó mà không cắt ngang cộng đồng theo nút. | Bỏ phần còn lại của lịch sử đồ thị; nhãn phải tính lại trên đoạn cắt thay vì toàn bộ đồ thị như paper, khó đối chiếu xu hướng với paper. | Loại |
| **D. Lan kiểu cháy rừng (Forest Fire / Snowball)** | Xuất phát từ nút gốc rồi lan ngẫu nhiên theo cạnh cho tới đủ số nút. | Bảo toàn liên thông cục bộ và tỉ lệ cạnh trong/ngoài cụm quanh vùng lan. | Cắt vụn ranh giới nhiều cụm Louvain thành các mảnh nhỏ; nhiễu từ việc cắt cụm đủ lớn để che lấp chênh lệch 1–4 điểm NMI giữa các bản DyG-MF. | Loại |

**Nguồn Wikipedia, theo thứ tự ưu tiên:**
1. Wikipedia của JODIE (chỉnh sửa trang, hai phía, khoảng 9.227 nút và 157.474 lượt), vì khớp mô tả "mạng chỉnh sửa hai phía" và gần số trong Bảng 1.
2. wiki-Elec (bầu chọn admin, theo trích dẫn của paper).

Chuyển sang nguồn 2 chỉ khi nguồn 1, sau khi gộp cạnh lặp, có bậc trung bình trên đồ thị gộp dưới 10, hoặc trong seed 0–19 có ít hơn 3 mẫu hợp lệ (định nghĩa ở phần lấy mẫu). Mốc 80% và giới hạn Jaccard không làm đổi nguồn; chúng có bậc dự phòng riêng. Bảng 1 của paper từng sai số cạnh (`docs/author_question.md`), nên không đòi khớp đúng số.

**Làm sạch:** bỏ khuyên, gộp cạnh lặp, đối xứng hóa, không trọng số. Làm trước Louvain, trước `structure_stats` và trong từng snapshot.

**Nhãn:**
- Louvain (networkx, seed 0) trên đồ thị gộp mọi thời điểm của **toàn bộ** dataset. Dùng Louvain thay DYNMOGA vì DYNMOGA là p-code MATLAB và máy không có MATLAB; cả hai cùng tối đa modularity. Nhãn tĩnh, giống paper.
- Nếu có cụm trên 1.000 nút, tăng `resolution` theo bậc 1,0, 1,5, 2,0, 3,0. Đến 3,0 vẫn còn thì loại cụm đó khỏi việc lấy mẫu và ghi lại.

### Các cách lấy nhãn đã cân nhắc

| Phương án | Cách làm | Được | Mất | Trạng thái |
|---|---|---|---|---|
| **1. DYNMOGA trên đồ thị gộp (cách của paper)** | Gộp mọi snapshot thành 1 đồ thị tĩnh, chạy `DYNMOGA` (`matlab/Baselines/DYNMOGA/`) tối đa modularity để lấy nhãn vàng tĩnh. | Khớp trực tiếp quy trình lấy nhãn của paper (Appendix, Real-world Datasets), so sánh được NMI/NF1 sát Table 2 nhất. | Code `DYNMOGA` trong repo là p-code MATLAB mã hóa (`.p`), không có MATLAB trên máy và trên Kaggle nên không chạy được; thuật toán di truyền trên ma trận đặc chậm ở 7–11K nút; nhãn vẫn là nhãn tĩnh. | Không khả thi (thiếu MATLAB) |
| **2. Louvain trên đồ thị gộp toàn bộ + tăng `resolution` khi cần** | Chạy Louvain (`networkx`, seed 0) trên đồ thị gộp vô hướng, không trọng số của toàn bộ dataset; tăng `resolution` (1,0 → 1,5 → 2,0 → 3,0) nếu có cụm > 1.000 nút (còn vượt thì loại khỏi lấy mẫu). | Chạy nhanh và tái lập cố định bằng Python sẵn có; cùng mục tiêu tối đa modularity trên đồ thị gộp và giữ nhãn tĩnh giống paper; tính nhãn trên toàn đồ thị trước khi lấy mẫu A2 nên ranh giới cụm không phụ thuộc mẫu. | Phân hoạch khác DYNMOGA nên NMI/NF1 chỉ so nội bộ giữa các biến thể và xu hướng thứ tự, không so thẳng 1-1 với số Table 2 của paper; nhãn tĩnh nên không có nút đổi cụm để đo recall SEU; tăng `resolution` làm tăng số cụm `k` (kéo `r` và chi phí K-means tăng theo). | **Đã chọn** |
| **3. Chỉ đánh giá không cần nhãn (Modularity từng snapshot)** | Không dùng nhãn giả; chỉ đo chất lượng cụm trực tiếp trên mỗi snapshot bằng Modularity (`compute_modularity`). | Không phụ thuộc vào thuật toán sinh nhãn giả (tránh thiên lệch theo Louvain hay DYNMOGA); paper cũng dùng Modularity (Fig. 4). | Không có NMI/NF1 để đặt cạnh bảng ablation của paper (Table 2); Modularity có giới hạn phân giải (resolution limit) và không đo được độ ổn định gán nhãn qua thời gian. | **Dùng song song** (bổ sung, không thay thế) |
| **4. Tính nhãn riêng trên từng snapshot (nhãn động)** | Chạy Louvain độc lập trên từng snapshot rồi ghép mã cụm qua các bước. | Phản ánh cụm biến đổi theo thời gian và cho phép định nghĩa nút đổi cụm giữa các snapshot. | Khác hẳn cách tạo nhãn của paper (paper dùng nhãn tĩnh từ đồ thị gộp); nhạy với nhiễu từng lát cắt và phải đưa thêm quy tắc khớp nhãn cụm giữa `t−1` và `t`. | Loại |

**Snapshot:** 5 mốc thời gian chung cho mọi mẫu, là các phân vị 20%, 40%, 60%, 80% của timestamp trên danh sách cạnh của toàn đồ thị (tính cả cạnh lặp). Mỗi snapshot chứa các cạnh trong đoạn của nó, không cộng dồn, rồi gộp cạnh lặp. Lý do không cộng dồn: nếu cộng dồn, snapshot cuối chính là đồ thị dùng để lấy nhãn. Nút không có cạnh trong đoạn được gán nhãn -1 và không tính điểm, như code hiện tại.

**Lấy mẫu A2:**
- Cụm khởi đầu chọn ngẫu nhiên trong thành phần liên thông lớn nhất.
- Mỗi lần thêm cụm có nhiều cạnh nối nhất sang phần đã chọn (hòa thì lấy cụm nhỏ hơn, vẫn hòa thì theo thứ tự ngẫu nhiên của seed lấy mẫu; sửa ở bước 2 trước khi lấy mẫu thật: phá hòa bằng nhãn kéo mọi seed về cùng một vùng, test bắt được), chỉ xét cụm có ít nhất 1 cạnh nối.
- Dừng khi thêm cụm kế tiếp sẽ vượt 4.500 nút.
- **Mẫu hợp lệ** là mẫu có 3.500–4.500 nút. Mẫu dừng dưới 3.500 nút (vì hết cụm kề) là không hợp lệ.

**Chọn 3 mẫu,** trong các mẫu hợp lệ của seed lấy mẫu 0–19. Đi lần lượt từng bậc, dừng ở bậc đầu tiên đủ 3 mẫu, và ghi bậc đã dùng vào báo cáo:
1. **Bậc 1:** tỉ lệ cạnh nối hai cụm khác nhau ít nhất bằng 80% tỉ lệ trên toàn đồ thị, và Jaccard tập nút với mọi mẫu đã nhận không quá 0,7. Xét seed theo thứ tự, lấy 3 mẫu đạt đầu tiên.
2. **Bậc 2, bỏ giới hạn 0,7:** vẫn giữ mốc 80%. Chọn tham lam: mẫu đầu là mẫu đạt 80% có tỉ lệ cạnh giữa cụm cao nhất; mỗi mẫu tiếp theo là mẫu có Jaccard lớn nhất với các mẫu đã nhận nhỏ nhất. Không nhận mẫu có Jaccard bằng 1,0 với mẫu đã nhận (trùng hệt). Báo cáo là "các vùng chồng lấp của một đồ thị".
3. **Bậc 3, bỏ mốc 80%:** chọn tham lam như bậc 2 trên mọi mẫu hợp lệ, mẫu đầu là mẫu có tỉ lệ cạnh giữa cụm cao nhất. Vẫn chặn Jaccard bằng 1,0. Báo tỉ lệ cạnh giữa cụm thật của từng mẫu, và ghi rõ mẫu dễ hơn đồ thị đầy đủ.

Nếu có ít hơn 3 mẫu hợp lệ khác nhau, đã chuyển sang nguồn 2 mà vẫn thiếu, thì chạy với số mẫu có được và ghi lại; ngưỡng "cả 3 mẫu" trở thành "mọi mẫu có được".

**Số cụm và r:**
- k mỗi snapshot là số nhãn khác nhau trong các nút có cạnh ở snapshot đó.
- **Một r chung cho cả 3 mẫu:** r = max(32, lũy thừa 2 nhỏ nhất ≥ k lớn nhất trên mọi snapshot của 3 mẫu). Mức sàn 32 giống SYN.
- r phải nhỏ hơn số landmark ở mọi snapshot (tránh điểm rơi khi r bằng số landmark, xem plan `2026-12-17-close-gap-to-paper.md`, bước 1). Nếu không đạt thì dừng và báo, không tự chỉnh.

**Kiểm tra trước khi chạy mô hình, ghi vào `docs/findings.md`:**
- Số nút có cạnh trong từng snapshot.
- Tỉ lệ nút mới mỗi bước (có cạnh ở t, không có ở t-1). Vượt 16% thì ghi là giới hạn của SEU trên dữ liệu này; không đổi μ.
- Tỉ lệ cạnh giữa cụm, bậc trung bình, Jaccard giữa các mẫu.

**Tham số:** β = 20, α = 0,1, μ = 16%, BR `subset_c`, landmark 50%, 10 tập con, float32. Paper dùng 50 tập con cho đồ thị lớn; mẫu 4.000 nút không lớn, nên giữ 10 như bản 8K.

**Phương pháp:**
- DyG-MF, bỏ TSMF, bỏ BR, bỏ SEU, "PPMI, bỏ t+1", "SEU so với t-1", MF thường.
- Từ C của bản bỏ BR, đọc thêm cụm bằng K-means (`readout="kmeans"`), gần như không tốn thêm thời gian. Mục đích: tách số hạng BR khỏi cách đọc cụm hai phía (bài học D4/H12).

**Seed mô hình:** 0–4 cho mỗi mẫu. Không có bước chọn tham số trên dữ liệu thật.

**Chỉ số:** NMI, NF1, ARI theo nhãn; modularity (không cần nhãn); giây mỗi bước.

**Ngưỡng, chốt trước khi chạy.** Mỗi seed lấy NMI trung bình theo snapshot. "Thắng" nghĩa là hơn ít nhất 0,5 điểm NMI. Một so sánh **đạt** khi thắng ít nhất 4/5 seed trên **cả 3** mẫu. Luôn báo kèm trung bình ± độ lệch chuẩn.
- **Mục tiêu 1:** từng cải tiến so với DyG-MF.
- **Mục tiêu 3, BR và SEU:** DyG-MF so với bản bỏ thành phần đó; DyG-MF so với MF thường.
- **Mục tiêu 3, TSMF:** TSMF là phép xấp xỉ để tăng tốc, nên đạt khi NMI của DyG-MF kém bản bỏ TSMF không quá 1 điểm **và** giây mỗi bước thấp hơn. Theo C3, phần tốc độ nhiều khả năng không đạt trong code của nhóm.
- **Mục tiêu 2:** không có ngưỡng. Đặt bảng cạnh số paper, ghi rõ khác biệt về nhãn và lấy mẫu.

---

## Các bước

### Bước 1. Lấy dữ liệu

- [x] Tải Wikipedia theo thứ tự nguồn ở trên. Ghi số nút, số lượt (có lặp) và số cạnh duy nhất, cùng bậc trung bình sau khi gộp. Áp điều kiện chuyển nguồn.
- [x] Dublin: kiểm `ia-contacts_dublin` (SocioPatterns Infectious) có khớp không. Chưa xử lý tiếp.
- [x] Ghi nguồn, ngày tải, các số trên và hash vào `data/real/README.md`. File trên 100 MB không commit.

**Kết quả bước 1 (2026-12-18, `data/real/README.md`):** JODIE có bậc trung bình 3,96 (dưới 10), nên chuyển sang **wiki-Elec**: 7.189 nút, 106.835 cạnh duy nhất, bậc 29,7; bỏ 11 lượt có năm sai. Dublin khớp số của paper (số lượt tiếp xúc), nhưng mọi nút chỉ xuất hiện một ngày và thành phần lớn nhất có 410 nút: A2 không tạo được mẫu, SEU không có gì để theo dõi. Bước 6 bỏ Dublin.

### Bước 2. Nhãn và mẫu (chạy trên máy, đồ thị thưa)

- [x] Viết các hàm trong `reproduction/real_dataset.py`: đọc cạnh có thời gian; `clean`; `louvain_labels`; `time_cuts`; `sample_adjacent_communities`; `cut_snapshots`; `structure_stats`.
- [x] Test: cụm trong mẫu còn đủ thành viên; mẫu 3.500–4.500 nút; cụm khởi đầu nằm trong thành phần lớn nhất; snapshot đối xứng, không khuyên, không cạnh lặp; cùng seed cho cùng mẫu.
- [x] Chạy, chọn 3 mẫu, lưu danh sách nút, nhãn, mốc thời gian, r và các chỉ số kiểm tra vào `data/real/`. Ghi các chỉ số kiểm tra vào `docs/findings.md`, trước khi có điểm mô hình.

**Kết quả bước 2 (2026-12-18), dừng theo quy tắc:** 3 mẫu có Jaccard 0,98 (bậc 2, mỗi mẫu 6 cụm); snapshot đầu của mẫu chỉ 30–42 nút nên r = 32 không nhỏ hơn số landmark (15). Mọi cách cắt rời có 55–65% nút mới mỗi bước. Xem E3, E4 trong `docs/findings.md`. Chờ nhóm chọn hướng tiếp.

**Quyết định sau bước 2 (2026-12-18, nhóm duyệt, trước khi có điểm mô hình):**
- **Bỏ lấy mẫu, chạy toàn bộ wiki-Elec** (7.189 nút). Ba mẫu A2 gần như trùng nhau, và chi phí toàn đồ thị ngang ngân sách 3 mẫu.
- **Louvain resolution 1,0** (modularity chuẩn, như nhãn "modularity cao nhất" của paper), không giới hạn cỡ cụm: 36 cụm (4 cụm lớn 2.360, 1.960, 1.809, 930 nút), modularity 0,420, tỉ lệ cạnh giữa cụm 0,32. Giới hạn 1.000 nút chỉ phục vụ lấy mẫu nên bỏ theo.
- **Dữ liệu:** `data/real/wiki_elec_full/` (`scripts/prepare_real.py --full`). k mỗi snapshot 5, 7, 9, 19, 19; r = 32; ít nhất 1.038 landmark; 2.077–2.452 nút có cạnh; 57–64% nút mới mỗi bước.
- **Seed:** đo ở bước 3. Đủ ngân sách thì 5 seed, ngưỡng 4/5; nếu 3 seed thì ngưỡng 3/3. Mọi điều kiện "cả 3 mẫu" thành "một đồ thị".
- **Chẩn đoán thêm** (`scripts/run_real.py`): tỉ lệ nút mới được SEU chọn, NMI_new, NMI_seen, modularity, dòng bỏ BR đọc cụm bằng K-means.

### Bước 3. Chạy thử và ước tính

- [x] Chạy DyG-MF và MF thường, 1 seed, trên 1 mẫu: kiểm toàn bộ quy trình chạy được.
- [x] Đo giây mỗi bước, ước tính 3 mẫu × 7 phương pháp × 5 seed (khoảng 10–18 giờ CPU theo Birth-Death 8K).
- [x] Kiểm quota (`get_accelerator_quota`) và số notebook đang chạy. Mỗi notebook phải xong trước 12 giờ với dư 30%. Báo nhóm trước khi chạy đủ.

**Bước 3 (2026-12-18):** đo trên máy 2 snapshot đầu: DyG-MF 228 rồi 164 s/snapshot, bỏ SEU 195 rồi 221, bỏ TSMF 10 rồi 11, MF thường 0,5. Ước tính Kaggle (gấp 4): khoảng 26 giờ CPU cho 7 phương pháp × 5 seed, notebook dài nhất khoảng 6 giờ, dưới 8,4 giờ. Chốt 5 seed, ngưỡng 4/5. Dự đoán ghi trước: bỏ TSMF nhanh hơn DyG-MF khoảng 20 lần, nên tiêu chí "TSMF nhanh hơn" không đạt trong code của nhóm. Chạy thử quy trình trên máy với MF thường seed 0: NMI 3–15 mỗi snapshot (chỉ để kiểm quy trình, không chỉnh gì theo số này).

**Đã chạy xong trên Kaggle (2026-12-18, 20–40 phút mỗi notebook):** `dyg-mf-wiki-data` (code `bb050e2` + file mới, 9 hash khớp, 56 test qua), `dyg-mf-wiki-r1` (DyG-MF, bỏ TSMF, MF thường), `r2` (bỏ SEU), `r3` (bỏ BR + đọc cụm K-means), `r4` (PPMI bỏ t+1), `r5` (SEU so với t-1); mỗi notebook seed 0–4, private, CPU.

### Bước 4. Chạy trên Kaggle

- [x] Viết `scripts/run_real.py` theo mẫu `scripts/run_birthdeath_8k.py`: tham số cố định trong file, in điểm sau mỗi snapshot, lưu modularity.
- [x] Notebook private, chỉ CPU, tách theo phương pháp (mỗi notebook khoảng 1,5–4 giờ); kiểm hash code trước khi chạy.
- [x] Tải CSV vào `results/real/`. Ghi `results/runs.csv`: modularity không có cột riêng, nên ghi vào cột Note, còn số đầy đủ để trong `results/real/*.csv`. Cập nhật `docs/findings.md`, `docs/versions.md`.

**Kết quả bước 4 (2026-12-18):** đã tải về `results/real/wiki_elec_full/`, ghi `runs.csv` (`buoc5-real-wiki-elec`), `docs/findings.md` E5–E6, `docs/versions.md`. Nhãn Louvain gộp có modularity gần 0 trong 3/5 snapshot, nên NMI không so được với paper; mục tiêu 1 không đạt; MF thường tốt nhất. Các bước 5–6 chờ quyết định về cách lấy nhãn.

### Bước 5. Báo cáo

Cả 3 bảng đều có NMI, NF1 và modularity.

- [ ] Bảng 1: DyG-MF và ba bản bỏ thành phần, đặt cạnh số paper (mục tiêu 2).
- [ ] Bảng 2: hai cải tiến so với DyG-MF, số seed thắng trên từng mẫu (mục tiêu 1).
- [ ] Bảng 3: DyG-MF so với MF thường và các bản bỏ thành phần, cả điểm lẫn thời gian; thêm dòng bỏ BR đọc cụm bằng K-means (mục tiêu 3).
- [ ] Ghi rõ giới hạn: mẫu khoảng 4.000 nút, nhãn Louvain, các vùng của một đồ thị, Jaccard giữa các mẫu, tỉ lệ cạnh giữa cụm, tỉ lệ nút mới mỗi bước.

### Bước 6. Tùy thời gian

- [ ] ~~Dublin, cùng quy trình.~~ Bỏ: xem kết quả bước 1.
- [ ] Thêm 5–30% cạnh nhiễu trên mẫu Wikipedia để kiểm BR (paper thử nhiễu trên Birth-Death 30K và Dublin). Chỉ thêm cạnh giữa các nút **đang có cạnh** ở snapshot đó; không dùng thẳng `add_noise_edges`, vì hàm đó nối cả nút cô lập.
