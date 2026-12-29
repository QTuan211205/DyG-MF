# Ghi chú khi đọc số trên slide

Những lưu ý đã bỏ khỏi slide cho gọn. Người trình bày đọc trước để trả lời câu hỏi; số lấy từ CSV ở `results/`, xem thêm `docs/findings.md`.

## Câu dẫn (lead) đã chuyển từ các slide

- **Slide `1` (Introduction):** **Dynamic Graph Clustering** (phân cụm đồ thị động) nhằm phát hiện và theo dõi các community thay đổi theo thời gian.
- **Slide `2` (Input – Dữ liệu đầu vào):** **Chuỗi graph snapshot**: mỗi snapshot gồm tập nút, tập cạnh và trọng số cạnh.
- **Slide `3` (Output – Kết quả đầu ra):** **Đầu ra** là nhãn cụm của từng nút tại mỗi snapshot, đọc từ embedding (ví dụ minh họa 6 nút).
- **Slide `4` (Dataset):** **11 dataset:** 6 đồ thị tổng hợp và 5 đồ thị thực (Table 1).
- **Slide `5A` (Related Works: hướng phân rã ma trận):** **Phân rã ma trận** tại mỗi snapshot, kèm một cách làm mượt theo thời gian (§2, Appendix D)
- **Slide `5B` (Related Works: so sánh theo pipeline):** **Nhánh phân rã ma trận** dẫn tới DyG-MF, so theo cùng 5 bước.
- **Slide `5C` (Related Works: định vị DyG-MF):** **DyG-MF** ghép ba ý tưởng có trước (chia khối, nút động, ba snapshot) và thêm bước lọc nhiễu BR.
- **Slide `6A` (Model: pipeline của DyG-MF):** **Pipeline** gồm 5 bước (a)–(e): TSMF ở (a)–(c), BR ở (d), SEU ở (e). Vẽ lại theo Figure 2.
- **Slide `6B` (Model: ba thành phần):** **Mỗi thành phần** ứng với một hạn chế của phân rã ma trận (§4)
- **Slide `7A` (Thực nghiệm: baseline và thiết lập):** **So sánh với 14 baseline**, mỗi số là trung bình 5 lần chạy với seed khác nhau (§5).
- **Slide `7B` (Thực nghiệm: kết quả chính (NMI)):** **DyG-MF** có NMI cao nhất trên cả 5 đồ thị thực (Table 2).
- **Slide `7C` (Thực nghiệm: chất lượng cụm):** **Modularity và Density** của DyG-MF có trung vị cao nhất trên Flickr và Youtube (Figure 4).
- **Slide `7D` (Thực nghiệm: độ bền với nhiễu):** **DyG-MF** giảm NMI ít hơn DYNMOGA và bản bỏ BR khi thêm 5–30% cạnh nhiễu (Figure 6).
- **Slide `7E` (Thực nghiệm: scalability):** **DyG-MF** có thời gian chạy thấp nhất khi tăng số snapshot và số nút (Figure 5, Table 3).
- **Slide `7F` (Thực nghiệm: ablation):** **Bỏ BR hoặc SEU** làm giảm NMI; bỏ TSMF giữ NMI nhưng tăng thời gian chạy (Table 2, 3).
- **Slide `8A` (Reproduce: SYN & mẫu Birth-Death):** **DyG-MF (nhóm, μ = 16%)** mất NMI dần qua các snapshot và thấp hơn DyG-MF (paper); tăng μ lên 20% cải thiện rõ trên SYN.
- **Slide `8B` (Reproduce: so sánh TSMF với MF thường):** **TSMF (nhóm)** giữ NMI gần toàn ma trận trên đồ thị tổng hợp, nhưng chậm hơn MF thường ở mọi cỡ đã đo (N ≤ 11000; tách pha ở 8D–8E).
- **Slide `8C` (Reproduce: ablation SEU & chẩn đoán Eq. 14):** **PMI, bỏ t+1 (nhóm)** nâng Birth-Death mẫu từ 72,2 lên 97,6, nhưng chưa bản SEU nào hơn w/o SEU (nhóm) một cách ổn định.
- **Slide `8D` (Reproduce: tốc độ phân rã TSMF (2K–16K) & đánh đổi NMI):** **Giảm landmark xuống 5%** giúp phân rã nhanh 2,5–2,7× (tới 4,4× so với MF thường thưa), nhưng K-means và PMI chi phối chi phí tổng.
- **Slide `8E` (Reproduce: giới hạn bộ nhớ & chi phí ở quy mô 30K–100K nút):** **Ma trận đặc** tràn bộ nhớ cả 9/9 phép thử từ 30K nút (giới hạn 30 GB); bản thưa chạy được nhưng r=1000 tốn ~43 phút/snapshot.
- **Slide `09` (Kết luận & đối chiếu với paper):** **Tái lập của nhóm** khớp paper ở phần phân rã (TSMF), nhưng chưa thấy lợi ích của SEU và BR như paper báo cáo.

## Slide `8a`: Tái lập chính (SYN & mẫu Birth-Death)

- **Cách sinh cạnh:** giữ cạnh của nút không đổi cụm cho NMI cao hơn sinh lại mọi cạnh: SYN-FIX 90,6 vs 68,5, SYN-VAR 76,7 vs 65,9 (seeds 0–4). H1 (μ=20%, seeds 200–209) cùng chiều ở 10/10 seed. Paper không ghi dùng cách nào.
- **Mẫu Birth-Death (\*, †):** không có cạnh nối hai cụm nên chỉ cần thành phần liên thông đã đạt 100\*; không so 1-1 với bản 30K của paper†.
- **Birth-Death 8K:** đồ thị sinh bằng bộ sinh của Derek Greene và cộng sự (ASONAM 2010), 1 seed mô hình mỗi đồ thị; khác cấu hình các dòng trên nên chỉ là quan sát.

## Slide `8b`: So sánh TSMF với MF thường

- TSMF (nhóm) lệch phân rã toàn ma trận tối đa 1,7 điểm trên 5 bộ tổng hợp; trên Dublin 11K (3 seed MF thường, 2 seed ở 30% nhiễu), MF thường hơn TSMF (nhóm) 1,6–4,2 điểm. Mặc định s=1 (SYN, Dublin), s=10 (Birth-Death, Dublin 11K). Chia s=8 đổi NMI ≤ 0,1 điểm nhưng chậm gấp 4,7 lần ở N=2048 vì chạy tuần tự.
- **Thời gian mỗi snapshot theo tỉ lệ landmark (N = 4096, trung vị):** 5% landmark 3,0 s · Toàn ma trận 4,1 s · 10% landmark 5,1 s · 25% landmark 11,5 s · 50% (paper) 15,0 s.

## Slide `8c`: Ablation SEU & chẩn đoán Eq. 14

1. Số hạng t+1 của Eq. 14 chấm nút sắp đổi ở t+1 cao ngang nút vừa đổi ở t, nên μ=16% không đủ: SYN-FIX cần 18,75%, SYN-VAR cần 25%. Bỏ t+1 thì recall trên SYN giữ cạnh đạt 100%.
2. `dyesP.m` dòng 7: trọng số có tổng 1,36/3 ≠ 1, kéo điểm theo bậc nút (r = 0,78–0,86); recall SYN-FIX 65,7% so với 91,4% của Eq. 14 (seeds 100–102).
3. Khởi tạo gọn (nhóm) tăng SYN-VAR 2,1 điểm nhưng giảm Birth-Death mẫu 0,7–7,7 điểm.
4. Dublin 11K (30% nhiễu): DyG-MF (nhóm) 50,3 (2 seed), PMI, bỏ t+1 (nhóm) 51,8 (1 seed), w/o SEU (nhóm) 69,9 (2 seed). Mỗi bước có 1247–1571 nút mới, nhưng μ=16% chỉ cập nhật 895–936 nút, 11–18% trong số đó là nút mới.

## Slide `8d`: Tốc độ phân rã TSMF (2K–16K) & đánh đổi NMI

- **Ghi chú cột MF (r):** MF thường thưa; đặc 8K r=64: 2,75 s (r=256: 7,92 s); k=39: 2,18–2,57 s. Chẩn đoán giải trị riêng chính xác O(n³): nhanh hơn 4,1–25,8× (8K, 1 vòng: 68,21 so với 2,64 s).
- **Đọc đúng kết quả:** `|U_t| = 0,50` (tỉ lệ paper) không nhanh hơn `w/o TSMF` (nhóm, 1,00–1,31×). Ở `|U_t| = 0,05` (nhóm), pha phân rã nhanh hơn 2,5–2,7× (4,35× so với MF thưa ở 16K) và giữ NMI 99,9% (tắt SEU), nhưng tổng bước vẫn chậm 16–20× do K-means.

## Slide cũ: Kiểm chứng BR & cách đọc cụm khi có nhiễu (đã bỏ khỏi deck)

- **Tổng quát:** Tắt số hạng BR gần như không đổi NMI ở β = 20 (`|Δ BR| ≤ 0,06` điểm trên SYN-VAR, Birth-Death 8K và Dublin 11K ở 0–30% nhiễu); trên SYN và Dublin 11K, cách đọc cụm hai phía tạo khác biệt lớn hơn số hạng BR.
- **Birth-Death 8K (0% và 30% cạnh nhiễu):** 3 đồ thị 8000 nút sinh bằng bộ sinh của **Derek Greene và cộng sự (ASONAM 2010, `gen-dynamic-20161220`)**, hệ số trộn 0,2, r=64, β=20, μ=16%, 1 seed mô hình mỗi đồ thị (quan sát, không phải kiểm định thống kê). Trung bình 10 snapshot: `PMI, bỏ t+1 (nhóm) 0%` = 100,0; `MF thường 30%` = 99,9; `w/o SEU (nhóm) 30%` = 99,9; `DyG-MF (nhóm) 0%` = 90,4 (recall 59,3%); `DyG-MF (nhóm) 30%` = 90,2 (recall 55,5%); `w/o BR (nhóm) 30%` = 90,2.

| Kịch bản | Đủ BR | w/o BR | w/o BR + K-means | Δ BR |
|---|---:|---:|---:|---:|
| SYN-VAR, 30% (DyG-MF nhóm) | 74,2 | 74,2 | 72,3 | +0,01 |
| SYN-VAR, 30% (w/o SEU nhóm) | 97,7 | 97,7 | 96,9 | +0,06 |
| SYN-VAR sạch (DyG-MF nhóm) | 76,7 | 76,8 | 77,4 | −0,04 |
| Birth-Death 8K, 30% (DyG-MF nhóm) | 90,2 | 90,2 | 90,2 | 0,00 |
| Birth-Death 8K, 30% (w/o SEU nhóm) | 99,9 | 99,9 | — | 0,00 |
| Dublin 11K, 30% (DyG-MF nhóm) | 50,3 | 50,3 | 46,8 | −0,05 |
| Dublin 11K, 30% (w/o SEU nhóm) | 69,9 | 70,0 | — | −0,03 |

- Δ BR ≈ 0 cho thấy BR gần như không hoạt động ở đây, không phải bằng chứng BR vô ích.
- Không trích H12 làm bằng chứng cho `β·Tr(FᵀLF)`.
- Chưa thử Birth-Death 30K, và Dublin 11K mới chạy với nhãn Louvain, không phải nhãn của paper.
- **Tách vai trò BR và cách đọc cụm:** Δ BR = Đủ BR − w/o BR. Trên SYN-FIX, SYN-VAR với 20–30% nhiễu (seeds 310–319), khi đã tắt BR, đổi từ đọc hai phía sang K-means mất 0,3–2,8 điểm: chênh lệch đạt được nhờ cách đọc cụm, không phải nhờ số hạng BR.
- **Vì sao Δ BR gần 0?** Ở β=20, gradient BR chỉ bằng 0,4–1,3% số hạng dữ liệu trong cài đặt của nhóm. Tăng β thì NMI thường giảm: SYN-VAR 30% nhiễu, w/o SEU đạt 98,6 / 98,5 / 94,9 ở β = 20 / 200 / 20000.

## Slide cũ: Dublin toàn bộ 11K nút, có 30% cạnh nhiễu (đã bỏ khỏi deck)

- Bản sạch quá dễ: chỉ đọc thành phần liên thông đã đạt 97,6, nên chỉ cột 30% nhiễu dùng để so phương pháp.
- DyG-MF sạch đạt 56,9, gần 56,1 của paper, nhưng nhãn khác nên chỉ là trùng số.
- **Thiết lập:** 10972 nút, 69 ngày; mỗi ngày cắt 5 cửa sổ chồng lấn, snapshot t gộp cửa sổ t của mọi ngày (5166–5846 nút có cạnh, 22–27% nút mới mỗi bước). Nhãn Louvain trên đồ thị gộp (318 cụm), r=256, β=20, μ=16%, s=10; 1 đồ thị, 1 seed nhiễu; 3 seed (MF thường), 2 seed (cặp BR và SEU), 1 seed (các dòng còn lại).
- **Độ phủ nút mới:** đường w/o BR (nhóm) gần trùng DyG-MF (nhóm) (chênh ≤ 0,22 điểm mỗi snapshot). Mỗi bước có 1247–1571 nút mới, nhưng μ=16% chỉ cập nhật 895–936 nút, trong đó 11–18% là nút mới.

| Trung bình 5 snapshot | 30% nhiễu: NMI | Q | 0% nhiễu: NMI |
|---|---|---|---|
| Louvain từng snapshot (mốc) | 81,6 | 0,762 | 97,7 |
| Thành phần liên thông (mốc) | 0,2 | 0,000 | 97,6 |
| MF thường (3 seed) | 71,5 | 0,619 | 86,5 |
| w/o SEU (nhóm) (30%: 2 seed · 0%: 1 seed) | 69,9 | 0,626 | 82,3 |
| w/o SEU, w/o BR (nhóm) (30%: 2 seed · 0%: 1 seed) | 70,0 | 0,628 | 83,2 |
| w/o TSMF (nhóm) (1 seed) | 53,3 | 0,369 | 59,9 |
| PMI, bỏ t+1 (nhóm) (1 seed) | 51,8 | 0,347 | 65,7 |
| w/o BR (nhóm) (2 seed) | 50,3 | 0,337 | 57,1 |
| w/o BR + K-means (nhóm) (2 seed) | 46,8 | 0,360 | 51,3 |
| DyG-MF (nhóm) (30%: 2 seed · 0%: 1 seed) | 50,3 | 0,336 | 56,9 |

- **Ghi chú Δ BR ở 30% nhiễu (trung bình 2 seed):** −0,05 (DyG-MF (nhóm) − w/o BR; hai seed: −0,07 và −0,03), −0,03 (cặp w/o SEU; hai seed: +0,04 và −0,10), dưới ngưỡng 0,5 đặt trước. Chênh tối đa giữa các seed ≤ 0,63 điểm. Q: modularity.

## Slide cũ `8e`: Dữ liệu thực, Dublin (đã bỏ khỏi deck)

Lead cũ: trên Dublin Top 5 ngày, PPMI, bỏ t+1 (nhóm) hơn DyG-MF, BR chưa cho lợi ích, và w/o SEU đạt NMI cao nhất; trên Dublin 11K, MF thường cao nhất. Nguồn: `results/real/dublin_days/` (`buoc8`, E8–E9), `results/real/dublin_full/` (`buoc10`, E11).

**Ba giả thuyết trên Dublin Top 5 ngày (H-D1 đến H-D3):**
- **H-D1 đạt 5/5 ngày:** `PPMI, bỏ t+1` (nhóm) hơn DyG-MF (overlap, +4,28 NMI; nút mới được chọn 40,3% vs 19,6%).
- **H-D2 không đạt 0/5 ngày:** 20–30% nhiễu, DyG-MF − w/o BR: −0,06 (overlap), −0,16 (disjoint); cặp w/o SEU: −0,07 và −0,30.
- **H-D3 ngược chiều SYN:** 20–30% nhiễu, đọc hai phía − K-means: −2,66 (overlap), −2,26 (disjoint); K-means cao hơn ở 4/5 ngày mỗi chế độ.

**Dublin: cấu trúc bản công khai (E1, E8, E10):**
- **69 ngày:** mỗi nút chỉ xuất hiện trong 1 ngày; chia 5 snapshot thì 98,5–99,8% nút là mới, vượt xa ngân sách μ=16%.
- **Top 5 ngày:** N = 272–410, 5 snapshot/ngày, 5 seed, r=16, β=20, nhãn Louvain; không so 1-1 với bản 11K của paper.
- **Toàn bộ 11K:** 10.972 nút, 5.166–5.846 nút có cạnh mỗi snapshot, r=256, seed 0. Khi sạch, thành phần liên thông đã đạt NMI 97,6, nên so phương pháp ở 30% nhiễu (slide Dublin 11K).

**Dublin Top 5 ngày (overlap), NMI (%) khi thêm nhiễu** (trung bình 5 ngày, 5 seed):

| Phương pháp | 0% | 10% | 20% | 30% |
|---|---|---|---|---|
| w/o SEU | 58,3 | 50,6 | 47,0 | 45,0 |
| w/o SEU, w/o BR | 58,5 | 50,6 | 47,0 | 45,1 |
| MF thường | 54,7 | 47,6 | 42,4 | 40,0 |
| w/o BR + K-means | 34,6 | 31,6 | 32,2 | 28,1 |
| w/o BR | 31,3 | 28,9 | 28,6 | 26,4 |
| DyG-MF | 31,5 | 28,7 | 28,7 | 26,3 |

**0% nhiễu, NMI / Q** (Top 5: trung bình 5 ngày, 5 seed; 11K: seed 0, trung bình 5 snapshot):

| Phương pháp | Top 5, overlap | Top 5, disjoint | 11K |
|---|---|---|---|
| w/o SEU | 58,3 / 0,470 | 43,4 / 0,349 | 82,3 / 0,832 |
| MF thường | 54,7 / 0,442 | 40,7 / 0,349 | 86,7 / 0,860 |
| PPMI, bỏ t+1 (nhóm) | 35,8 / 0,284 | 19,6 / 0,138 | 65,7 / 0,622 |
| w/o BR + K-means | 34,6 / 0,264 | 17,0 / 0,127 | 51,5 / 0,533 |
| DyG-MF | 31,5 / 0,262 | 16,0 / 0,127 | 56,9 / 0,497 |
