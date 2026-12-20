# Các version và kết quả

Bảng số đầy đủ: `results/runs.csv`. Mỗi dòng là một version × dataset × phương pháp, gồm dữ liệu, cách cắt/sinh, tham số và điểm. File này chỉ giải thích các version khác nhau ở đâu.

## Cách đọc `runs.csv`
- **Chỉ ghi thêm, không sửa dòng cũ.** `python reproduction/run_experiments.py --version TEN --note "..."` tự thêm dòng sau mỗi lần chạy; bỏ `--version` thì lấy commit hiện tại.
- **So hai dòng chỉ khi `Data_hash` giống nhau.** Hash tính từ cạnh và nhãn. Cùng tên dataset chưa chắc cùng dữ liệu: `SYN-FIX` ở v1, v2 và v4 là ba bộ đồ thị khác nhau.
- **Tham số là giá trị thực sự có tác dụng.** `alpha` = 0 khi có SEU; `beta` = 0 và `BR` = `tat` khi không dùng BR; `mu` = 1 khi bỏ SEU (cập nhật mọi nút).
- **`Variant` nói rõ công thức SEU**, vì tên phương pháp khác nhau giữa các bản: `full` là Eq. 14 gốc, `norm_seu` là Eq. 14 chuẩn hóa, `prev_seu` là "SEU so với t-1". "DyG-MF" của Tuan (v1) là `norm_seu`. Tùy chọn khác bản theo paper được ghi thêm sau dấu `;`, ví dụ `full; seu_space=ppmi; init=compact`.
- `NMI`, `NF1`, `ARI` thang 0-100: trung bình theo snapshot cho từng seed, rồi trung bình và độ lệch chuẩn giữa các seed.
- `Step_s` là giây mỗi bước, không tính snapshot đầu. **Không so `Step_s` giữa các version**: máy, số tiến trình song song và phần được tính giờ khác nhau.
- `Commit` có dấu `+` là code chưa commit; khi đó dựa vào `Code_hash`. Ô trống là không có số liệu.

## Các version

| Version | Commit | Nội dung chính | Dữ liệu |
|---|---|---|---|
| `v0-thang11` | `2949e0f` | Bản Python đầu tiên của Tuan, 1 seed | SYN-FIX, SYN-VAR (đều 128 nút), SYN-FIX 512 nút |
| `v1-tuan` | `47a0e78` | Tuan viết lại theo paper; "DyG-MF" dùng Eq. 14 chuẩn hóa; r = số cụm | SYN-FIX kiểu `gen_syn2.m` (sinh lại cạnh), mẫu Birth-Death |
| `v2-reproduce-sinhlai` | `a9b68dc` | Viết lại độc lập theo paper; BR trên toàn bộ C; μ = 16% | SYN sinh lại mọi cạnh |
| `v3-reproduce-giucanh` | `6b772d3` | Như v2, giữ cạnh của nút không đổi cụm, μ = 20%, chọn lại tham số | SYN giữ cạnh, kèm bản sinh lại |
| `v4-merge` | `8b1e488` | Gộp v1 và v3: BR theo từng tập con, thêm Birth-Death, μ = 16% là dòng chính. Chạy trên Kaggle | 6 bộ SYN và mẫu Birth-Death |
| `chay-cheo-tuan`, `chay-cheo-reproduce` | `47a0e78`, `6b772d3` | Code v1 và v3 chạy trên **cùng đồ thị** để so hai cách cài đặt. Không lưu NF1 | 5 bộ |
| `pilot-birthdeath-8k` | `8b1e488+` | Chạy thử 1 seed trên Kaggle: r = 64, β = 20, BR trên C của từng tập con, μ = 16%, float32. Tham số chốt trước khi xem điểm. Điểm từng snapshot: `results/birthdeath_8k/`. `Code_hash` tính lúc ghi nhật ký; 5 file code dùng để chạy đã đối chiếu hash khớp bản local | Đồ thị 8.000 nút sinh bằng `bench_birthdeath` (bộ sinh của Greene và cộng sự, file chạy có sẵn trong repo tác giả DyG-MF), seed sinh 1 |
| `buoc1-chon-r` | `8b1e488+` | Chọn `r` trên validation, β = 20, BR `subset_c`; kèm các dòng so sánh cách đặt BR cũ. Notebook `dyg-mf-step1-r`. Không đo `Step_s` | SYN-FIX, SYN-VAR, gen_syn2 giữ cạnh, **seed 100–102** (không so với các dòng seed test) |
| `buoc2-nhieu` | `8b1e488+` | Thử BR với 0–30% cạnh nhiễu (H8): r = 32, β = 20, BR `subset_c`. Notebook `dyg-mf-step2-noise`. Không đo `Step_s` | SYN-FIX, SYN-VAR, gen_syn2 giữ cạnh, thêm cạnh nhiễu ở mỗi snapshot, **seed 300–309** |
| `buoc3-cai-tien` | `8b1e488+` | Các cải tiến của nhóm cho SEU (H9–H11b, H13) và tách BR khỏi cách đọc cụm (H12): r = 32, β = 20, BR `subset_c`. Notebook `dyg-mf-step3-syn`, `dyg-mf-step3-birth`. Không đo `Step_s`. `Code_hash` tính lúc ghi nhật ký, sau khi sửa cách in bảng trong `improve.py` và `report.py`; phần tính toán không đổi | 6 bộ SYN **seed 300–309**; SYN giữ cạnh thêm 20–30% nhiễu **seed 310–319**; mẫu Birth-Death, 3 seed khởi tạo |
| `buoc4-birthdeath-8k` | `8b1e488+` | Thêm hai đồ thị 8.000 nút (seed sinh 2, 3) và "PPMI, bỏ t+1" trên cả ba đồ thị. Tham số giữ như `pilot-birthdeath-8k`, không chỉnh. Notebook `dyg-mf-bd8k-data2` (sinh dữ liệu) và `dyg-mf-bd8k-r1` đến `-r5`, chạy song song. Điểm từng snapshot: `results/birthdeath_8k/seed2/`, `seed3/`, đồ thị 1 ở `ppmi_past.csv` | Đồ thị 8.000 nút, seed sinh 1 (`4e53d52b79b6`, cùng đồ thị với pilot), 2 (`e2e53ee65139`), 3 (`ecdbbe95f728`) |
| `buoc5-real-wiki-elec` | `bb050e2+` | Dữ liệu thực đầu tiên: toàn bộ wiki-Elec, nhãn Louvain resolution 1,0 trên đồ thị gộp, 5 snapshot không cộng dồn. r = 32 (`choose_r`), β = 20, BR `subset_c`, μ = 16%, 10 tập con, float32. 7 phương pháp + dòng "w/o BR (K-means)", seed 0–4. Notebook `dyg-mf-wiki-data` (code + dữ liệu, 9 hash khớp) và `dyg-mf-wiki-r1` đến `-r5`. Modularity ghi trong `Note`. Điểm từng snapshot: `results/real/wiki_elec_full/`. NMI không đáng tin (findings E5) | wiki-Elec 7.189 nút (`27f2a7581540`) |
| `buoc7-config-hien-tai` | `bb050e2` | Chạy lại exp1-3 (cả độ nhạy, theo kích thước, TSMF riêng) với config hiện tại: r = 32, β = 20, BR `subset_c`. Notebook `dyg-mf-rerun-config` tải code từ GitHub ở `bb050e2` và kiểm SHA-256 từng file trước khi chạy; `Code_hash` = `20f9457ba9ff` là code của commit đó, không phải thư mục làm việc. `Step_s` đo khi chạy song song | Như `v4-merge` (cùng `Data_hash`) |

## Cách cắt mẫu Birth-Death
Mọi kết quả Birth-Death từ v1 đến v4 dùng chung một mẫu 2.394 nút (`Data_hash` = `cebea9681c32`), cắt với **seed 0**. Thông tin này nằm ở `data/samples/birthdeath_sample_info.json`.

`scripts/prepare_birthdeath.py` hiện để mặc định **seed 42**. Chạy lại script sẽ ghi đè mẫu trên bằng một mẫu khác (2.446 nút), và mọi kết quả Birth-Death phải chạy lại mới so được. Khi đó `Split` và `Data_hash` trong `runs.csv` tự đổi theo.

## Nguồn của các dòng cũ
Các dòng v0 đến v4 và chạy chéo được điền lại ngày 2026-12-17: điểm tính từ CSV đã lưu trong từng commit (chạy chéo: `results/cross_run/`), tham số và hash lấy bằng cách nạp code của chính commit đó. `Where` ghi "khong ro" khi không xác định được nơi chạy. `Date` của v0 là ngày commit.
