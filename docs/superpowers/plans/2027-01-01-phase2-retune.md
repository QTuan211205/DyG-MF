# Kế hoạch Giai đoạn 2: Tune lại siêu tham số trên SYN (`regen`) và khảo sát độ nhạy trên Dublin 11K (nhãn `DYNMOGA`)

Ngày: 2027-01-01 · Trạng thái: **đã duyệt (code, push, chạy Kaggle), chưa chạy** · Nối tiếp Giai đoạn 1 `buoc12-reproduce-pcode` (`results/reproduce_pcode/`, `docs/findings.md` Mục J).

## 1. Lựa chọn đã chốt với người dùng

| Câu hỏi | Lựa chọn |
|---|---|
| `μ` trên SYN (`regen`) | Khóa cấu hình chính trong phạm vi paper (`μ ∈ {16%, 20%}`); đường cong nhạy `μ = 25–50%` báo cáo riêng, không dùng để chọn cấu hình |
| Phạm vi Dublin 11K | Chạy đủ 3 nhánh D1 (`r`, `λ`) + D2 (`β`, `br`) + D3 (`μ`, `α`) trên 1 seed, rồi xác nhận cấu hình tốt nhất trên 2 seed còn lại. "Tốt nhất" = **một** lần chạy `DyG-MF` có NMI cao nhất ở seed 0 trong D1–D3 (kể cả `μ = 30–40%`), **luôn chạy**, không có điều kiện `0,5` |
| `r = 64` trên SYN | Chỉ báo cáo trên SYN-VAR, không được chọn |
| Hòa trong `0,5` NMI | Giữ mặc định nếu nằm trong nhóm hòa; nếu không thì lấy NMI validation cao nhất (riêng `r` lấy giá trị nhỏ nhất) |
| Nhiễu trên Dublin 11K | Chỉ `0%` nhiễu, không chạy `30%` |

Giữ nguyên từ Giai đoạn 1: dữ liệu (`Data_hash` `ab069c6b2df6`, `a9264a14b481`, `98c263ffaa35`), 4 ablation đúng paper + `MF thường` + `DYNMOGA` (không chạy lại `DYNMOGA`, dùng nhãn dự đoán đã có), không chạy biến thể SEU của nhóm, chấm bằng `reproduction/metrics.py`.

> [!NOTE]
> `results/config.json` hiện tại (`r = 32, β = 20, br = subset_c`) chưa từng tune trên `regen`: `r` được chọn trên bộ **giữ cạnh** (`keep`), còn `β = 20` và `br = subset_c` đặt theo paper. Giai đoạn 2 không sửa file này; cấu hình mới ghi vào `results/phase2/config_syn_regen.json`.

## 2. SYN-FIX và SYN-VAR (`regen`): tune trên validation `100–102`, chấm trên test `0–4`

### 2.1. Quy tắc chọn (chốt trước khi chạy)

Dò lần lượt từng nhóm tham số (coordinate descent), mỗi bước giữ các tham số đã chốt ở bước trước. Điểm chọn = NMI trung bình của `DyG-MF` trên **cả hai bộ × 3 seed validation**. Nếu nhiều giá trị nằm trong `0,5` NMI so với giá trị tốt nhất thì lấy giá trị mặc định của paper/Giai đoạn 1 (nếu nằm trong nhóm đó), ngược lại lấy giá trị có NMI validation cao nhất; riêng `r` lấy giá trị nhỏ nhất trong nhóm hòa (rẻ hơn). `w/o SEU` dùng chung `r, β, br, λ` đã chọn cho `DyG-MF`, chỉ `α` được chọn riêng. Giai đoạn 1 đã cho thấy trên test `μ = 20%` cao hơn `16%`, nên bước S4 không hoàn toàn "mù".

| Bước | Tham số | Lưới | Ghi chú |
|---|---|---|---|
| S1 | `r` | `{8, 16, 32}`, thêm `64` tham khảo | `r = 64` chỉ trên SYN-VAR và không được chọn (SYN-FIX có 64 landmark, cần `r < n_landmarks`); `r ≥ max_k = 8` |
| S2 | `β`, `br` | `β ∈ {0; 0,1; 1; 5; 20; 100}` với `br = subset_c`, thêm `br ∈ {subset, full}` ở `β = 20` | |
| S3 | `λ` | `{0; 0,2; 0,5; 0,8}` | hệ số thời gian khi chọn landmark (Eq. 7) |
| S4 | `μ` | `{16%, 20%}` | cấu hình chính |
| S5 | `α` (chỉ `w/o SEU`) | `{0; 0,01; 0,1; 1; 10}` | chọn riêng cho `w/o SEU` theo NMI của chính nó |

### 2.2. Chấm trên test `0–4` (đọc từ `data/pcode_reproduce/syn/`, cùng đồ thị với Giai đoạn 1)

- 6 phương pháp Python như Giai đoạn 1 (`DyG-MF`, `DyG-MF (μ=20%)` nếu S4 chọn `16%` thì vẫn giữ dòng `20%` và ngược lại, `w/o TSMF`, `w/o BR`, `w/o SEU`, `MF thường`) với cấu hình đã khóa; `DYNMOGA` lấy lại từ `results/pcode_reproduce_matlab/`.
- Đường cong nhạy `μ ∈ {25%, 30%, 40%, 50%}` cho `DyG-MF` trên test `0–4` (báo cáo riêng).

### 2.3. Ước tính

Khoảng `135` lượt validation + `70` lượt test + `40` lượt đường cong nhạy. Căn cứ: Kaggle `dyg-mf-pcode-syn` chạy `60` lượt trong `177 s` (r = 32); `r = 64` chậm khoảng `2–3×`. Ước tính **`~15–25 phút`**, 1 notebook private CPU.

## 3. Dublin 11K (nhãn `DYNMOGA`): khảo sát độ nhạy

Dublin 11K chỉ có **một đồ thị**, nên đây là **phân tích độ nhạy**, không thay thế số Giai đoạn 1. Mọi lần chạy ở `0%` nhiễu, các tham số không nêu giữ như Giai đoạn 1 (`r = 1.024, β = 20, α = 0,1, λ = 0,2, μ = 16%, br = subset_c, s = 10, float32`).

| Notebook | Nội dung (1 seed) | Ước tính Kaggle | Căn cứ |
|---|---|---|---|
| D1a | `r = 773` (`= max_k`); `λ ∈ {0; 0,5}` ở `r = 1.024` | `~5,3 h` | DyG-MF `r = 1.024` thực đo `2,04 h`/seed; `r = 773` ước `~1,2 h` |
| D1b | `r = 1.536` | `~6–7 h` | chi phí tăng khoảng `r^2–r^3`; `r = 2.048` bị loại (ước `> 12 h`) |
| D2 | `β ∈ {0,1; 100}` (`subset_c`); `br = subset` ở `β = 20` | `~6,1 h` | 3 × `~2,04 h` |
| D3a | DyG-MF `μ ∈ {20%, 30%, 40%}` | `~6,4 h` | nội suy giữa `μ = 16%` (`2,04 h`) và `w/o SEU` (`2,58 h`) |
| D3b | `w/o SEU` `α ∈ {0; 1}` | `~5,2 h` | `w/o SEU` thực đo `2,58 h`/seed |
| D4 | Cấu hình `DyG-MF` tốt nhất ở seed 0, trên seed `1–2` | `~4–5 h` (nếu là `r = 1.536`: tách 2 notebook, mỗi cái `~6–7 h`) | luôn chạy. Điểm seed 0 của cấu hình thắng bị thiên lệch lên do chọn theo max, nên báo cáo riêng seed `1–2`, so với Giai đoạn 1 cùng seed |

Tất cả dưới ngưỡng an toàn `8,4 h` (trần 12 h, chừa 30%). Quota GPU/TPU không dùng (`enableGpu: false`). Chạy SYN trước (ngắn), sau đó 5 notebook Dublin song song.

## 4. Giả thuyết chốt trước

| Mã | Giả thuyết | Ngưỡng ĐẠT |
|---|---|---|
| H-P2-1 | Trên SYN `regen`, tune `(r, β, br, λ)` với `μ ∈ {16%, 20%}` không xóa được khoảng cách giữa `DyG-MF` và `w/o SEU` | `w/o SEU − DyG-MF ≥ 10` NMI trên test, tính theo từng seed, `≥ 4/5` seed, cả hai bộ; `DyG-MF` là dòng có `μ` được chọn ở S4 |
| H-P2-2 | Trên Dublin 11K, tăng `μ` vượt tỉ lệ nút mới (`22,3–26,9%`) làm `DyG-MF` tăng rõ nhưng không vượt `w/o SEU` | `μ = 30%` hoặc `40%` hơn `75,71` ít nhất `3,0` NMI và vẫn dưới `87,47` |
| H-P2-3 | Trên Dublin 11K, thay `r`, `β`, `br`, `λ` chỉ tạo chênh nhỏ | mọi cấu hình D1, D2 chênh `< 1,5` NMI so với `75,71` |

Các so sánh trên Dublin dùng số Giai đoạn 1 của **cùng seed 0** (trung bình 3 seed `75,71` và `87,47` chỉ để tham khảo).

## 5. Việc chuẩn bị code

1. `scripts/run_pcode_reproduce.py`: thêm chế độ `--syn-tune` (S1–S5, ghi `results/phase2/syn_tuning.csv` và `config_syn_regen.json`, rồi chấm test và đường cong nhạy); thêm cho `--dublin` các cờ `--beta --br --lam --dynamic-frac --alpha --tag` để ghi file không trùng tên.
2. Test trong `tests/test_pcode_reproduce.py` cho quy tắc chọn (tie-break `0,5`) và cờ ghi đè tham số Dublin; chạy `scripts/lint.py` và `pytest`.
3. Commit, push, tính SHA-256 CRLF-safe, rồi mới tạo notebook Kaggle.
4. Sau khi xong: ghi `results/phase2/`, nối dòng `buoc13-phase2-retune` vào `results/runs.csv`, thêm một dòng vào `docs/versions.md`, thêm Mục K vào `docs/findings.md`. Không sửa `results/config.json` và các dòng cũ.
