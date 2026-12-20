# Dữ liệu thực

File gốc nằm trong `data/real/raw/` (không commit, có trong `.gitignore`). Tải ngày 2026-12-18. Mọi số dưới đây tính sau khi bỏ khuyên, gộp cạnh lặp và coi đồ thị là vô hướng.

| | Wikipedia (JODIE) | wiki-Elec | Dublin |
|---|---|---|---|
| File | `jodie_wikipedia.csv` | `wikiElec.ElecBs3.txt.gz` | `ia-contacts_dublin.zip` |
| Nguồn | http://snap.stanford.edu/jodie/wikipedia.csv | https://snap.stanford.edu/data/wikiElec.ElecBs3.txt.gz | https://nrvis.com/./download/data/dynamic/ia-contacts_dublin.zip (Network Repository, gốc SocioPatterns "Infectious") |
| SHA-256 | `a6b73e09c0d1e5b9…` | `b62b9a64e8605b81…` | `a9eb47c6e470bc75…` |
| Loại | user sửa trang (hai phía) | người bầu với ứng viên admin | người tiếp xúc người |
| Lượt (có lặp) | 157.474 | 114.040 | 415.912 |
| Nút | 9.227 (8.227 user, 1.000 trang) | 7.189 | 10.972 |
| Cạnh duy nhất | 18.257 | 106.835 | 44.517 |
| Bậc trung bình | 3,96 | 29,7 | 8,1 |
| Thành phần liên thông lớn nhất | 9.161 | 7.136 | 410 (trong 304 thành phần) |
| Thời gian | 0 đến 2.678.373 giây (khoảng 31 ngày) | 2004-03 đến 2008 | 2009-04-28 đến 2009-07-17, 69 ngày |
| Paper, Bảng 1 | 8.400 nút, 162.000 cạnh | (cùng mục Wikipedia) | 11.000 nút, 415.900 cạnh |

Hash đầy đủ:

```
a6b73e09c0d1e5b9db11e7e7aa416f2e87838a745273e0446a79952cf4cfae09  jodie_wikipedia.csv
b62b9a64e8605b81632a66295cd4e01c99784ae46ea428c59d18deabca042c89  wikiElec.ElecBs3.txt.gz
a9eb47c6e470bc75e65d4695abcc3232341d60e40a4ed3f47ec589cc3a415b5e  ia-contacts_dublin.zip
```

## Chọn nguồn Wikipedia (theo plan `2026-12-18-real-datasets.md`, quy tắc chốt trước)

JODIE có bậc trung bình 3,96, dưới ngưỡng 10, nên **dùng wiki-Elec**. Chưa có mô hình nào chạy trên hai bộ này khi chọn.

- **wiki-Elec:** cạnh nối người bầu với ứng viên, thời điểm là lúc bầu. Có 11 lượt mang năm sai (2061–2105); phải bỏ trước khi tính mốc thời gian.
- **Không khớp số với paper:** wiki-Elec ít nút và ít cạnh hơn Bảng 1. JODIE gần số nút hơn nhưng ít cạnh hơn nhiều.

## Dublin

Dublin khớp số của paper: 10.972 nút và 415.912 lượt tiếp xúc, tức "11.000 nút, 415.900 cạnh" là số **lượt** chứ không phải số cạnh duy nhất. Nhưng mọi nút chỉ xuất hiện trong đúng một ngày, và thành phần liên thông lớn nhất có 410 nút. Hệ quả:
- Cách lấy mẫu A2 (3.500–4.500 nút từ các cụm liền kề) không tạo được mẫu hợp lệ nào.
- Chia 5 snapshot không cộng dồn thì không nút nào có mặt ở hai snapshot. Không có gì để SEU theo dõi qua thời gian.
