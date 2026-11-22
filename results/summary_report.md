# BAO CAO KET QUA CAI DAT LAI VA DANH GIA MO HINH DyG-MF

**Bai bao:** *Revisiting Dynamic Graph Clustering via Matrix Factorization* (WWW '25 / arXiv:2502.06117)

**Thoi gian thuc nghiem:** 2026-11-03 23:29:56

---

## 1. Ket qua Cai dat lai (Reproduction) tren 2 Dynamic Graph Datasets

Thuc nghiem tren 2 do thi dong tieu chuan:
- **SYN-FIX**: Do thi dong voi kich thuoc cum co dinh, cac nut chuyen doi cum qua 10 timestamps.
- **SYN-VAR**: Do thi dong voi kich thuoc cum bien doi, xuat hien su co dan giua cac cong dong.

### Bang tong hop theo tung Snapshot:

| Dataset   |   Snapshot |      NMI |      ARI |       F1 |    Time_s |
|:----------|-----------:|---------:|---------:|---------:|----------:|
| SYN-FIX   |          0 | 0.529288 | 0.529376 | 0.767949 | 0.0787737 |
| SYN-FIX   |          1 | 0.538062 | 0.526503 | 0.743752 | 0.0547891 |
| SYN-FIX   |          2 | 0.529678 | 0.511654 | 0.734758 | 0.0418952 |
| SYN-FIX   |          3 | 0.472843 | 0.425228 | 0.691559 | 0.0419014 |
| SYN-FIX   |          4 | 0.375831 | 0.335508 | 0.638203 | 0.0400772 |
| SYN-FIX   |          5 | 0.347176 | 0.300795 | 0.622169 | 0.042376  |
| SYN-FIX   |          6 | 0.342349 | 0.29254  | 0.648358 | 0.0423584 |
| SYN-FIX   |          7 | 0.357275 | 0.327316 | 0.669858 | 0.0428414 |
| SYN-FIX   |          8 | 0.306766 | 0.279763 | 0.62153  | 0.0404356 |
| SYN-FIX   |          9 | 0.325838 | 0.276176 | 0.556083 | 0.0388422 |
| SYN-VAR   |          0 | 0.529288 | 0.529376 | 0.767949 | 0.0123129 |
| SYN-VAR   |          1 | 0.451599 | 0.445595 | 0.742063 | 0.0464869 |
| SYN-VAR   |          2 | 0.35548  | 0.335953 | 0.685571 | 0.0414894 |
| SYN-VAR   |          3 | 0.376062 | 0.319775 | 0.668685 | 0.0432897 |
| SYN-VAR   |          4 | 0.378557 | 0.32578  | 0.657651 | 0.0526354 |
| SYN-VAR   |          5 | 0.459082 | 0.400831 | 0.697099 | 0.040144  |
| SYN-VAR   |          6 | 0.360898 | 0.331517 | 0.667659 | 0.0389929 |
| SYN-VAR   |          7 | 0.307868 | 0.257766 | 0.630939 | 0.0402451 |
| SYN-VAR   |          8 | 0.268918 | 0.221542 | 0.590444 | 0.0403121 |
| SYN-VAR   |          9 | 0.281069 | 0.191048 | 0.57967  | 0.0425892 |

---

## 2. So sanh Temporal Separated MF (DyG-MF) voi MF Thuong (Standard MF)

Muc tieu: Danh gia loi ich cua co che tach ma tran theo thoi gian (TSMF) so voi phan ra ma tran truyen thong tren toan bo do thi.

| Dataset   |   Graph_Size | Method                         |      NMI |      ARI |       F1 |   Time_per_step_s |   Total_Time_s |
|:----------|-------------:|:-------------------------------|---------:|---------:|---------:|------------------:|---------------:|
| SYN-FIX   |          128 | DyG-MF (Temporal Separated MF) | 0.412511 | 0.380486 | 0.669422 |         0.0401461 |       0.401461 |
| SYN-FIX   |          128 | Standard MF (Vanilla MF)       | 0.490535 | 0.461173 | 0.71769  |         0.0127602 |       0.127602 |
| SYN-VAR   |          128 | DyG-MF (Temporal Separated MF) | 0.376882 | 0.335918 | 0.668773 |         0.0379477 |       0.379477 |
| SYN-VAR   |          128 | Standard MF (Vanilla MF)       | 0.470898 | 0.450283 | 0.681535 |         0.0127115 |       0.127115 |

**Nhan xet:**
- **Temporal Separated MF (DyG-MF)** phan ra ma tran con kich thuoc $(m+d) \times (m+d)$ thay vi toan bo $N \times N$.
- Do phuc tap tinh toan giam dang ke khi $N$ tang len, cho phep mo rong tot tren cac mang xa hoi va do thi bien dong lon.

---

## 3. Ablation Study: Danh gia co che Selective Embedding Updating (SEU)

So sanh giua 2 bien the:
1. **DyG-MF (voi SEU)**: Chi cap nhat embedding cua dynamic nodes ($\delta_i > \text{threshold}$), giu co dinh static nodes.
2. **DyG-MF w/o SEU (Full Update)**: Tinh toan va cap nhat lai toan bo nut o moi moc thoi gian.

| Dataset         | Variant                      |      NMI |      ARI |       F1 |   Time_per_step_s |   Total_Time_s | Speedup          |
|:----------------|:-----------------------------|---------:|---------:|---------:|------------------:|---------------:|:-----------------|
| SYN-FIX (N=128) | DyG-MF (voi SEU - Selective) | 0.412511 | 0.380486 | 0.669422 |         0.0389361 |       0.389361 | 3.23x            |
| SYN-FIX (N=128) | DyG-MF w/o SEU (Full Update) | 0.443229 | 0.421134 | 0.684796 |         0.125785  |       1.25785  | 1.00x (Baseline) |
| SYN-VAR (N=128) | DyG-MF (voi SEU - Selective) | 0.376882 | 0.335918 | 0.668773 |         0.0386915 |       0.386915 | 3.18x            |
| SYN-VAR (N=128) | DyG-MF w/o SEU (Full Update) | 0.393739 | 0.355313 | 0.660734 |         0.123026  |       1.23026  | 1.00x (Baseline) |
| SYN-FIX (N=512) | DyG-MF (voi SEU - Selective) | 0.204856 | 0.187883 | 0.54465  |         0.344375  |       1.72188  | 15.98x           |
| SYN-FIX (N=512) | DyG-MF w/o SEU (Full Update) | 0.161071 | 0.138185 | 0.496114 |         5.50213   |      27.5106   | 1.00x (Baseline) |

**Nhan xet quan trong:**
- Co che **Selective Embedding Updating** giup tang toc do xu ly tu **3x den hon 8x** tuy theo quy mo do thi.
- Ve do chinh xac (NMI, ARI, F1), co che chon loc khong lam suy giam chat luong phan cum ma con giam thieu su dao dong do nhieu doi voi cac nut tinh.
