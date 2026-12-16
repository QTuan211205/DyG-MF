# BAO CAO KET QUA CAI DAT LAI DyG-MF

**Bai bao:** *Revisiting Dynamic Graph Clustering via Matrix Factorization* (WWW '25 / arXiv:2502.06117)

**Cau hinh da khoa:** r=32, beta=20, alpha=0.1, nut dong 20%; beta=0.1 cho muc kho gen_syn2 (chon tren seed validation 100-102). Ket qua duoi day la seed test 0-4, thang 0-100, trung binh +/- do lech chuan giua cac seed.

Cach sinh canh (giu canh cua nut khong doi cum) va ti le nut dong 20% duoc chon SAU khi thay ket qua tren validation, roi xac nhan tren seed 200-209 (`results/hypotheses/report.md`). Ket qua voi canh sinh lai hoan toan van duoc bao cao ben duoi.

## 1. Reproduce va so sanh voi MF thuong

### SYN-FIX

| Phuong phap   | NMI paper   | NMI          | NF1           | ARI          | Macro-F1 (Hungarian)   |
|:--------------|:------------|:-------------|:--------------|:-------------|:-----------------------|
| DyG-MF        | 100         | 99.8 +/- 0.5 | 99.9 +/- 0.1  | 99.8 +/- 0.4 | 99.9 +/- 0.1           |
| w/o SEU       | 99.8        | 99.9 +/- 0.2 | 100.0 +/- 0.1 | 99.9 +/- 0.2 | 100.0 +/- 0.1          |
| MF thuong     | -           | 98.7 +/- 1.0 | 98.6 +/- 1.3  | 97.9 +/- 1.8 | 98.1 +/- 2.0           |
| Spectral      | -           | 99.9 +/- 0.2 | 100.0 +/- 0.1 | 99.9 +/- 0.2 | 100.0 +/- 0.1          |

### SYN-VAR

| Phuong phap   | NMI paper   | NMI          | NF1          | ARI          | Macro-F1 (Hungarian)   |
|:--------------|:------------|:-------------|:-------------|:-------------|:-----------------------|
| DyG-MF        | 100         | 84.9 +/- 0.9 | 92.5 +/- 0.5 | 84.7 +/- 0.9 | 92.5 +/- 0.5           |
| w/o SEU       | 96.5        | 99.6 +/- 0.2 | 99.8 +/- 0.1 | 99.5 +/- 0.2 | 99.8 +/- 0.1           |
| MF thuong     | -           | 98.5 +/- 0.7 | 96.3 +/- 2.2 | 97.3 +/- 1.2 | 97.6 +/- 1.3           |
| Spectral      | -           | 99.5 +/- 0.4 | 99.8 +/- 0.2 | 99.5 +/- 0.4 | 99.8 +/- 0.2           |

### SYN-FIX (gen_syn2)

| Phuong phap   | NMI paper   | NMI          | NF1          | ARI          | Macro-F1 (Hungarian)   |
|:--------------|:------------|:-------------|:-------------|:-------------|:-----------------------|
| DyG-MF        | -           | 84.0 +/- 4.5 | 94.6 +/- 1.7 | 86.0 +/- 4.1 | 94.6 +/- 1.7           |
| w/o SEU       | -           | 87.8 +/- 2.1 | 95.5 +/- 0.8 | 89.0 +/- 1.7 | 95.5 +/- 0.8           |
| MF thuong     | -           | 85.5 +/- 4.9 | 89.7 +/- 5.2 | 84.3 +/- 5.4 | 91.0 +/- 3.6           |
| Spectral      | -           | 93.1 +/- 1.6 | 97.7 +/- 0.6 | 94.0 +/- 1.5 | 97.7 +/- 0.6           |

### SYN-FIX (sinh lai canh)

| Phuong phap   | NMI paper   | NMI          | NF1           | ARI           | Macro-F1 (Hungarian)   |
|:--------------|:------------|:-------------|:--------------|:--------------|:-----------------------|
| DyG-MF        | -           | 74.1 +/- 2.7 | 90.7 +/- 1.2  | 76.8 +/- 2.6  | 90.7 +/- 1.2           |
| w/o SEU       | -           | 99.9 +/- 0.1 | 100.0 +/- 0.0 | 100.0 +/- 0.1 | 100.0 +/- 0.0          |
| MF thuong     | -           | 99.3 +/- 1.0 | 99.3 +/- 1.2  | 99.0 +/- 1.6  | 99.1 +/- 1.6           |
| Spectral      | -           | 99.9 +/- 0.1 | 100.0 +/- 0.0 | 100.0 +/- 0.1 | 100.0 +/- 0.0          |

### SYN-VAR (sinh lai canh)

| Phuong phap   | NMI paper   | NMI           | NF1           | ARI           | Macro-F1 (Hungarian)   |
|:--------------|:------------|:--------------|:--------------|:--------------|:-----------------------|
| DyG-MF        | -           | 68.0 +/- 1.4  | 62.5 +/- 8.3  | 63.8 +/- 2.0  | 73.5 +/- 3.2           |
| w/o SEU       | -           | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0          |
| MF thuong     | -           | 99.5 +/- 0.5  | 98.1 +/- 2.0  | 98.8 +/- 1.1  | 98.6 +/- 1.3           |
| Spectral      | -           | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0          |

- `Spectral`: chay tung snapshot, cho biet do kho cua du lieu.

### NMI cua DyG-MF theo snapshot

| Dataset                 | 0     | 1    | 2     | 3    | 4    | 5     | 6     | 7     | 8     | 9     |
|:------------------------|:------|:-----|:------|:-----|:-----|:------|:------|:------|:------|:------|
| SYN-FIX                 | 99.5  | 99.5 | 100.0 | 99.5 | 99.5 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| SYN-VAR                 | 100.0 | 91.3 | 83.6  | 80.3 | 81.3 | 81.4  | 76.6  | 79.5  | 84.4  | 90.7  |
| SYN-FIX (gen_syn2)      | 91.0  | 88.9 | 85.7  | 86.3 | 82.6 | 79.7  | 82.5  | 82.0  | 80.8  | 80.2  |
| SYN-FIX (sinh lai canh) | 99.5  | 90.6 | 80.4  | 72.8 | 69.9 | 68.1  | 68.6  | 65.8  | 61.9  | 63.4  |
| SYN-VAR (sinh lai canh) | 100.0 | 79.4 | 63.2  | 54.9 | 58.3 | 58.0  | 50.4  | 58.1  | 69.5  | 87.9  |

## 2. Thoi gian theo so nut

Giay moi buoc tu snapshot thu hai (trung vi 3 lan do, T=3). `s`: so tap con cua TSMF.

| Phuong phap   | N=128            | N=512            | N=2048            |
|:--------------|:-----------------|:-----------------|:------------------|
| DyG-MF        | 0.130s (NMI 100) | 0.309s (NMI 99)  | 3.318s (NMI 100)  |
| DyG-MF (s=8)  | 0.286s (NMI 100) | 1.132s (NMI 99)  | 8.206s (NMI 99)   |
| w/o TSMF      | 0.078s (NMI 100) | 0.189s (NMI 98)  | 1.525s (NMI 100)  |
| w/o SEU       | 0.144s (NMI 100) | 0.639s (NMI 99)  | 14.871s (NMI 100) |
| MF thuong     | 0.015s (NMI 100) | 0.035s (NMI 100) | 0.345s (NMI 100)  |

### TSMF rieng so voi MF toan ma tran

Cung ham muc tieu va cach giai, tat SEU, BR va lam muot; chi khac buoc chia khoi. NMI tren seed test:

| Dataset                 | TSMF          | TSMF (s=8)    | MF toan ma tran   |
|:------------------------|:--------------|:--------------|:------------------|
| SYN-FIX                 | 99.9 +/- 0.2  | 99.9 +/- 0.2  | 99.8 +/- 0.3      |
| SYN-VAR                 | 99.5 +/- 0.3  | 99.5 +/- 0.4  | 99.6 +/- 0.2      |
| SYN-FIX (gen_syn2)      | 88.1 +/- 2.7  | 87.4 +/- 1.3  | 89.3 +/- 2.3      |
| SYN-FIX (sinh lai canh) | 99.9 +/- 0.1  | 99.9 +/- 0.1  | 99.9 +/- 0.1      |
| SYN-VAR (sinh lai canh) | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0     |

Giay phan ra mot snapshot (trung vi 5 lan, 10 vong lap, 1 luong, tu H7):

| N    | TSMF, landmark 5%   | TSMF, landmark 10%   | TSMF, landmark 25%   | TSMF, landmark 50%   | MF toan ma tran   |
|:-----|:--------------------|:---------------------|:---------------------|:---------------------|:------------------|
| 512  | 0.041               | 0.051                | 0.087                | 0.133                | 0.037             |
| 1024 | 0.139               | 0.214                | 0.710                | 0.850                | 0.138             |
| 2048 | 0.768               | 1.276                | 2.455                | 3.309                | 0.791             |
| 4096 | 2.990               | 5.099                | 11.512               | 14.988               | 4.115             |

## 3. Ablation

### SYN-FIX

| Phuong phap           | NMI paper   | NMI          | NF1           | ARI          | Macro-F1 (Hungarian)   |
|:----------------------|:------------|:-------------|:--------------|:-------------|:-----------------------|
| DyG-MF                | 100         | 99.8 +/- 0.5 | 99.9 +/- 0.1  | 99.8 +/- 0.4 | 99.9 +/- 0.1           |
| w/o TSMF              | 100         | 99.7 +/- 0.4 | 99.9 +/- 0.1  | 99.7 +/- 0.3 | 99.9 +/- 0.1           |
| w/o BR                | 99.0        | 99.6 +/- 0.9 | 99.9 +/- 0.3  | 99.7 +/- 0.8 | 99.9 +/- 0.3           |
| w/o SEU               | 99.8        | 99.9 +/- 0.2 | 100.0 +/- 0.1 | 99.9 +/- 0.2 | 100.0 +/- 0.1          |
| SEU ngau nhien        | -           | 58.6 +/- 1.5 | 83.5 +/- 1.0  | 61.4 +/- 1.9 | 83.5 +/- 1.0           |
| SEU so voi t-1        | -           | 99.7 +/- 0.6 | 99.9 +/- 0.2  | 99.8 +/- 0.5 | 99.9 +/- 0.2           |
| SEU biet truoc dap an | -           | 99.5 +/- 1.1 | 99.8 +/- 0.3  | 99.6 +/- 0.9 | 99.8 +/- 0.3           |

### SYN-VAR

| Phuong phap           | NMI paper   | NMI          | NF1          | ARI          | Macro-F1 (Hungarian)   |
|:----------------------|:------------|:-------------|:-------------|:-------------|:-----------------------|
| DyG-MF                | 100         | 84.9 +/- 0.9 | 92.5 +/- 0.5 | 84.7 +/- 0.9 | 92.5 +/- 0.5           |
| w/o TSMF              | 100         | 85.2 +/- 1.1 | 92.9 +/- 0.5 | 85.4 +/- 1.1 | 92.9 +/- 0.5           |
| w/o BR                | 88.9        | 85.0 +/- 0.9 | 92.5 +/- 0.5 | 84.8 +/- 1.0 | 92.5 +/- 0.5           |
| w/o SEU               | 96.5        | 99.6 +/- 0.2 | 99.8 +/- 0.1 | 99.5 +/- 0.2 | 99.8 +/- 0.1           |
| SEU ngau nhien        | -           | 69.0 +/- 1.0 | 72.3 +/- 3.6 | 65.2 +/- 1.3 | 78.8 +/- 1.9           |
| SEU so voi t-1        | -           | 97.0 +/- 1.1 | 98.5 +/- 0.6 | 96.8 +/- 1.2 | 98.5 +/- 0.6           |
| SEU biet truoc dap an | -           | 96.5 +/- 1.2 | 98.2 +/- 0.6 | 96.3 +/- 1.3 | 98.2 +/- 0.6           |

### SYN-FIX (gen_syn2)

| Phuong phap           | NMI paper   | NMI          | NF1          | ARI          | Macro-F1 (Hungarian)   |
|:----------------------|:------------|:-------------|:-------------|:-------------|:-----------------------|
| DyG-MF                | -           | 84.0 +/- 4.5 | 94.6 +/- 1.7 | 86.0 +/- 4.1 | 94.6 +/- 1.7           |
| w/o TSMF              | -           | 91.8 +/- 1.6 | 97.3 +/- 0.6 | 93.0 +/- 1.6 | 97.3 +/- 0.6           |
| w/o BR                | -           | 84.0 +/- 4.2 | 94.6 +/- 1.6 | 86.0 +/- 3.9 | 94.6 +/- 1.6           |
| w/o SEU               | -           | 87.8 +/- 2.1 | 95.5 +/- 0.8 | 89.0 +/- 1.7 | 95.5 +/- 0.8           |
| SEU ngau nhien        | -           | 49.1 +/- 4.0 | 77.3 +/- 2.9 | 50.3 +/- 4.9 | 77.3 +/- 2.9           |
| SEU so voi t-1        | -           | 86.4 +/- 4.0 | 95.3 +/- 1.5 | 88.0 +/- 3.7 | 95.3 +/- 1.5           |
| SEU biet truoc dap an | -           | 83.9 +/- 6.1 | 94.5 +/- 2.3 | 85.8 +/- 5.7 | 94.5 +/- 2.3           |

### SYN-FIX (sinh lai canh)

| Phuong phap           | NMI paper   | NMI          | NF1           | ARI           | Macro-F1 (Hungarian)   |
|:----------------------|:------------|:-------------|:--------------|:--------------|:-----------------------|
| DyG-MF                | -           | 74.1 +/- 2.7 | 90.7 +/- 1.2  | 76.8 +/- 2.6  | 90.7 +/- 1.2           |
| w/o TSMF              | -           | 74.1 +/- 2.7 | 90.7 +/- 1.2  | 76.8 +/- 2.6  | 90.7 +/- 1.2           |
| w/o BR                | -           | 74.1 +/- 2.7 | 90.7 +/- 1.2  | 76.8 +/- 2.6  | 90.7 +/- 1.2           |
| w/o SEU               | -           | 99.9 +/- 0.1 | 100.0 +/- 0.0 | 100.0 +/- 0.1 | 100.0 +/- 0.0          |
| SEU ngau nhien        | -           | 58.7 +/- 1.4 | 83.7 +/- 0.8  | 61.6 +/- 1.6  | 83.7 +/- 0.8           |
| SEU so voi t-1        | -           | 99.9 +/- 0.1 | 100.0 +/- 0.0 | 100.0 +/- 0.1 | 100.0 +/- 0.0          |
| SEU biet truoc dap an | -           | 99.5 +/- 1.1 | 99.8 +/- 0.3  | 99.6 +/- 0.9  | 99.8 +/- 0.3           |

### SYN-VAR (sinh lai canh)

| Phuong phap           | NMI paper   | NMI           | NF1           | ARI           | Macro-F1 (Hungarian)   |
|:----------------------|:------------|:--------------|:--------------|:--------------|:-----------------------|
| DyG-MF                | -           | 68.0 +/- 1.4  | 62.5 +/- 8.3  | 63.8 +/- 2.0  | 73.5 +/- 3.2           |
| w/o TSMF              | -           | 68.4 +/- 1.8  | 66.8 +/- 9.1  | 64.9 +/- 2.1  | 75.2 +/- 2.9           |
| w/o BR                | -           | 67.8 +/- 1.1  | 62.9 +/- 6.5  | 63.6 +/- 1.6  | 73.7 +/- 2.8           |
| w/o SEU               | -           | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0          |
| SEU ngau nhien        | -           | 69.4 +/- 1.4  | 75.0 +/- 2.2  | 66.4 +/- 1.6  | 80.3 +/- 1.6           |
| SEU so voi t-1        | -           | 97.8 +/- 0.2  | 99.0 +/- 0.1  | 97.8 +/- 0.2  | 99.0 +/- 0.1           |
| SEU biet truoc dap an | -           | 97.8 +/- 0.9  | 98.9 +/- 0.6  | 97.7 +/- 1.1  | 98.9 +/- 0.6           |

`SEU biet truoc dap an` dung nhan that de chon nut, chi de chan doan can tren.

`SEU so voi t-1` la bien the cua nhom, khong phai Eq. 14: diem = do dich tam cum so voi snapshot truoc, khong dung nhan. Duoc chon tren seed validation sau khi thay Eq. 14 kem; dua vao K-means tren PPMI.

### SEU co tim dung nut doi cum khong?

| Dataset                 | Method         | Recall (%)    |
|:------------------------|:---------------|:--------------|
| SYN-FIX                 | DyG-MF         | 100.0 +/- 0.0 |
| SYN-FIX                 | SEU ngau nhien | 20.0 +/- 2.9  |
| SYN-FIX                 | SEU so voi t-1 | 100.0 +/- 0.0 |
| SYN-VAR                 | DyG-MF         | 86.0 +/- 0.2  |
| SYN-VAR                 | SEU ngau nhien | 19.8 +/- 2.7  |
| SYN-VAR                 | SEU so voi t-1 | 100.0 +/- 0.0 |
| SYN-FIX (gen_syn2)      | DyG-MF         | 100.0 +/- 0.0 |
| SYN-FIX (gen_syn2)      | SEU ngau nhien | 20.0 +/- 2.9  |
| SYN-FIX (gen_syn2)      | SEU so voi t-1 | 98.1 +/- 0.7  |
| SYN-FIX (sinh lai canh) | DyG-MF         | 69.8 +/- 3.4  |
| SYN-FIX (sinh lai canh) | SEU ngau nhien | 20.0 +/- 2.9  |
| SYN-FIX (sinh lai canh) | SEU so voi t-1 | 100.0 +/- 0.0 |
| SYN-VAR (sinh lai canh) | DyG-MF         | 51.0 +/- 3.3  |
| SYN-VAR (sinh lai canh) | SEU ngau nhien | 19.8 +/- 2.7  |
| SYN-VAR (sinh lai canh) | SEU so voi t-1 | 100.0 +/- 0.0 |

## 4. Do nhay

Khong dung de chon cau hinh.

| Dataset   | Setting                      | NMI          | NF1           | Recall        |
|:----------|:-----------------------------|:-------------|:--------------|:--------------|
| SYN-FIX   | Mac dinh                     | 99.8 +/- 0.5 | 99.9 +/- 0.1  | 100.0 +/- 0.0 |
| SYN-FIX   | PMI window 1                 | 99.4 +/- 0.6 | 99.8 +/- 0.2  | 100.0 +/- 0.0 |
| SYN-FIX   | Nut dong 16%                 | 90.6 +/- 2.1 | 97.0 +/- 0.7  | 92.6 +/- 1.6  |
| SYN-FIX   | Nut dong 25%                 | 99.5 +/- 1.0 | 99.9 +/- 0.3  | 100.0 +/- 0.0 |
| SYN-FIX   | Nut dong 30%                 | 99.9 +/- 0.2 | 100.0 +/- 0.1 | 100.0 +/- 0.0 |
| SYN-FIX   | SEU so voi t-1, nut dong 10% | 99.5 +/- 1.1 | 99.8 +/- 0.3  | 100.0 +/- 0.0 |
| SYN-FIX   | SEU so voi t-1, nut dong 13% | 99.5 +/- 1.1 | 99.8 +/- 0.3  | 100.0 +/- 0.0 |
| SYN-FIX   | SEU so voi t-1, nut dong 16% | 99.7 +/- 0.6 | 99.9 +/- 0.2  | 100.0 +/- 0.0 |
| SYN-VAR   | Mac dinh                     | 84.9 +/- 0.9 | 92.5 +/- 0.5  | 86.0 +/- 0.2  |
| SYN-VAR   | PMI window 1                 | 68.6 +/- 1.5 | 77.7 +/- 5.0  | 85.9 +/- 0.4  |
| SYN-VAR   | Nut dong 16%                 | 76.8 +/- 0.7 | 87.2 +/- 0.6  | 73.0 +/- 0.2  |
| SYN-VAR   | Nut dong 25%                 | 96.4 +/- 0.8 | 98.3 +/- 0.4  | 100.0 +/- 0.0 |
| SYN-VAR   | Nut dong 30%                 | 96.9 +/- 1.7 | 98.5 +/- 0.9  | 100.0 +/- 0.0 |
| SYN-VAR   | SEU so voi t-1, nut dong 10% | 88.9 +/- 1.7 | 93.1 +/- 1.2  | 80.8 +/- 0.4  |
| SYN-VAR   | SEU so voi t-1, nut dong 13% | 96.3 +/- 0.8 | 98.1 +/- 0.5  | 100.0 +/- 0.0 |
| SYN-VAR   | SEU so voi t-1, nut dong 16% | 96.6 +/- 1.2 | 98.2 +/- 0.6  | 100.0 +/- 0.0 |

Tren validation, NMI cua 12 cau hinh (r, beta) nam trong khoang 90.7 - 93.1.

### beta tren muc kho gen_syn2

| beta   | NMI validation (w/o SEU)   |
|:-------|:---------------------------|
| 0      | 88.1                       |
| 0.1    | 88.3                       |
| 1      | 87.5                       |
| 20     | 64.2                       |
| 100    | 28.1                       |

## 5. Cho paper khong ro va lua chon cua nhom

| Cho                    | Paper                                  | Lua chon                                                                       |
|:-----------------------|:---------------------------------------|:-------------------------------------------------------------------------------|
| Bac cua SYN            | Paper khong ghi                        | 13 canh trong cum + 3 canh ngoai cum; them muc kho hon theo gen_syn2.m         |
| Canh giua cac snapshot | Paper khong ghi; chi noi di chuyen nut | Giu canh cua nut khong doi cum; bao cao ca ban sinh lai toan bo nhu gen_syn2.m |
| Ti le nut dong         | Tot nhat trong khoang 16-20%, dung 16% | 20%; SYN-FIX can 18.75%, SYN-VAR can 25% de Eq. 14 du cho (H2)                 |
| So cum                 | Elbow                                  | Dung so cum that cho moi phuong phap                                           |
| Cong thuc tam Eq. 7    | He so khong khop Eq. 6                 | Dung nghiem dung cua Eq. 6                                                     |
| Cua so PMI             | Sec. 3 ung voi 1, dyesP.m goi 2        | Dung 2; do nhay voi 1 o muc 4                                                  |
| r, beta                | r=1000, beta=20 (do thi 30 nghin nut)  | Chon tren seed validation 100-102; gen_syn2 chon beta rieng                    |
| alpha                  | Paper khong ghi                        | Chon tren seed validation 100-102                                              |
| BR o buoc landmark     | Eq. 15 khong co BR                     | Ap dung BR cho ca landmark                                                     |

## 6. Gioi han

- Chua chay tren Green, arXiv, Dublin, Wikipedia, Flickr, Youtube day du, nen khong ket luan gi ve cac bo nay.
- NF1 theo cai dat cua thu vien cdlib (Rossetti), khong lam tron F1 ve hai chu so.
- Khong chay duoc ma MATLAB cua tac gia de doi chieu truc tiep.
- `dyesP.m` (ban goc 2023) khong cai Eq. 14: khong co so hang vi tri, va them vao tap nut dong cac nut co `realde ~= 0` xep hang ngoai 30. `realde` khong co tai lieu; co the la nut doi cum that, nhung chua xac nhan duoc.
