# BAO CAO KET QUA CAI DAT LAI DyG-MF

**Bai bao:** *Revisiting Dynamic Graph Clustering via Matrix Factorization* (WWW '25 / arXiv:2502.06117)

**Cau hinh da khoa:** r=32, beta=0.1, alpha=0.1, nut dong 16%; beta=20 cho gen_syn2, beta=0 cho Birth-Death. Chon tren seed validation 100-102 (Birth-Death: snapshot dau tien). Ket qua duoi day la seed test 0-4, thang 0-100, trung binh +/- do lech chuan giua cac seed.

Ban gop hai cach cai dat cua nhom: BR theo tung tap con va du lieu Birth-Death lay tu ban cua Tuan. `DyG-MF` dung dung 16% nut dong nhu paper; `DyG-MF (mu=20%)` la dau tren cua khoang 16-20% paper cho la tot nhat. Cach sinh canh SYN (giu canh cua nut khong doi cum) duoc chon SAU khi thay ket qua tren validation, roi xac nhan tren seed 200-209 (`results/hypotheses/report.md`); ban sinh lai toan bo canh duoc bao cao song song.

## 1. Reproduce va so sanh voi MF thuong

### SYN-FIX

| Phuong phap     | NMI paper   | NMI          | NF1           | ARI          | Macro-F1 (Hungarian)   |
|:----------------|:------------|:-------------|:--------------|:-------------|:-----------------------|
| DyG-MF          | 100         | 90.6 +/- 2.1 | 97.0 +/- 0.7  | 92.1 +/- 1.7 | 97.0 +/- 0.7           |
| DyG-MF (mu=20%) | -           | 99.6 +/- 0.9 | 99.9 +/- 0.3  | 99.7 +/- 0.8 | 99.9 +/- 0.3           |
| w/o SEU         | 99.8        | 99.9 +/- 0.2 | 100.0 +/- 0.1 | 99.9 +/- 0.2 | 100.0 +/- 0.1          |
| MF thuong       | -           | 98.7 +/- 1.0 | 98.6 +/- 1.3  | 97.9 +/- 1.8 | 98.1 +/- 2.0           |
| Spectral        | -           | 99.9 +/- 0.2 | 100.0 +/- 0.1 | 99.9 +/- 0.2 | 100.0 +/- 0.1          |

### SYN-VAR

| Phuong phap     | NMI paper   | NMI          | NF1          | ARI          | Macro-F1 (Hungarian)   |
|:----------------|:------------|:-------------|:-------------|:-------------|:-----------------------|
| DyG-MF          | 100         | 76.8 +/- 0.9 | 87.3 +/- 0.6 | 75.7 +/- 1.0 | 87.3 +/- 0.6           |
| DyG-MF (mu=20%) | -           | 85.0 +/- 0.9 | 92.5 +/- 0.5 | 84.8 +/- 1.0 | 92.5 +/- 0.5           |
| w/o SEU         | 96.5        | 99.5 +/- 0.3 | 99.8 +/- 0.1 | 99.5 +/- 0.3 | 99.8 +/- 0.1           |
| MF thuong       | -           | 98.5 +/- 0.7 | 96.3 +/- 2.2 | 97.3 +/- 1.2 | 97.6 +/- 1.3           |
| Spectral        | -           | 99.5 +/- 0.4 | 99.8 +/- 0.2 | 99.5 +/- 0.4 | 99.8 +/- 0.2           |

### Birth-Death

| Phuong phap     | NMI paper   | NMI           | NF1           | ARI           | Macro-F1 (Hungarian)   |
|:----------------|:------------|:--------------|:--------------|:--------------|:-----------------------|
| DyG-MF          | 99.9        | 71.8 +/- 0.4  | 77.6 +/- 1.7  | 59.8 +/- 0.3  | 80.7 +/- 0.3           |
| DyG-MF (mu=20%) | -           | 72.7 +/- 0.6  | 80.1 +/- 0.3  | 61.3 +/- 0.2  | 81.9 +/- 0.3           |
| w/o SEU         | 98.9        | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0          |
| MF thuong       | -           | 98.8 +/- 0.7  | 97.3 +/- 3.0  | 96.7 +/- 1.9  | 95.8 +/- 2.5           |
| Spectral        | -           | 81.8 +/- 0.0  | 72.3 +/- 0.0  | 75.3 +/- 0.0  | 72.3 +/- 0.0           |

### SYN-FIX (gen_syn2)

| Phuong phap     | NMI paper   | NMI          | NF1          | ARI          | Macro-F1 (Hungarian)   |
|:----------------|:------------|:-------------|:-------------|:-------------|:-----------------------|
| DyG-MF          | -           | 79.4 +/- 4.4 | 92.7 +/- 1.7 | 81.6 +/- 4.0 | 92.7 +/- 1.7           |
| DyG-MF (mu=20%) | -           | 83.4 +/- 4.1 | 94.3 +/- 1.6 | 85.4 +/- 3.9 | 94.3 +/- 1.6           |
| w/o SEU         | -           | 88.0 +/- 3.2 | 95.8 +/- 1.3 | 89.1 +/- 3.4 | 95.8 +/- 1.3           |
| MF thuong       | -           | 85.5 +/- 4.9 | 89.7 +/- 5.2 | 84.3 +/- 5.4 | 91.0 +/- 3.6           |
| Spectral        | -           | 93.1 +/- 1.6 | 97.7 +/- 0.6 | 94.0 +/- 1.5 | 97.7 +/- 0.6           |

### SYN-FIX (sinh lai canh)

| Phuong phap     | NMI paper   | NMI          | NF1           | ARI           | Macro-F1 (Hungarian)   |
|:----------------|:------------|:-------------|:--------------|:--------------|:-----------------------|
| DyG-MF          | -           | 68.5 +/- 1.3 | 88.3 +/- 0.8  | 71.4 +/- 1.6  | 88.3 +/- 0.8           |
| DyG-MF (mu=20%) | -           | 74.1 +/- 2.7 | 90.7 +/- 1.2  | 76.8 +/- 2.6  | 90.7 +/- 1.2           |
| w/o SEU         | -           | 99.9 +/- 0.1 | 100.0 +/- 0.0 | 100.0 +/- 0.1 | 100.0 +/- 0.0          |
| MF thuong       | -           | 99.3 +/- 1.0 | 99.3 +/- 1.2  | 99.0 +/- 1.6  | 99.1 +/- 1.6           |
| Spectral        | -           | 99.9 +/- 0.1 | 100.0 +/- 0.0 | 100.0 +/- 0.1 | 100.0 +/- 0.0          |

### SYN-VAR (sinh lai canh)

| Phuong phap     | NMI paper   | NMI           | NF1           | ARI           | Macro-F1 (Hungarian)   |
|:----------------|:------------|:--------------|:--------------|:--------------|:-----------------------|
| DyG-MF          | -           | 65.8 +/- 0.8  | 51.8 +/- 6.0  | 60.6 +/- 1.2  | 69.4 +/- 2.7           |
| DyG-MF (mu=20%) | -           | 67.8 +/- 1.1  | 62.9 +/- 6.5  | 63.6 +/- 1.6  | 73.7 +/- 2.8           |
| w/o SEU         | -           | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0          |
| MF thuong       | -           | 99.5 +/- 0.5  | 98.1 +/- 2.0  | 98.8 +/- 1.1  | 98.6 +/- 1.3           |
| Spectral        | -           | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0          |

### SYN-FIX (gen_syn2, sinh lai canh)

| Phuong phap     | NMI paper   | NMI          | NF1          | ARI          | Macro-F1 (Hungarian)   |
|:----------------|:------------|:-------------|:-------------|:-------------|:-----------------------|
| DyG-MF          | -           | 43.2 +/- 4.4 | 71.5 +/- 4.6 | 43.8 +/- 5.0 | 72.4 +/- 3.5           |
| DyG-MF (mu=20%) | -           | 46.2 +/- 4.3 | 74.4 +/- 3.6 | 46.9 +/- 4.4 | 74.8 +/- 2.9           |
| w/o SEU         | -           | 88.0 +/- 2.5 | 94.9 +/- 3.1 | 89.0 +/- 3.0 | 95.3 +/- 2.1           |
| MF thuong       | -           | 88.9 +/- 4.2 | 94.7 +/- 3.4 | 89.1 +/- 4.7 | 95.0 +/- 2.8           |
| Spectral        | -           | 92.9 +/- 1.4 | 97.7 +/- 0.5 | 93.9 +/- 1.2 | 97.7 +/- 0.5           |

- `Spectral`: chay tung snapshot, cho biet do kho cua du lieu.

### NMI cua DyG-MF theo snapshot

| Dataset                           | 0     | 1    | 2    | 3    | 4    | 5    | 6    | 7    | 8    | 9    |
|:----------------------------------|:------|:-----|:-----|:-----|:-----|:-----|:-----|:-----|:-----|:-----|
| SYN-FIX                           | 99.5  | 98.5 | 94.5 | 92.5 | 89.0 | 87.5 | 87.3 | 86.5 | 84.6 | 86.4 |
| SYN-VAR                           | 100.0 | 85.8 | 76.1 | 70.4 | 73.4 | 73.6 | 65.2 | 66.5 | 73.8 | 82.9 |
| Birth-Death                       | 100.0 | 91.4 | 86.0 | 80.5 | 77.1 | 68.5 | 56.5 | 54.4 | 52.9 | 51.2 |
| SYN-FIX (gen_syn2)                | 89.9  | 86.9 | 83.8 | 81.8 | 79.0 | 76.2 | 76.5 | 74.9 | 72.4 | 72.7 |
| SYN-FIX (sinh lai canh)           | 99.5  | 89.1 | 77.1 | 68.9 | 65.0 | 61.3 | 60.6 | 56.6 | 52.5 | 54.6 |
| SYN-VAR (sinh lai canh)           | 100.0 | 77.8 | 61.1 | 50.8 | 54.8 | 55.6 | 47.5 | 55.0 | 69.1 | 85.9 |
| SYN-FIX (gen_syn2, sinh lai canh) | 89.9  | 73.4 | 56.3 | 46.3 | 34.4 | 33.3 | 28.7 | 27.2 | 21.1 | 21.7 |

## 2. Thoi gian theo so nut

Giay moi buoc tu snapshot thu hai (trung vi 3 lan do, T=3). `s`: so tap con cua TSMF.

| Phuong phap   | N=128            | N=512            | N=2048            |
|:--------------|:-----------------|:-----------------|:------------------|
| DyG-MF        | 0.102s (NMI 98)  | 0.287s (NMI 99)  | 3.903s (NMI 100)  |
| DyG-MF (s=8)  | 0.231s (NMI 98)  | 1.035s (NMI 99)  | 17.298s (NMI 99)  |
| w/o TSMF      | 0.079s (NMI 98)  | 0.204s (NMI 98)  | 2.521s (NMI 100)  |
| w/o SEU       | 0.182s (NMI 100) | 1.230s (NMI 99)  | 25.446s (NMI 100) |
| MF thuong     | 0.010s (NMI 100) | 0.047s (NMI 100) | 0.898s (NMI 100)  |

### TSMF rieng so voi MF toan ma tran

Cung ham muc tieu va cach giai, tat SEU, BR va lam muot; chi khac buoc chia khoi. NMI tren seed test:

| Dataset                           | TSMF          | TSMF (s=8)    | MF toan ma tran   |
|:----------------------------------|:--------------|:--------------|:------------------|
| SYN-FIX                           | 99.9 +/- 0.2  | 99.9 +/- 0.2  | 99.8 +/- 0.3      |
| SYN-VAR                           | 99.5 +/- 0.3  | 99.5 +/- 0.4  | 99.6 +/- 0.2      |
| Birth-Death                       | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 98.3 +/- 0.9      |
| SYN-FIX (gen_syn2)                | 88.1 +/- 2.7  | 87.4 +/- 1.3  | 89.3 +/- 2.3      |
| SYN-FIX (sinh lai canh)           | 99.9 +/- 0.1  | 99.9 +/- 0.1  | 99.9 +/- 0.1      |
| SYN-VAR (sinh lai canh)           | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0     |
| SYN-FIX (gen_syn2, sinh lai canh) | 88.0 +/- 1.5  | 88.1 +/- 0.9  | 89.6 +/- 2.3      |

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
| DyG-MF                | 100         | 90.6 +/- 2.1 | 97.0 +/- 0.7  | 92.1 +/- 1.7 | 97.0 +/- 0.7           |
| DyG-MF (mu=20%)       | -           | 99.6 +/- 0.9 | 99.9 +/- 0.3  | 99.7 +/- 0.8 | 99.9 +/- 0.3           |
| w/o TSMF              | 100         | 90.7 +/- 2.2 | 97.0 +/- 0.7  | 92.2 +/- 1.7 | 97.0 +/- 0.7           |
| w/o BR                | 99.0        | 90.6 +/- 2.1 | 97.0 +/- 0.7  | 92.1 +/- 1.7 | 97.0 +/- 0.7           |
| w/o SEU               | 99.8        | 99.9 +/- 0.2 | 100.0 +/- 0.1 | 99.9 +/- 0.2 | 100.0 +/- 0.1          |
| SEU ngau nhien        | -           | 54.7 +/- 1.8 | 81.4 +/- 1.2  | 57.4 +/- 2.2 | 81.4 +/- 1.2           |
| Eq. 14 chuan hoa      | -           | 90.5 +/- 1.0 | 96.9 +/- 0.4  | 91.8 +/- 0.9 | 96.9 +/- 0.4           |
| SEU so voi t-1        | -           | 99.7 +/- 0.6 | 99.9 +/- 0.2  | 99.8 +/- 0.5 | 99.9 +/- 0.2           |
| SEU biet truoc dap an | -           | 99.5 +/- 1.1 | 99.8 +/- 0.3  | 99.6 +/- 0.9 | 99.8 +/- 0.3           |
| BR tren toan bo C     | -           | 90.6 +/- 2.1 | 97.0 +/- 0.7  | 92.1 +/- 1.7 | 97.0 +/- 0.7           |

### SYN-VAR

| Phuong phap           | NMI paper   | NMI          | NF1          | ARI          | Macro-F1 (Hungarian)   |
|:----------------------|:------------|:-------------|:-------------|:-------------|:-----------------------|
| DyG-MF                | 100         | 76.8 +/- 0.9 | 87.3 +/- 0.6 | 75.7 +/- 1.0 | 87.3 +/- 0.6           |
| DyG-MF (mu=20%)       | -           | 85.0 +/- 0.9 | 92.5 +/- 0.5 | 84.8 +/- 1.0 | 92.5 +/- 0.5           |
| w/o TSMF              | 100         | 76.9 +/- 1.4 | 87.4 +/- 1.6 | 75.7 +/- 2.4 | 87.4 +/- 1.6           |
| w/o BR                | 88.9        | 76.8 +/- 0.9 | 87.3 +/- 0.6 | 75.8 +/- 1.0 | 87.3 +/- 0.6           |
| w/o SEU               | 96.5        | 99.5 +/- 0.3 | 99.8 +/- 0.1 | 99.5 +/- 0.3 | 99.8 +/- 0.1           |
| SEU ngau nhien        | -           | 65.9 +/- 0.6 | 67.8 +/- 3.9 | 61.9 +/- 1.0 | 75.6 +/- 1.8           |
| Eq. 14 chuan hoa      | -           | 77.0 +/- 2.2 | 84.2 +/- 3.1 | 75.2 +/- 2.4 | 85.7 +/- 1.9           |
| SEU so voi t-1        | -           | 96.4 +/- 1.1 | 98.2 +/- 0.6 | 96.3 +/- 1.3 | 98.2 +/- 0.6           |
| SEU biet truoc dap an | -           | 96.2 +/- 1.0 | 98.0 +/- 0.5 | 96.0 +/- 1.1 | 98.0 +/- 0.5           |
| BR tren toan bo C     | -           | 76.8 +/- 0.9 | 87.3 +/- 0.6 | 75.7 +/- 1.0 | 87.3 +/- 0.6           |

### Birth-Death

| Phuong phap           | NMI paper   | NMI           | NF1           | ARI           | Macro-F1 (Hungarian)   |
|:----------------------|:------------|:--------------|:--------------|:--------------|:-----------------------|
| DyG-MF                | 99.9        | 71.8 +/- 0.4  | 77.6 +/- 1.7  | 59.8 +/- 0.3  | 80.7 +/- 0.3           |
| DyG-MF (mu=20%)       | -           | 72.7 +/- 0.6  | 80.1 +/- 0.3  | 61.3 +/- 0.2  | 81.9 +/- 0.3           |
| w/o TSMF              | 99.9        | 68.8 +/- 0.7  | 73.5 +/- 5.4  | 58.3 +/- 2.0  | 77.0 +/- 2.6           |
| w/o BR                | 97.3        | 71.8 +/- 0.4  | 77.6 +/- 1.7  | 59.8 +/- 0.3  | 80.7 +/- 0.3           |
| w/o SEU               | 98.9        | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0          |
| SEU ngau nhien        | -           | 76.9 +/- 0.8  | 86.1 +/- 0.4  | 68.3 +/- 0.4  | 86.1 +/- 0.4           |
| Eq. 14 chuan hoa      | -           | 81.6 +/- 0.5  | 85.8 +/- 1.2  | 74.4 +/- 0.2  | 86.5 +/- 0.2           |
| SEU so voi t-1        | -           | 91.8 +/- 0.4  | 93.2 +/- 0.5  | 87.6 +/- 0.5  | 93.2 +/- 0.5           |
| SEU biet truoc dap an | -           | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0          |
| BR tren toan bo C     | -           | 71.8 +/- 0.4  | 77.6 +/- 1.7  | 59.8 +/- 0.3  | 80.7 +/- 0.3           |

### SYN-FIX (gen_syn2)

| Phuong phap           | NMI paper   | NMI           | NF1           | ARI           | Macro-F1 (Hungarian)   |
|:----------------------|:------------|:--------------|:--------------|:--------------|:-----------------------|
| DyG-MF                | -           | 79.4 +/- 4.4  | 92.7 +/- 1.7  | 81.6 +/- 4.0  | 92.7 +/- 1.7           |
| DyG-MF (mu=20%)       | -           | 83.4 +/- 4.1  | 94.3 +/- 1.6  | 85.4 +/- 3.9  | 94.3 +/- 1.6           |
| w/o TSMF              | -           | 86.6 +/- 3.9  | 95.4 +/- 1.4  | 88.2 +/- 3.6  | 95.4 +/- 1.4           |
| w/o BR                | -           | 80.0 +/- 4.6  | 93.0 +/- 1.7  | 82.2 +/- 4.2  | 93.0 +/- 1.7           |
| w/o SEU               | -           | 88.0 +/- 3.2  | 95.8 +/- 1.3  | 89.1 +/- 3.4  | 95.8 +/- 1.3           |
| SEU ngau nhien        | -           | 44.8 +/- 5.9  | 72.0 +/- 8.8  | 45.8 +/- 7.1  | 73.6 +/- 5.9           |
| Eq. 14 chuan hoa      | -           | 76.3 +/- 7.6  | 91.4 +/- 2.9  | 78.5 +/- 7.0  | 91.4 +/- 2.9           |
| SEU so voi t-1        | -           | 84.2 +/- 4.6  | 94.5 +/- 1.8  | 85.9 +/- 4.4  | 94.5 +/- 1.8           |
| SEU biet truoc dap an | -           | 83.9 +/- 6.9  | 94.5 +/- 2.5  | 85.8 +/- 6.4  | 94.5 +/- 2.5           |
| BR tren toan bo C     | -           | 61.3 +/- 15.7 | 76.8 +/- 17.0 | 59.5 +/- 20.2 | 77.1 +/- 17.9          |

### SYN-FIX (sinh lai canh)

| Phuong phap           | NMI paper   | NMI          | NF1           | ARI           | Macro-F1 (Hungarian)   |
|:----------------------|:------------|:-------------|:--------------|:--------------|:-----------------------|
| DyG-MF                | -           | 68.5 +/- 1.3 | 88.3 +/- 0.8  | 71.4 +/- 1.6  | 88.3 +/- 0.8           |
| DyG-MF (mu=20%)       | -           | 74.1 +/- 2.7 | 90.7 +/- 1.2  | 76.8 +/- 2.6  | 90.7 +/- 1.2           |
| w/o TSMF              | -           | 68.5 +/- 1.3 | 88.3 +/- 0.7  | 71.4 +/- 1.6  | 88.3 +/- 0.7           |
| w/o BR                | -           | 68.5 +/- 1.3 | 88.3 +/- 0.8  | 71.4 +/- 1.6  | 88.3 +/- 0.8           |
| w/o SEU               | -           | 99.9 +/- 0.1 | 100.0 +/- 0.0 | 100.0 +/- 0.1 | 100.0 +/- 0.0          |
| SEU ngau nhien        | -           | 55.1 +/- 1.6 | 81.7 +/- 1.0  | 57.8 +/- 2.0  | 81.7 +/- 1.0           |
| Eq. 14 chuan hoa      | -           | 91.7 +/- 2.6 | 97.2 +/- 0.9  | 92.8 +/- 2.3  | 97.2 +/- 0.9           |
| SEU so voi t-1        | -           | 99.9 +/- 0.1 | 100.0 +/- 0.0 | 100.0 +/- 0.1 | 100.0 +/- 0.0          |
| SEU biet truoc dap an | -           | 99.5 +/- 1.1 | 99.8 +/- 0.3  | 99.6 +/- 0.9  | 99.8 +/- 0.3           |
| BR tren toan bo C     | -           | 68.5 +/- 1.3 | 88.3 +/- 0.8  | 71.4 +/- 1.6  | 88.3 +/- 0.8           |

### SYN-VAR (sinh lai canh)

| Phuong phap           | NMI paper   | NMI           | NF1           | ARI           | Macro-F1 (Hungarian)   |
|:----------------------|:------------|:--------------|:--------------|:--------------|:-----------------------|
| DyG-MF                | -           | 65.8 +/- 0.8  | 51.8 +/- 6.0  | 60.6 +/- 1.2  | 69.4 +/- 2.7           |
| DyG-MF (mu=20%)       | -           | 67.8 +/- 1.1  | 62.9 +/- 6.5  | 63.6 +/- 1.6  | 73.7 +/- 2.8           |
| w/o TSMF              | -           | 65.9 +/- 0.9  | 53.4 +/- 5.1  | 61.2 +/- 1.0  | 69.7 +/- 1.5           |
| w/o BR                | -           | 65.8 +/- 0.7  | 51.9 +/- 6.0  | 60.6 +/- 1.2  | 69.4 +/- 2.7           |
| w/o SEU               | -           | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0          |
| SEU ngau nhien        | -           | 66.7 +/- 1.2  | 71.0 +/- 2.4  | 63.3 +/- 1.4  | 77.0 +/- 0.9           |
| Eq. 14 chuan hoa      | -           | 74.7 +/- 1.9  | 77.2 +/- 4.4  | 70.8 +/- 2.3  | 80.2 +/- 2.2           |
| SEU so voi t-1        | -           | 97.4 +/- 0.5  | 98.7 +/- 0.3  | 97.3 +/- 0.6  | 98.7 +/- 0.3           |
| SEU biet truoc dap an | -           | 97.6 +/- 0.6  | 98.8 +/- 0.4  | 97.6 +/- 0.8  | 98.8 +/- 0.4           |
| BR tren toan bo C     | -           | 65.8 +/- 0.8  | 52.1 +/- 6.0  | 60.6 +/- 1.2  | 69.4 +/- 2.7           |

### SYN-FIX (gen_syn2, sinh lai canh)

| Phuong phap           | NMI paper   | NMI           | NF1           | ARI           | Macro-F1 (Hungarian)   |
|:----------------------|:------------|:--------------|:--------------|:--------------|:-----------------------|
| DyG-MF                | -           | 43.2 +/- 4.4  | 71.5 +/- 4.6  | 43.8 +/- 5.0  | 72.4 +/- 3.5           |
| DyG-MF (mu=20%)       | -           | 46.2 +/- 4.3  | 74.4 +/- 3.6  | 46.9 +/- 4.4  | 74.8 +/- 2.9           |
| w/o TSMF              | -           | 46.6 +/- 2.9  | 76.0 +/- 2.0  | 47.7 +/- 3.5  | 76.0 +/- 2.0           |
| w/o BR                | -           | 43.6 +/- 3.7  | 71.5 +/- 3.1  | 44.4 +/- 4.2  | 72.3 +/- 3.0           |
| w/o SEU               | -           | 88.0 +/- 2.5  | 94.9 +/- 3.1  | 89.0 +/- 3.0  | 95.3 +/- 2.1           |
| SEU ngau nhien        | -           | 42.3 +/- 5.6  | 71.2 +/- 6.2  | 43.1 +/- 6.7  | 71.7 +/- 5.6           |
| Eq. 14 chuan hoa      | -           | 73.9 +/- 5.2  | 90.5 +/- 2.3  | 76.4 +/- 5.3  | 90.5 +/- 2.3           |
| SEU so voi t-1        | -           | 91.5 +/- 2.6  | 97.2 +/- 0.8  | 92.7 +/- 2.2  | 97.2 +/- 0.8           |
| SEU biet truoc dap an | -           | 90.1 +/- 5.2  | 96.7 +/- 1.8  | 91.5 +/- 4.6  | 96.7 +/- 1.8           |
| BR tren toan bo C     | -           | 32.1 +/- 11.3 | 57.2 +/- 13.7 | 30.5 +/- 13.4 | 60.3 +/- 12.5          |

`SEU biet truoc dap an` dung nhan that de chon nut, chi de chan doan can tren.

`SEU so voi t-1` la bien the cua nhom, khong phai Eq. 14: diem = do dich tam cum so voi snapshot truoc, khong dung nhan. Duoc chon tren seed validation cua SYN sau khi thay Eq. 14 kem; dua vao K-means tren PPMI.

`Eq. 14 chuan hoa` (cach cua Tuan) chia moi so hang cho trung binh cua no truoc khi cong. `BR tren toan bo C` la cach tinh BR truoc khi gop.

### SEU co tim dung nut doi cum khong?

| Dataset                           | Method                | Recall (%)    |
|:----------------------------------|:----------------------|:--------------|
| SYN-FIX                           | DyG-MF                | 92.6 +/- 1.6  |
| SYN-FIX                           | DyG-MF (mu=20%)       | 100.0 +/- 0.0 |
| SYN-FIX                           | w/o TSMF              | 92.6 +/- 1.6  |
| SYN-FIX                           | w/o BR                | 92.6 +/- 1.6  |
| SYN-FIX                           | w/o SEU               | 100.0 +/- 0.0 |
| SYN-FIX                           | SEU ngau nhien        | 16.3 +/- 1.8  |
| SYN-FIX                           | Eq. 14 chuan hoa      | 91.9 +/- 1.5  |
| SYN-FIX                           | SEU so voi t-1        | 100.0 +/- 0.0 |
| SYN-FIX                           | SEU biet truoc dap an | 100.0 +/- 0.0 |
| SYN-FIX                           | BR tren toan bo C     | 92.6 +/- 1.6  |
| SYN-VAR                           | DyG-MF                | 73.0 +/- 0.2  |
| SYN-VAR                           | DyG-MF (mu=20%)       | 86.0 +/- 0.2  |
| SYN-VAR                           | w/o TSMF              | 73.0 +/- 0.2  |
| SYN-VAR                           | w/o BR                | 73.0 +/- 0.2  |
| SYN-VAR                           | w/o SEU               | 100.0 +/- 0.0 |
| SYN-VAR                           | SEU ngau nhien        | 15.5 +/- 2.5  |
| SYN-VAR                           | Eq. 14 chuan hoa      | 73.0 +/- 0.3  |
| SYN-VAR                           | SEU so voi t-1        | 100.0 +/- 0.0 |
| SYN-VAR                           | SEU biet truoc dap an | 100.0 +/- 0.0 |
| SYN-VAR                           | BR tren toan bo C     | 73.0 +/- 0.2  |
| Birth-Death                       | DyG-MF                | 19.3 +/- 0.1  |
| Birth-Death                       | DyG-MF (mu=20%)       | 24.5 +/- 0.1  |
| Birth-Death                       | w/o TSMF              | 19.3 +/- 0.1  |
| Birth-Death                       | w/o BR                | 19.3 +/- 0.1  |
| Birth-Death                       | w/o SEU               | 100.0 +/- 0.0 |
| Birth-Death                       | SEU ngau nhien        | 15.3 +/- 1.5  |
| Birth-Death                       | Eq. 14 chuan hoa      | 54.6 +/- 2.2  |
| Birth-Death                       | SEU so voi t-1        | 80.1 +/- 0.5  |
| Birth-Death                       | SEU biet truoc dap an | 100.0 +/- 0.0 |
| Birth-Death                       | BR tren toan bo C     | 19.3 +/- 0.1  |
| SYN-FIX (gen_syn2)                | DyG-MF                | 93.9 +/- 1.8  |
| SYN-FIX (gen_syn2)                | DyG-MF (mu=20%)       | 100.0 +/- 0.0 |
| SYN-FIX (gen_syn2)                | w/o TSMF              | 93.9 +/- 1.8  |
| SYN-FIX (gen_syn2)                | w/o BR                | 93.9 +/- 1.8  |
| SYN-FIX (gen_syn2)                | w/o SEU               | 100.0 +/- 0.0 |
| SYN-FIX (gen_syn2)                | SEU ngau nhien        | 16.3 +/- 1.8  |
| SYN-FIX (gen_syn2)                | Eq. 14 chuan hoa      | 89.6 +/- 2.4  |
| SYN-FIX (gen_syn2)                | SEU so voi t-1        | 98.0 +/- 0.8  |
| SYN-FIX (gen_syn2)                | SEU biet truoc dap an | 100.0 +/- 0.0 |
| SYN-FIX (gen_syn2)                | BR tren toan bo C     | 93.9 +/- 1.8  |
| SYN-FIX (sinh lai canh)           | DyG-MF                | 63.9 +/- 2.4  |
| SYN-FIX (sinh lai canh)           | DyG-MF (mu=20%)       | 69.8 +/- 3.4  |
| SYN-FIX (sinh lai canh)           | w/o TSMF              | 63.9 +/- 2.4  |
| SYN-FIX (sinh lai canh)           | w/o BR                | 63.9 +/- 2.4  |
| SYN-FIX (sinh lai canh)           | w/o SEU               | 100.0 +/- 0.0 |
| SYN-FIX (sinh lai canh)           | SEU ngau nhien        | 16.3 +/- 1.8  |
| SYN-FIX (sinh lai canh)           | Eq. 14 chuan hoa      | 92.2 +/- 2.5  |
| SYN-FIX (sinh lai canh)           | SEU so voi t-1        | 100.0 +/- 0.0 |
| SYN-FIX (sinh lai canh)           | SEU biet truoc dap an | 100.0 +/- 0.0 |
| SYN-FIX (sinh lai canh)           | BR tren toan bo C     | 63.9 +/- 2.4  |
| SYN-VAR (sinh lai canh)           | DyG-MF                | 45.0 +/- 3.4  |
| SYN-VAR (sinh lai canh)           | DyG-MF (mu=20%)       | 51.0 +/- 3.3  |
| SYN-VAR (sinh lai canh)           | w/o TSMF              | 45.0 +/- 3.4  |
| SYN-VAR (sinh lai canh)           | w/o BR                | 45.0 +/- 3.4  |
| SYN-VAR (sinh lai canh)           | w/o SEU               | 100.0 +/- 0.0 |
| SYN-VAR (sinh lai canh)           | SEU ngau nhien        | 15.5 +/- 2.5  |
| SYN-VAR (sinh lai canh)           | Eq. 14 chuan hoa      | 73.0 +/- 0.0  |
| SYN-VAR (sinh lai canh)           | SEU so voi t-1        | 100.0 +/- 0.0 |
| SYN-VAR (sinh lai canh)           | SEU biet truoc dap an | 100.0 +/- 0.0 |
| SYN-VAR (sinh lai canh)           | BR tren toan bo C     | 45.0 +/- 3.4  |
| SYN-FIX (gen_syn2, sinh lai canh) | DyG-MF                | 33.7 +/- 3.2  |
| SYN-FIX (gen_syn2, sinh lai canh) | DyG-MF (mu=20%)       | 40.0 +/- 3.2  |
| SYN-FIX (gen_syn2, sinh lai canh) | w/o TSMF              | 33.7 +/- 3.2  |
| SYN-FIX (gen_syn2, sinh lai canh) | w/o BR                | 33.7 +/- 3.2  |
| SYN-FIX (gen_syn2, sinh lai canh) | w/o SEU               | 100.0 +/- 0.0 |
| SYN-FIX (gen_syn2, sinh lai canh) | SEU ngau nhien        | 16.3 +/- 1.8  |
| SYN-FIX (gen_syn2, sinh lai canh) | Eq. 14 chuan hoa      | 83.7 +/- 6.1  |
| SYN-FIX (gen_syn2, sinh lai canh) | SEU so voi t-1        | 98.9 +/- 1.0  |
| SYN-FIX (gen_syn2, sinh lai canh) | SEU biet truoc dap an | 100.0 +/- 0.0 |
| SYN-FIX (gen_syn2, sinh lai canh) | BR tren toan bo C     | 33.7 +/- 3.2  |

## 4. Do nhay

Khong dung de chon cau hinh.

| Dataset     | Setting                      | NMI          | NF1           | Recall        |
|:------------|:-----------------------------|:-------------|:--------------|:--------------|
| SYN-FIX     | PMI window 1                 | 90.1 +/- 2.0 | 96.9 +/- 0.6  | 92.6 +/- 1.6  |
| SYN-FIX     | Eq. 14, nut dong 16%         | 90.6 +/- 2.1 | 97.0 +/- 0.7  | 92.6 +/- 1.6  |
| SYN-FIX     | Eq. 14, nut dong 20%         | 99.6 +/- 0.9 | 99.9 +/- 0.3  | 100.0 +/- 0.0 |
| SYN-FIX     | Eq. 14, nut dong 25%         | 99.5 +/- 1.0 | 99.9 +/- 0.3  | 100.0 +/- 0.0 |
| SYN-FIX     | Eq. 14, nut dong 30%         | 99.9 +/- 0.2 | 100.0 +/- 0.1 | 100.0 +/- 0.0 |
| SYN-FIX     | SEU so voi t-1, nut dong 10% | 99.5 +/- 1.1 | 99.8 +/- 0.3  | 100.0 +/- 0.0 |
| SYN-FIX     | SEU so voi t-1, nut dong 13% | 99.5 +/- 1.1 | 99.8 +/- 0.3  | 100.0 +/- 0.0 |
| SYN-FIX     | SEU so voi t-1, nut dong 16% | 99.7 +/- 0.6 | 99.9 +/- 0.2  | 100.0 +/- 0.0 |
| SYN-FIX     | SEU so voi t-1, nut dong 20% | 99.7 +/- 0.6 | 99.9 +/- 0.2  | 100.0 +/- 0.0 |
| SYN-VAR     | PMI window 1                 | 62.6 +/- 1.8 | 66.9 +/- 8.3  | 73.4 +/- 0.3  |
| SYN-VAR     | Eq. 14, nut dong 16%         | 76.8 +/- 0.9 | 87.3 +/- 0.6  | 73.0 +/- 0.2  |
| SYN-VAR     | Eq. 14, nut dong 20%         | 85.0 +/- 0.9 | 92.5 +/- 0.5  | 86.0 +/- 0.2  |
| SYN-VAR     | Eq. 14, nut dong 25%         | 96.3 +/- 0.7 | 98.2 +/- 0.3  | 100.0 +/- 0.0 |
| SYN-VAR     | Eq. 14, nut dong 30%         | 96.8 +/- 1.5 | 98.5 +/- 0.8  | 100.0 +/- 0.0 |
| SYN-VAR     | SEU so voi t-1, nut dong 10% | 88.9 +/- 1.3 | 93.0 +/- 1.1  | 80.8 +/- 0.4  |
| SYN-VAR     | SEU so voi t-1, nut dong 13% | 96.1 +/- 0.8 | 98.0 +/- 0.5  | 100.0 +/- 0.0 |
| SYN-VAR     | SEU so voi t-1, nut dong 16% | 96.4 +/- 1.1 | 98.2 +/- 0.6  | 100.0 +/- 0.0 |
| SYN-VAR     | SEU so voi t-1, nut dong 20% | 96.8 +/- 1.1 | 98.4 +/- 0.7  | 100.0 +/- 0.0 |
| Birth-Death | PMI window 1                 | 43.3 +/- 3.0 | 55.8 +/- 3.9  | 19.8 +/- 0.2  |
| Birth-Death | Eq. 14, nut dong 16%         | 71.8 +/- 0.4 | 77.6 +/- 1.7  | 19.3 +/- 0.1  |
| Birth-Death | Eq. 14, nut dong 20%         | 72.7 +/- 0.6 | 80.1 +/- 0.3  | 24.5 +/- 0.1  |
| Birth-Death | Eq. 14, nut dong 25%         | 74.3 +/- 0.4 | 83.9 +/- 0.1  | 30.3 +/- 0.2  |
| Birth-Death | Eq. 14, nut dong 30%         | 76.0 +/- 0.5 | 85.2 +/- 0.1  | 36.8 +/- 0.0  |
| Birth-Death | SEU so voi t-1, nut dong 10% | 89.3 +/- 0.5 | 86.7 +/- 1.9  | 73.5 +/- 0.6  |
| Birth-Death | SEU so voi t-1, nut dong 13% | 89.9 +/- 0.2 | 89.5 +/- 1.1  | 76.9 +/- 0.5  |
| Birth-Death | SEU so voi t-1, nut dong 16% | 91.8 +/- 0.4 | 93.2 +/- 0.5  | 80.1 +/- 0.5  |
| Birth-Death | SEU so voi t-1, nut dong 20% | 94.1 +/- 0.4 | 96.2 +/- 0.4  | 84.2 +/- 0.5  |

Tren validation, NMI cua 12 cau hinh (r, beta) nam trong khoang 82.5 - 84.5.

### beta cho gen_syn2 (w/o SEU)

| beta   | NMI validation   |
|:-------|:-----------------|
| 0      | 88.1             |
| 0.1    | 87.9             |
| 1      | 88.3             |
| 20     | 88.6             |
| 100    | 87.8             |

### beta cho Birth-Death (snapshot dau tien)

| beta   | NMI validation   |
|:-------|:-----------------|
| 0      | 100.0            |
| 0.1    | 100.0            |
| 1      | 100.0            |
| 20     | 100.0            |
| 100    | 100.0            |

beta duoc chon cho Birth-Death la 0, nen o do `DyG-MF` va `w/o BR` la mot.

## 5. Cho paper khong ro va lua chon cua nhom

| Cho                    | Paper                                          | Lua chon                                                                       |
|:-----------------------|:-----------------------------------------------|:-------------------------------------------------------------------------------|
| Bac cua SYN            | Paper khong ghi                                | 13 canh trong cum + 3 canh ngoai cum; them muc kho hon theo gen_syn2.m         |
| Canh giua cac snapshot | Paper khong ghi; chi noi di chuyen nut         | Giu canh cua nut khong doi cum; bao cao ca ban sinh lai toan bo nhu gen_syn2.m |
| Ti le nut dong         | Tot nhat trong khoang 16-20%, dung 16%         | 16%, kem dong 20%; SYN-FIX can 18.75%, SYN-VAR can 25% de Eq. 14 du cho (H2)   |
| So cum                 | Elbow                                          | Dung so cum that cho moi phuong phap                                           |
| Cong thuc tam Eq. 7    | He so khong khop Eq. 6                         | Dung nghiem dung cua Eq. 6                                                     |
| Cua so PMI             | Sec. 3 ung voi 1, dyesP.m goi 2                | Dung 2; do nhay voi 1 o muc 4                                                  |
| r, beta                | r=1000, beta=20 (do thi 30 nghin nut)          | Chon tren seed validation 100-102; gen_syn2 va Birth-Death chon beta rieng     |
| alpha                  | Paper khong ghi                                | Chon tren seed validation 100-102                                              |
| BR                     | Tung tap con (Eq. 13); khong dinh nghia ro S^i | Do thi nut-landmark P^i cua tung tap con, giong dyesP.m; landmark khong co BR  |
| So tap con s           | 1 cho SYN, 50 cho do thi lon                   | 1 cho SYN, 10 cho Birth-Death                                                  |
| Nut khong co canh      | Paper khong ghi                                | Khong tinh vao landmark va ngan sach nut dong, giu embedding cu                |

## 6. Gioi han

- Birth-Death la tap con 2394 nut; chua chay Green day du, arXiv, Dublin, Wikipedia, Flickr, Youtube, nen khong ket luan gi ve cac bo nay.
- NF1 theo cai dat cua thu vien cdlib (Rossetti), khong lam tron F1 ve hai chu so.
- Khong chay duoc ma MATLAB cua tac gia de doi chieu truc tiep.
- `dyesP.m` (ban goc 2023) khong cai Eq. 14: khong co so hang vi tri, va them vao tap nut dong cac nut co `realde ~= 0` xep hang ngoai 30. `realde` khong co tai lieu; co the la nut doi cum that, nhung chua xac nhan duoc.
