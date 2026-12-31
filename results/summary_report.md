# BAO CAO KET QUA CAI DAT LAI DyG-MF

**Bai bao:** *Revisiting Dynamic Graph Clustering via Matrix Factorization* (WWW '25 / arXiv:2502.06117)

**Cau hinh da khoa:** r=32, beta=20, alpha=0.1, nut dong 16%, BR `subset_c`, dung chung cho moi bo. beta va ti le nut dong theo paper; r chon tren seed validation 100-102. Ket qua duoi day la seed test 0-4, thang 0-100, trung binh +/- do lech chuan giua cac seed.

Ban gop hai cach cai dat cua nhom: BR theo tung tap con va du lieu Birth-Death lay tu ban cua Tuan. `DyG-MF` dung dung 16% nut dong nhu paper; `DyG-MF (mu=20%)` la dau tren cua khoang 16-20% paper cho la tot nhat. Cach sinh canh SYN (giu canh cua nut khong doi cum) duoc chon SAU khi thay ket qua tren validation, roi xac nhan tren seed 200-209 (`results/hypotheses/report.md`); ban sinh lai toan bo canh duoc bao cao song song.

## 1. Reproduce va so sanh voi MF thuong

### SYN-FIX (giu canh)

| Phuong phap     | NMI paper   | NMI          | NF1           | ARI          | Macro-F1 (Hungarian)   |
|:----------------|:------------|:-------------|:--------------|:-------------|:-----------------------|
| DyG-MF          | 100*        | 90.6 +/- 2.1 | 97.0 +/- 0.7  | 92.1 +/- 1.7 | 97.0 +/- 0.7           |
| DyG-MF (mu=20%) | -           | 99.6 +/- 0.9 | 99.9 +/- 0.3  | 99.7 +/- 0.8 | 99.9 +/- 0.3           |
| w/o SEU         | 99.8*       | 99.9 +/- 0.2 | 100.0 +/- 0.1 | 99.9 +/- 0.2 | 100.0 +/- 0.1          |
| MF thuong       | -           | 98.7 +/- 1.0 | 98.6 +/- 1.3  | 97.9 +/- 1.8 | 98.1 +/- 2.0           |
| Spectral        | -           | 99.9 +/- 0.2 | 100.0 +/- 0.1 | 99.9 +/- 0.2 | 100.0 +/- 0.1          |

### SYN-VAR (giu canh)

| Phuong phap     | NMI paper   | NMI          | NF1          | ARI          | Macro-F1 (Hungarian)   |
|:----------------|:------------|:-------------|:-------------|:-------------|:-----------------------|
| DyG-MF          | 100*        | 76.7 +/- 0.9 | 87.2 +/- 0.6 | 75.7 +/- 1.0 | 87.2 +/- 0.6           |
| DyG-MF (mu=20%) | -           | 85.0 +/- 1.0 | 92.5 +/- 0.6 | 84.8 +/- 1.0 | 92.5 +/- 0.6           |
| w/o SEU         | 96.5*       | 99.5 +/- 0.3 | 99.8 +/- 0.1 | 99.5 +/- 0.4 | 99.8 +/- 0.1           |
| MF thuong       | -           | 98.5 +/- 0.7 | 96.3 +/- 2.2 | 97.3 +/- 1.2 | 97.6 +/- 1.3           |
| Spectral        | -           | 99.5 +/- 0.4 | 99.8 +/- 0.2 | 99.5 +/- 0.4 | 99.8 +/- 0.2           |

### Birth-Death (mau 2.394 nut)

| Phuong phap     | NMI paper   | NMI           | NF1           | ARI           | Macro-F1 (Hungarian)   |
|:----------------|:------------|:--------------|:--------------|:--------------|:-----------------------|
| DyG-MF          | 99.9†       | 71.9 +/- 0.5  | 77.3 +/- 1.4  | 59.8 +/- 0.3  | 80.7 +/- 0.3           |
| DyG-MF (mu=20%) | -           | 72.7 +/- 0.6  | 80.1 +/- 0.3  | 61.3 +/- 0.2  | 81.9 +/- 0.3           |
| w/o SEU         | 98.9†       | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0          |
| MF thuong       | -           | 98.8 +/- 0.7  | 97.3 +/- 3.0  | 96.7 +/- 1.9  | 95.8 +/- 2.5           |
| Spectral        | -           | 81.8 +/- 0.0  | 72.3 +/- 0.0  | 75.3 +/- 0.0  | 72.3 +/- 0.0           |

### SYN-FIX (gen_syn2, giu canh)

| Phuong phap     | NMI paper   | NMI          | NF1          | ARI          | Macro-F1 (Hungarian)   |
|:----------------|:------------|:-------------|:-------------|:-------------|:-----------------------|
| DyG-MF          | -           | 79.9 +/- 4.7 | 92.9 +/- 1.8 | 82.0 +/- 4.4 | 92.9 +/- 1.8           |
| DyG-MF (mu=20%) | -           | 84.0 +/- 4.8 | 94.5 +/- 1.8 | 85.9 +/- 4.5 | 94.5 +/- 1.8           |
| w/o SEU         | -           | 87.6 +/- 2.3 | 95.6 +/- 1.1 | 88.7 +/- 2.5 | 95.6 +/- 1.1           |
| MF thuong       | -           | 85.5 +/- 4.9 | 89.7 +/- 5.2 | 84.3 +/- 5.4 | 91.0 +/- 3.6           |
| Spectral        | -           | 93.1 +/- 1.6 | 97.7 +/- 0.6 | 94.0 +/- 1.5 | 97.7 +/- 0.6           |

### SYN-FIX (sinh lai canh)

| Phuong phap     | NMI paper   | NMI          | NF1           | ARI           | Macro-F1 (Hungarian)   |
|:----------------|:------------|:-------------|:--------------|:--------------|:-----------------------|
| DyG-MF          | 100*        | 68.5 +/- 1.3 | 88.3 +/- 0.8  | 71.4 +/- 1.6  | 88.3 +/- 0.8           |
| DyG-MF (mu=20%) | -           | 74.1 +/- 2.7 | 90.7 +/- 1.2  | 76.8 +/- 2.6  | 90.7 +/- 1.2           |
| w/o SEU         | 99.8*       | 99.9 +/- 0.1 | 100.0 +/- 0.0 | 100.0 +/- 0.1 | 100.0 +/- 0.0          |
| MF thuong       | -           | 99.3 +/- 1.0 | 99.3 +/- 1.2  | 99.0 +/- 1.6  | 99.1 +/- 1.6           |
| Spectral        | -           | 99.9 +/- 0.1 | 100.0 +/- 0.0 | 100.0 +/- 0.1 | 100.0 +/- 0.0          |

### SYN-VAR (sinh lai canh)

| Phuong phap     | NMI paper   | NMI           | NF1           | ARI           | Macro-F1 (Hungarian)   |
|:----------------|:------------|:--------------|:--------------|:--------------|:-----------------------|
| DyG-MF          | 100*        | 65.9 +/- 0.6  | 51.6 +/- 6.0  | 60.7 +/- 1.0  | 69.3 +/- 2.5           |
| DyG-MF (mu=20%) | -           | 67.8 +/- 1.1  | 62.4 +/- 7.5  | 63.7 +/- 1.7  | 73.7 +/- 2.8           |
| w/o SEU         | 96.5*       | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0          |
| MF thuong       | -           | 99.5 +/- 0.5  | 98.1 +/- 2.0  | 98.8 +/- 1.1  | 98.6 +/- 1.3           |
| Spectral        | -           | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0          |

### SYN-FIX (gen_syn2, sinh lai canh)

| Phuong phap     | NMI paper   | NMI          | NF1          | ARI          | Macro-F1 (Hungarian)   |
|:----------------|:------------|:-------------|:-------------|:-------------|:-----------------------|
| DyG-MF          | -           | 43.2 +/- 3.9 | 71.9 +/- 3.5 | 43.9 +/- 4.4 | 72.3 +/- 3.0           |
| DyG-MF (mu=20%) | -           | 46.4 +/- 3.9 | 75.2 +/- 2.2 | 47.3 +/- 3.7 | 75.2 +/- 2.2           |
| w/o SEU         | -           | 88.1 +/- 1.6 | 95.8 +/- 0.8 | 89.3 +/- 1.8 | 95.8 +/- 0.8           |
| MF thuong       | -           | 88.9 +/- 4.2 | 94.7 +/- 3.4 | 89.1 +/- 4.7 | 95.0 +/- 2.8           |
| Spectral        | -           | 92.9 +/- 1.4 | 97.7 +/- 0.5 | 93.9 +/- 1.2 | 97.7 +/- 0.5           |

*Paper khong ghi ro giu canh cua nut khong doi cum hay sinh lai toan bo canh o moi snapshot, nen moc NMI paper duoc dat chung cho ca hai ban de doi chieu. †Paper chay ban Birth-Death 30K nut (co canh lien cum), khong so 1-1 voi mau 2.394 nut.

- `Spectral`: chay tung snapshot, cho biet do kho cua du lieu.

### NMI cua DyG-MF theo snapshot

| Dataset                           | 0     | 1    | 2    | 3    | 4    | 5    | 6    | 7    | 8    | 9    |
|:----------------------------------|:------|:-----|:-----|:-----|:-----|:-----|:-----|:-----|:-----|:-----|
| SYN-FIX                           | 99.5  | 98.5 | 94.5 | 92.5 | 89.0 | 87.5 | 87.3 | 86.5 | 84.6 | 86.4 |
| SYN-VAR                           | 100.0 | 85.8 | 76.1 | 70.4 | 73.4 | 73.6 | 64.9 | 66.5 | 73.8 | 83.0 |
| Birth-Death                       | 100.0 | 91.4 | 86.0 | 80.5 | 77.2 | 68.5 | 56.5 | 54.5 | 52.9 | 51.1 |
| SYN-FIX (gen_syn2)                | 90.3  | 88.4 | 83.4 | 82.8 | 80.4 | 77.4 | 76.9 | 76.4 | 72.2 | 71.0 |
| SYN-FIX (sinh lai canh)           | 99.5  | 89.1 | 77.1 | 68.9 | 65.0 | 61.3 | 60.6 | 56.6 | 52.5 | 54.6 |
| SYN-VAR (sinh lai canh)           | 100.0 | 77.8 | 61.1 | 51.0 | 55.2 | 55.4 | 47.7 | 55.4 | 69.5 | 86.2 |
| SYN-FIX (gen_syn2, sinh lai canh) | 90.3  | 73.7 | 56.3 | 46.2 | 33.7 | 33.2 | 27.4 | 28.4 | 21.1 | 21.4 |

## 2. Thoi gian theo so nut

Giay moi buoc tu snapshot thu hai (trung vi 3 lan do, T=3). `s`: so tap con cua TSMF.

| Phuong phap   | N=128            | N=512            | N=2048            |
|:--------------|:-----------------|:-----------------|:------------------|
| DyG-MF        | 0.151s (NMI 98)  | 0.355s (NMI 99)  | 4.466s (NMI 100)  |
| DyG-MF (s=8)  | 0.312s (NMI 98)  | 1.455s (NMI 99)  | 21.004s (NMI 99)  |
| w/o TSMF      | 0.103s (NMI 98)  | 0.251s (NMI 98)  | 2.980s (NMI 100)  |
| w/o SEU       | 0.204s (NMI 100) | 1.170s (NMI 99)  | 20.154s (NMI 100) |
| MF thuong     | 0.012s (NMI 100) | 0.044s (NMI 100) | 1.110s (NMI 100)  |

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

### SYN-FIX (giu canh)

| Phuong phap           | NMI paper   | NMI          | NF1           | ARI          | Macro-F1 (Hungarian)   |
|:----------------------|:------------|:-------------|:--------------|:-------------|:-----------------------|
| DyG-MF                | 100*        | 90.6 +/- 2.1 | 97.0 +/- 0.7  | 92.1 +/- 1.7 | 97.0 +/- 0.7           |
| DyG-MF (mu=20%)       | -           | 99.6 +/- 0.9 | 99.9 +/- 0.3  | 99.7 +/- 0.8 | 99.9 +/- 0.3           |
| w/o TSMF              | 100*        | 90.7 +/- 2.1 | 97.0 +/- 0.7  | 92.2 +/- 1.7 | 97.0 +/- 0.7           |
| w/o BR                | 99.0*       | 90.6 +/- 2.1 | 97.0 +/- 0.7  | 92.1 +/- 1.7 | 97.0 +/- 0.7           |
| w/o SEU               | 99.8*       | 99.9 +/- 0.2 | 100.0 +/- 0.1 | 99.9 +/- 0.2 | 100.0 +/- 0.1          |
| SEU ngau nhien        | -           | 54.6 +/- 1.8 | 81.4 +/- 1.2  | 57.3 +/- 2.2 | 81.4 +/- 1.2           |
| Eq. 14 chuan hoa      | -           | 90.5 +/- 1.0 | 96.9 +/- 0.4  | 91.8 +/- 0.9 | 96.9 +/- 0.4           |
| SEU so voi t-1        | -           | 99.7 +/- 0.6 | 99.9 +/- 0.2  | 99.8 +/- 0.5 | 99.9 +/- 0.2           |
| SEU biet truoc dap an | -           | 99.5 +/- 1.1 | 99.8 +/- 0.3  | 99.6 +/- 0.9 | 99.8 +/- 0.3           |
| BR tren toan bo C     | -           | 90.6 +/- 2.1 | 97.0 +/- 0.7  | 92.1 +/- 1.7 | 97.0 +/- 0.7           |

### SYN-VAR (giu canh)

| Phuong phap           | NMI paper   | NMI          | NF1          | ARI          | Macro-F1 (Hungarian)   |
|:----------------------|:------------|:-------------|:-------------|:-------------|:-----------------------|
| DyG-MF                | 100*        | 76.7 +/- 0.9 | 87.2 +/- 0.6 | 75.7 +/- 1.0 | 87.2 +/- 0.6           |
| DyG-MF (mu=20%)       | -           | 85.0 +/- 1.0 | 92.5 +/- 0.6 | 84.8 +/- 1.0 | 92.5 +/- 0.6           |
| w/o TSMF              | 100*        | 76.9 +/- 1.2 | 87.5 +/- 1.3 | 75.7 +/- 2.1 | 87.5 +/- 1.3           |
| w/o BR                | 88.9*       | 76.8 +/- 0.9 | 87.3 +/- 0.6 | 75.8 +/- 1.0 | 87.3 +/- 0.6           |
| w/o SEU               | 96.5*       | 99.5 +/- 0.3 | 99.8 +/- 0.1 | 99.5 +/- 0.4 | 99.8 +/- 0.1           |
| SEU ngau nhien        | -           | 65.9 +/- 0.6 | 67.8 +/- 3.8 | 61.9 +/- 1.0 | 75.5 +/- 1.7           |
| Eq. 14 chuan hoa      | -           | 77.1 +/- 2.3 | 84.2 +/- 3.2 | 75.2 +/- 2.5 | 85.7 +/- 2.0           |
| SEU so voi t-1        | -           | 96.5 +/- 1.1 | 98.2 +/- 0.6 | 96.3 +/- 1.3 | 98.2 +/- 0.6           |
| SEU biet truoc dap an | -           | 96.2 +/- 1.0 | 98.0 +/- 0.5 | 96.0 +/- 1.1 | 98.0 +/- 0.5           |
| BR tren toan bo C     | -           | 76.8 +/- 0.7 | 87.2 +/- 0.6 | 75.7 +/- 0.8 | 87.2 +/- 0.6           |

### Birth-Death (mau 2.394 nut)

| Phuong phap           | NMI paper   | NMI           | NF1           | ARI           | Macro-F1 (Hungarian)   |
|:----------------------|:------------|:--------------|:--------------|:--------------|:-----------------------|
| DyG-MF                | 99.9†       | 71.9 +/- 0.5  | 77.3 +/- 1.4  | 59.8 +/- 0.3  | 80.7 +/- 0.3           |
| DyG-MF (mu=20%)       | -           | 72.7 +/- 0.6  | 80.1 +/- 0.3  | 61.3 +/- 0.2  | 81.9 +/- 0.3           |
| w/o TSMF              | 99.9†       | 68.8 +/- 0.7  | 73.5 +/- 5.4  | 58.3 +/- 2.1  | 77.0 +/- 2.6           |
| w/o BR                | 97.3†       | 71.8 +/- 0.4  | 77.6 +/- 1.7  | 59.8 +/- 0.3  | 80.7 +/- 0.3           |
| w/o SEU               | 98.9†       | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0          |
| SEU ngau nhien        | -           | 76.9 +/- 0.8  | 86.0 +/- 0.4  | 68.2 +/- 0.5  | 86.0 +/- 0.4           |
| Eq. 14 chuan hoa      | -           | 81.6 +/- 0.4  | 85.8 +/- 1.2  | 74.5 +/- 0.3  | 86.5 +/- 0.3           |
| SEU so voi t-1        | -           | 91.7 +/- 0.4  | 93.2 +/- 0.5  | 87.6 +/- 0.5  | 93.2 +/- 0.5           |
| SEU biet truoc dap an | -           | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0          |
| BR tren toan bo C     | -           | 71.9 +/- 0.4  | 77.7 +/- 1.7  | 59.8 +/- 0.3  | 80.7 +/- 0.3           |

### SYN-FIX (gen_syn2, giu canh)

| Phuong phap           | NMI paper   | NMI           | NF1           | ARI           | Macro-F1 (Hungarian)   |
|:----------------------|:------------|:--------------|:--------------|:--------------|:-----------------------|
| DyG-MF                | -           | 79.9 +/- 4.7  | 92.9 +/- 1.8  | 82.0 +/- 4.4  | 92.9 +/- 1.8           |
| DyG-MF (mu=20%)       | -           | 84.0 +/- 4.8  | 94.5 +/- 1.8  | 85.9 +/- 4.5  | 94.5 +/- 1.8           |
| w/o TSMF              | -           | 86.6 +/- 3.9  | 95.4 +/- 1.4  | 88.2 +/- 3.6  | 95.4 +/- 1.4           |
| w/o BR                | -           | 80.0 +/- 4.6  | 93.0 +/- 1.7  | 82.2 +/- 4.2  | 93.0 +/- 1.7           |
| w/o SEU               | -           | 87.6 +/- 2.3  | 95.6 +/- 1.1  | 88.7 +/- 2.5  | 95.6 +/- 1.1           |
| SEU ngau nhien        | -           | 45.3 +/- 5.5  | 72.4 +/- 8.4  | 46.3 +/- 6.8  | 73.9 +/- 5.6           |
| Eq. 14 chuan hoa      | -           | 76.9 +/- 7.4  | 91.7 +/- 2.8  | 79.0 +/- 6.9  | 91.7 +/- 2.8           |
| SEU so voi t-1        | -           | 84.8 +/- 4.7  | 94.7 +/- 1.8  | 86.5 +/- 4.4  | 94.7 +/- 1.8           |
| SEU biet truoc dap an | -           | 84.4 +/- 6.2  | 94.7 +/- 2.2  | 86.3 +/- 5.6  | 94.7 +/- 2.2           |
| BR tren toan bo C     | -           | 61.3 +/- 15.7 | 76.8 +/- 17.0 | 59.5 +/- 20.2 | 77.1 +/- 17.9          |

### SYN-FIX (sinh lai canh)

| Phuong phap           | NMI paper   | NMI          | NF1           | ARI           | Macro-F1 (Hungarian)   |
|:----------------------|:------------|:-------------|:--------------|:--------------|:-----------------------|
| DyG-MF                | 100*        | 68.5 +/- 1.3 | 88.3 +/- 0.8  | 71.4 +/- 1.6  | 88.3 +/- 0.8           |
| DyG-MF (mu=20%)       | -           | 74.1 +/- 2.7 | 90.7 +/- 1.2  | 76.8 +/- 2.6  | 90.7 +/- 1.2           |
| w/o TSMF              | 100*        | 68.5 +/- 1.3 | 88.3 +/- 0.7  | 71.4 +/- 1.6  | 88.3 +/- 0.7           |
| w/o BR                | 99.0*       | 68.5 +/- 1.3 | 88.3 +/- 0.8  | 71.4 +/- 1.6  | 88.3 +/- 0.8           |
| w/o SEU               | 99.8*       | 99.9 +/- 0.1 | 100.0 +/- 0.0 | 100.0 +/- 0.1 | 100.0 +/- 0.0          |
| SEU ngau nhien        | -           | 55.1 +/- 1.6 | 81.7 +/- 1.0  | 57.8 +/- 2.0  | 81.7 +/- 1.0           |
| Eq. 14 chuan hoa      | -           | 91.7 +/- 2.6 | 97.2 +/- 0.9  | 92.8 +/- 2.3  | 97.2 +/- 0.9           |
| SEU so voi t-1        | -           | 99.9 +/- 0.1 | 100.0 +/- 0.0 | 100.0 +/- 0.1 | 100.0 +/- 0.0          |
| SEU biet truoc dap an | -           | 99.5 +/- 1.1 | 99.8 +/- 0.3  | 99.6 +/- 0.9  | 99.8 +/- 0.3           |
| BR tren toan bo C     | -           | 68.5 +/- 1.3 | 88.3 +/- 0.8  | 71.4 +/- 1.6  | 88.3 +/- 0.8           |

### SYN-VAR (sinh lai canh)

| Phuong phap           | NMI paper   | NMI           | NF1           | ARI           | Macro-F1 (Hungarian)   |
|:----------------------|:------------|:--------------|:--------------|:--------------|:-----------------------|
| DyG-MF                | 100*        | 65.9 +/- 0.6  | 51.6 +/- 6.0  | 60.7 +/- 1.0  | 69.3 +/- 2.5           |
| DyG-MF (mu=20%)       | -           | 67.8 +/- 1.1  | 62.4 +/- 7.5  | 63.7 +/- 1.7  | 73.7 +/- 2.8           |
| w/o TSMF              | 100*        | 65.9 +/- 1.0  | 53.9 +/- 5.3  | 61.2 +/- 1.1  | 69.9 +/- 1.8           |
| w/o BR                | 88.9*       | 65.8 +/- 0.7  | 51.9 +/- 6.0  | 60.6 +/- 1.2  | 69.4 +/- 2.7           |
| w/o SEU               | 96.5*       | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0          |
| SEU ngau nhien        | -           | 66.7 +/- 1.1  | 70.9 +/- 2.4  | 63.2 +/- 1.3  | 76.8 +/- 0.9           |
| Eq. 14 chuan hoa      | -           | 74.7 +/- 1.9  | 77.4 +/- 4.3  | 70.8 +/- 2.3  | 80.1 +/- 2.3           |
| SEU so voi t-1        | -           | 97.4 +/- 0.5  | 98.7 +/- 0.3  | 97.4 +/- 0.6  | 98.7 +/- 0.3           |
| SEU biet truoc dap an | -           | 97.6 +/- 0.6  | 98.8 +/- 0.4  | 97.6 +/- 0.8  | 98.8 +/- 0.4           |
| BR tren toan bo C     | -           | 66.1 +/- 0.5  | 51.0 +/- 5.5  | 60.7 +/- 1.0  | 69.1 +/- 2.4           |

### SYN-FIX (gen_syn2, sinh lai canh)

| Phuong phap           | NMI paper   | NMI           | NF1           | ARI           | Macro-F1 (Hungarian)   |
|:----------------------|:------------|:--------------|:--------------|:--------------|:-----------------------|
| DyG-MF                | -           | 43.2 +/- 3.9  | 71.9 +/- 3.5  | 43.9 +/- 4.4  | 72.3 +/- 3.0           |
| DyG-MF (mu=20%)       | -           | 46.4 +/- 3.9  | 75.2 +/- 2.2  | 47.3 +/- 3.7  | 75.2 +/- 2.2           |
| w/o TSMF              | -           | 46.6 +/- 2.9  | 76.0 +/- 2.0  | 47.7 +/- 3.5  | 76.0 +/- 2.0           |
| w/o BR                | -           | 43.6 +/- 3.7  | 71.5 +/- 3.1  | 44.4 +/- 4.2  | 72.3 +/- 3.0           |
| w/o SEU               | -           | 88.1 +/- 1.6  | 95.8 +/- 0.8  | 89.3 +/- 1.8  | 95.8 +/- 0.8           |
| SEU ngau nhien        | -           | 42.3 +/- 5.7  | 71.3 +/- 5.9  | 43.1 +/- 6.8  | 71.6 +/- 5.5           |
| Eq. 14 chuan hoa      | -           | 74.3 +/- 5.4  | 90.6 +/- 2.4  | 76.7 +/- 5.5  | 90.6 +/- 2.4           |
| SEU so voi t-1        | -           | 91.6 +/- 2.6  | 97.3 +/- 0.8  | 92.8 +/- 2.2  | 97.3 +/- 0.8           |
| SEU biet truoc dap an | -           | 90.6 +/- 5.1  | 96.9 +/- 1.8  | 92.0 +/- 4.5  | 96.9 +/- 1.8           |
| BR tren toan bo C     | -           | 32.1 +/- 11.3 | 57.2 +/- 13.7 | 30.5 +/- 13.4 | 60.3 +/- 12.5          |

*Paper khong ghi ro giu canh cua nut khong doi cum hay sinh lai toan bo canh o moi snapshot, nen moc NMI paper duoc dat chung cho ca hai ban de doi chieu. †Paper chay ban Birth-Death 30K nut (co canh lien cum), khong so 1-1 voi mau 2.394 nut.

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
| SYN-VAR     | PMI window 1                 | 62.7 +/- 1.8 | 67.8 +/- 8.6  | 73.4 +/- 0.3  |
| SYN-VAR     | Eq. 14, nut dong 16%         | 76.7 +/- 0.9 | 87.2 +/- 0.6  | 73.0 +/- 0.2  |
| SYN-VAR     | Eq. 14, nut dong 20%         | 85.0 +/- 1.0 | 92.5 +/- 0.6  | 86.0 +/- 0.2  |
| SYN-VAR     | Eq. 14, nut dong 25%         | 96.3 +/- 0.7 | 98.2 +/- 0.3  | 100.0 +/- 0.0 |
| SYN-VAR     | Eq. 14, nut dong 30%         | 96.8 +/- 1.5 | 98.5 +/- 0.8  | 100.0 +/- 0.0 |
| SYN-VAR     | SEU so voi t-1, nut dong 10% | 88.9 +/- 1.3 | 93.0 +/- 1.0  | 80.8 +/- 0.4  |
| SYN-VAR     | SEU so voi t-1, nut dong 13% | 96.1 +/- 0.8 | 98.0 +/- 0.5  | 100.0 +/- 0.0 |
| SYN-VAR     | SEU so voi t-1, nut dong 16% | 96.5 +/- 1.1 | 98.2 +/- 0.6  | 100.0 +/- 0.0 |
| SYN-VAR     | SEU so voi t-1, nut dong 20% | 96.8 +/- 1.1 | 98.4 +/- 0.7  | 100.0 +/- 0.0 |
| Birth-Death | PMI window 1                 | 43.5 +/- 2.8 | 54.2 +/- 5.4  | 19.8 +/- 0.2  |
| Birth-Death | Eq. 14, nut dong 16%         | 71.9 +/- 0.5 | 77.3 +/- 1.4  | 19.3 +/- 0.1  |
| Birth-Death | Eq. 14, nut dong 20%         | 72.7 +/- 0.6 | 80.1 +/- 0.3  | 24.5 +/- 0.1  |
| Birth-Death | Eq. 14, nut dong 25%         | 74.4 +/- 0.4 | 83.9 +/- 0.1  | 30.3 +/- 0.2  |
| Birth-Death | Eq. 14, nut dong 30%         | 76.0 +/- 0.5 | 85.2 +/- 0.1  | 36.8 +/- 0.0  |
| Birth-Death | SEU so voi t-1, nut dong 10% | 89.3 +/- 0.5 | 87.0 +/- 1.6  | 73.5 +/- 0.6  |
| Birth-Death | SEU so voi t-1, nut dong 13% | 89.9 +/- 0.2 | 90.0 +/- 0.3  | 76.9 +/- 0.5  |
| Birth-Death | SEU so voi t-1, nut dong 16% | 91.7 +/- 0.4 | 93.2 +/- 0.5  | 80.1 +/- 0.5  |
| Birth-Death | SEU so voi t-1, nut dong 20% | 94.1 +/- 0.4 | 96.0 +/- 0.5  | 84.2 +/- 0.5  |

### Chon r va anh huong cua BR tren validation

NMI, seed 100-102. Chi cac dong `chon r` cua DyG-MF tren SYN-FIX va SYN-VAR dung de chon.

| Setup                   | r   | Method   | SYN-FIX   | SYN-VAR   | SYN-FIX (gen_syn2)   |
|:------------------------|:----|:---------|:----------|:----------|:---------------------|
| chon r                  | 32  | DyG-MF   | 91.1      | 78.0      | 77.0                 |
| chon r                  | 32  | w/o SEU  | 100.0     | 99.9      | 84.8                 |
| chon r                  | 64  | DyG-MF   | 91.1      | 79.4      | 75.7                 |
| chon r                  | 64  | w/o SEU  | 100.0     | 99.8      | 62.5                 |
| chon r                  | 128 | DyG-MF   | 91.1      | 79.3      | 73.8                 |
| chon r                  | 128 | w/o SEU  | 100.0     | 99.8      | 79.3                 |
| cu: beta 0.1, BR tren P | 32  | DyG-MF   | 91.1      | 78.0      | 76.2                 |
| cu: beta 0.1, BR tren P | 32  | w/o SEU  | 100.0     | 99.9      | 87.9                 |
| beta 20, BR tren P      | 32  | DyG-MF   | 91.1      | 78.0      | 76.4                 |
| beta 20, BR tren P      | 32  | w/o SEU  | 100.0     | 99.9      | 88.6                 |
| tat BR                  | 32  | DyG-MF   | 91.1      | 78.0      | 76.2                 |
| tat BR                  | 32  | w/o SEU  | 100.0     | 99.9      | 88.1                 |

## 5. Cho paper khong ro va lua chon cua nhom

| Cho                    | Paper                                          | Lua chon                                                                           |
|:-----------------------|:-----------------------------------------------|:-----------------------------------------------------------------------------------|
| Bac cua SYN            | Paper khong ghi                                | 13 canh trong cum + 3 canh ngoai cum; them muc kho hon theo gen_syn2.m             |
| Canh giua cac snapshot | Paper khong ghi; chi noi di chuyen nut         | Giu canh cua nut khong doi cum; bao cao ca ban sinh lai toan bo nhu gen_syn2.m     |
| Ti le nut dong         | Tot nhat trong khoang 16-20%, dung 16%         | 16%, kem dong 20%; SYN-FIX can 18.75%, SYN-VAR can 25% de Eq. 14 du cho (H2)       |
| So cum                 | Elbow                                          | Dung so cum that cho moi phuong phap                                               |
| Cong thuc tam Eq. 7    | He so khong khop Eq. 6                         | Dung nghiem dung cua Eq. 6                                                         |
| Cua so PMI             | Sec. 3 ung voi 1, dyesP.m goi 2                | Dung 2; do nhay voi 1 o muc 4                                                      |
| r                      | 1000 (do thi 30 nghin nut)                     | Chon trong 32, 64, 128 tren seed validation 100-102                                |
| alpha                  | Paper khong ghi                                | Chon tren seed validation 100-102                                                  |
| BR                     | Tung tap con (Eq. 13); khong dinh nghia ro S^i | C^i cua tung tap con (Theorem 2-3), ca nut dong lan nut tinh; landmark khong co BR |
| So tap con s           | 1 cho SYN, 50 cho do thi lon                   | 1 cho SYN, 10 cho Birth-Death                                                      |
| Nut khong co canh      | Paper khong ghi                                | Khong tinh vao landmark va ngan sach nut dong, giu embedding cu                    |

## 6. Gioi han

- Birth-Death la tap con 2394 nut; chua chay Green day du, arXiv, Dublin, Wikipedia, Flickr, Youtube, nen khong ket luan gi ve cac bo nay.
- NF1 theo cai dat cua thu vien cdlib (Rossetti), khong lam tron F1 ve hai chu so.
- Khong chay duoc ma MATLAB cua tac gia de doi chieu truc tiep.
- `dyesP.m` (ban goc 2023) khong cai Eq. 14: khong co so hang vi tri, va them vao tap nut dong cac nut co `realde ~= 0` xep hang ngoai 30. `realde` khong co tai lieu; co the la nut doi cum that, nhung chua xac nhan duoc.
