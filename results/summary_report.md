# BAO CAO KET QUA CAI DAT LAI DyG-MF

**Bai bao:** *Revisiting Dynamic Graph Clustering via Matrix Factorization* (WWW '25 / arXiv:2502.06117)

**Cau hinh da khoa:** r=32, beta=100, alpha=10 (chon tren seed validation 100-102). Ket qua duoi day la seed test 0-4, thang 0-100, trung binh +/- do lech chuan giua cac seed.

## 1. Reproduce va so sanh voi MF thuong

### SYN-FIX

| Phuong phap   | NMI paper   | NMI          | NF1           | ARI           | Macro-F1 (Hungarian)   |
|:--------------|:------------|:-------------|:--------------|:--------------|:-----------------------|
| DyG-MF        | 100         | 68.5 +/- 1.3 | 88.3 +/- 0.8  | 71.4 +/- 1.6  | 88.3 +/- 0.8           |
| w/o SEU       | 99.8        | 99.7 +/- 0.4 | 99.9 +/- 0.1  | 99.8 +/- 0.4  | 99.9 +/- 0.1           |
| MF thuong     | -           | 99.3 +/- 1.0 | 99.3 +/- 1.2  | 99.0 +/- 1.6  | 99.1 +/- 1.6           |
| Spectral      | -           | 99.9 +/- 0.1 | 100.0 +/- 0.0 | 100.0 +/- 0.1 | 100.0 +/- 0.0          |

### SYN-VAR

| Phuong phap   | NMI paper   | NMI           | NF1           | ARI           | Macro-F1 (Hungarian)   |
|:--------------|:------------|:--------------|:--------------|:--------------|:-----------------------|
| DyG-MF        | 100         | 65.6 +/- 0.9  | 49.4 +/- 4.8  | 60.0 +/- 0.9  | 68.0 +/- 2.0           |
| w/o SEU       | 96.5        | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0          |
| MF thuong     | -           | 99.5 +/- 0.5  | 98.1 +/- 2.0  | 98.8 +/- 1.1  | 98.6 +/- 1.3           |
| Spectral      | -           | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0          |

### SYN-FIX (gen_syn2)

| Phuong phap   | NMI paper   | NMI           | NF1           | ARI           | Macro-F1 (Hungarian)   |
|:--------------|:------------|:--------------|:--------------|:--------------|:-----------------------|
| DyG-MF        | -           | 26.6 +/- 14.3 | 46.0 +/- 21.9 | 22.8 +/- 17.1 | 47.7 +/- 22.6          |
| w/o SEU       | -           | 72.2 +/- 8.4  | 74.2 +/- 14.5 | 68.5 +/- 11.8 | 78.3 +/- 11.6          |
| MF thuong     | -           | 88.9 +/- 4.2  | 94.7 +/- 3.4  | 89.1 +/- 4.7  | 95.0 +/- 2.8           |
| Spectral      | -           | 92.9 +/- 1.4  | 97.7 +/- 0.5  | 93.9 +/- 1.2  | 97.7 +/- 0.5           |

- `Spectral`: chay tung snapshot, cho biet do kho cua du lieu.

### NMI cua DyG-MF theo snapshot

| Dataset            | 0     | 1    | 2    | 3    | 4    | 5    | 6    | 7    | 8    | 9    |
|:-------------------|:------|:-----|:-----|:-----|:-----|:-----|:-----|:-----|:-----|:-----|
| SYN-FIX            | 99.5  | 89.1 | 77.1 | 68.9 | 65.0 | 61.3 | 60.6 | 56.6 | 52.5 | 54.6 |
| SYN-VAR            | 100.0 | 77.9 | 61.8 | 50.9 | 55.2 | 55.5 | 47.2 | 54.3 | 67.6 | 85.7 |
| SYN-FIX (gen_syn2) | 53.4  | 43.6 | 35.3 | 30.0 | 20.0 | 20.2 | 17.4 | 16.0 | 15.3 | 14.6 |

## 2. Thoi gian theo so nut

Giay moi buoc tu snapshot thu hai (mot lan chay, T=3). `s`: so tap con cua TSMF.

| Phuong phap   | N=128            | N=512            | N=2048            |
|:--------------|:-----------------|:-----------------|:------------------|
| DyG-MF        | 0.139s (NMI 95)  | 0.330s (NMI 93)  | 1.895s (NMI 97)   |
| DyG-MF (s=8)  | 0.316s (NMI 95)  | 1.234s (NMI 94)  | 6.750s (NMI 97)   |
| w/o TSMF      | 0.092s (NMI 95)  | 0.212s (NMI 93)  | 1.576s (NMI 97)   |
| w/o SEU       | 0.178s (NMI 100) | 0.710s (NMI 99)  | 13.802s (NMI 100) |
| MF thuong     | 0.021s (NMI 100) | 0.037s (NMI 100) | 0.338s (NMI 100)  |

### TSMF rieng so voi MF toan ma tran

Cung ham muc tieu va cach giai, tat SEU, BR va lam muot; chi khac buoc chia khoi. NMI tren seed test:

| Dataset            | TSMF          | TSMF (s=8)    | MF toan ma tran   |
|:-------------------|:--------------|:--------------|:------------------|
| SYN-FIX            | 99.9 +/- 0.1  | 99.9 +/- 0.1  | 99.9 +/- 0.1      |
| SYN-VAR            | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0     |
| SYN-FIX (gen_syn2) | 88.0 +/- 1.5  | 88.1 +/- 0.9  | 89.6 +/- 2.3      |

Giay moi buoc (mot lan chay, SYN-FIX, T=3):

| Phuong phap     | N=128   | N=512   | N=2048   |
|:----------------|:--------|:--------|:---------|
| TSMF            | 0.192   | 1.035   | 16.916   |
| TSMF (s=8)      | 0.498   | 2.545   | 44.398   |
| MF toan ma tran | 0.123   | 0.462   | 5.994    |

## 3. Ablation

### SYN-FIX

| Phuong phap           | NMI paper   | NMI          | NF1           | ARI           | Macro-F1 (Hungarian)   |
|:----------------------|:------------|:-------------|:--------------|:--------------|:-----------------------|
| DyG-MF                | 100         | 68.5 +/- 1.3 | 88.3 +/- 0.8  | 71.4 +/- 1.6  | 88.3 +/- 0.8           |
| w/o TSMF              | 100         | 68.5 +/- 1.3 | 88.3 +/- 0.7  | 71.4 +/- 1.6  | 88.3 +/- 0.7           |
| w/o BR                | 99.0        | 68.5 +/- 1.3 | 88.3 +/- 0.8  | 71.4 +/- 1.6  | 88.3 +/- 0.8           |
| w/o SEU               | 99.8        | 99.7 +/- 0.4 | 99.9 +/- 0.1  | 99.8 +/- 0.4  | 99.9 +/- 0.1           |
| SEU ngau nhien        | -           | 54.8 +/- 1.6 | 81.6 +/- 1.1  | 57.5 +/- 2.0  | 81.6 +/- 1.1           |
| SEU so voi t-1        | -           | 99.9 +/- 0.1 | 100.0 +/- 0.0 | 100.0 +/- 0.1 | 100.0 +/- 0.0          |
| SEU biet truoc dap an | -           | 99.5 +/- 1.1 | 99.8 +/- 0.3  | 99.6 +/- 0.9  | 99.8 +/- 0.3           |

### SYN-VAR

| Phuong phap           | NMI paper   | NMI           | NF1           | ARI           | Macro-F1 (Hungarian)   |
|:----------------------|:------------|:--------------|:--------------|:--------------|:-----------------------|
| DyG-MF                | 100         | 65.6 +/- 0.9  | 49.4 +/- 4.8  | 60.0 +/- 0.9  | 68.0 +/- 2.0           |
| w/o TSMF              | 100         | 65.8 +/- 1.0  | 53.4 +/- 6.8  | 61.1 +/- 1.2  | 69.5 +/- 2.0           |
| w/o BR                | 88.9        | 65.8 +/- 0.7  | 51.9 +/- 6.0  | 60.6 +/- 1.2  | 69.4 +/- 2.7           |
| w/o SEU               | 96.5        | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 100.0 +/- 0.0          |
| SEU ngau nhien        | -           | 66.6 +/- 0.8  | 68.5 +/- 1.2  | 62.8 +/- 1.2  | 76.0 +/- 0.5           |
| SEU so voi t-1        | -           | 97.3 +/- 1.1  | 98.6 +/- 0.5  | 97.2 +/- 1.1  | 98.6 +/- 0.5           |
| SEU biet truoc dap an | -           | 97.4 +/- 0.6  | 98.7 +/- 0.3  | 97.4 +/- 0.6  | 98.7 +/- 0.3           |

### SYN-FIX (gen_syn2)

| Phuong phap           | NMI paper   | NMI           | NF1           | ARI           | Macro-F1 (Hungarian)   |
|:----------------------|:------------|:--------------|:--------------|:--------------|:-----------------------|
| DyG-MF                | -           | 26.6 +/- 14.3 | 46.0 +/- 21.9 | 22.8 +/- 17.1 | 47.7 +/- 22.6          |
| w/o TSMF              | -           | 28.6 +/- 7.5  | 42.4 +/- 17.5 | 24.0 +/- 10.7 | 50.0 +/- 13.4          |
| w/o BR                | -           | 43.6 +/- 3.7  | 71.5 +/- 3.1  | 44.4 +/- 4.2  | 72.3 +/- 3.0           |
| w/o SEU               | -           | 72.2 +/- 8.4  | 74.2 +/- 14.5 | 68.5 +/- 11.8 | 78.3 +/- 11.6          |
| SEU ngau nhien        | -           | 29.2 +/- 14.1 | 47.6 +/- 22.0 | 26.4 +/- 16.4 | 52.2 +/- 20.3          |
| SEU so voi t-1        | -           | 59.1 +/- 31.7 | 63.8 +/- 32.5 | 55.6 +/- 35.6 | 66.9 +/- 32.1          |
| SEU biet truoc dap an | -           | 58.3 +/- 26.7 | 59.5 +/- 33.3 | 52.0 +/- 32.5 | 65.8 +/- 27.9          |

`SEU biet truoc dap an` dung nhan that de chon nut, chi de chan doan can tren.

`SEU so voi t-1` la bien the cua nhom, khong phai Eq. 14: diem = do dich tam cum so voi snapshot truoc, khong dung nhan. Duoc chon tren seed validation sau khi thay Eq. 14 kem; dua vao K-means tren PPMI.

### SEU co tim dung nut doi cum khong?

| Dataset            | Method         | Recall (%)    |
|:-------------------|:---------------|:--------------|
| SYN-FIX            | DyG-MF         | 63.9 +/- 2.4  |
| SYN-FIX            | SEU ngau nhien | 16.3 +/- 1.8  |
| SYN-FIX            | SEU so voi t-1 | 100.0 +/- 0.0 |
| SYN-VAR            | DyG-MF         | 45.0 +/- 3.4  |
| SYN-VAR            | SEU ngau nhien | 15.5 +/- 2.5  |
| SYN-VAR            | SEU so voi t-1 | 100.0 +/- 0.0 |
| SYN-FIX (gen_syn2) | DyG-MF         | 33.7 +/- 3.2  |
| SYN-FIX (gen_syn2) | SEU ngau nhien | 16.3 +/- 1.8  |
| SYN-FIX (gen_syn2) | SEU so voi t-1 | 98.9 +/- 1.0  |

## 4. Do nhay

Khong dung de chon cau hinh. Dong `Giu canh...` duoc them sau khi thay SEU kem tren validation.

| Dataset   | Setting                        | NMI          | NF1          | Recall       |
|:----------|:-------------------------------|:-------------|:-------------|:-------------|
| SYN-FIX   | Mac dinh                       | 68.5 +/- 1.3 | 88.3 +/- 0.8 | 63.9 +/- 2.4 |
| SYN-FIX   | Nut dong 30%                   | 85.8 +/- 3.0 | 95.2 +/- 1.0 | 83.0 +/- 4.1 |
| SYN-FIX   | Nut dong 50%                   | 96.7 +/- 1.6 | 99.0 +/- 0.5 | 94.6 +/- 2.6 |
| SYN-FIX   | PMI window 1                   | 67.3 +/- 1.5 | 86.5 +/- 2.8 | 63.9 +/- 2.4 |
| SYN-FIX   | Giu canh cua nut khong doi cum | 90.6 +/- 2.1 | 97.0 +/- 0.7 | 92.6 +/- 1.6 |
| SYN-VAR   | Mac dinh                       | 65.6 +/- 0.9 | 49.4 +/- 4.8 | 45.0 +/- 3.4 |
| SYN-VAR   | Nut dong 30%                   | 73.2 +/- 2.8 | 78.8 +/- 5.9 | 61.7 +/- 4.5 |
| SYN-VAR   | Nut dong 50%                   | 84.4 +/- 2.7 | 91.6 +/- 2.2 | 78.8 +/- 3.4 |
| SYN-VAR   | PMI window 1                   | 59.2 +/- 2.2 | 43.4 +/- 2.5 | 45.0 +/- 3.4 |
| SYN-VAR   | Giu canh cua nut khong doi cum | 77.2 +/- 0.6 | 87.4 +/- 0.3 | 75.0 +/- 1.1 |

Tren validation, NMI cua 12 cau hinh (r, beta) nam trong khoang 67.6 - 68.3.

### beta khi du lieu nhieu hon (seed validation, ban w/o SEU)

| Dataset            | beta   | NMI snapshot 0   | NMI trung binh   |
|:-------------------|:-------|:-----------------|:-----------------|
| SYN-FIX            | 0      | 100.0            | 99.9             |
| SYN-FIX            | 1      | 100.0            | 100.0            |
| SYN-FIX            | 20     | 100.0            | 100.0            |
| SYN-FIX            | 100    | 100.0            | 99.9             |
| SYN-FIX (gen_syn2) | 0      | 89.7             | 92.0             |
| SYN-FIX (gen_syn2) | 1      | 86.8             | 91.5             |
| SYN-FIX (gen_syn2) | 20     | 72.2             | 85.4             |
| SYN-FIX (gen_syn2) | 100    | 45.8             | 77.4             |

beta duoc chon tren muc de, noi cac gia tri gan nhu ngang nhau; bang nay chay sau khi da khoa cau hinh.

## 5. Cho paper khong ro va lua chon cua nhom

| Cho                    | Paper                                 | Lua chon                                                               |
|:-----------------------|:--------------------------------------|:-----------------------------------------------------------------------|
| Bac cua SYN            | Paper khong ghi                       | 13 canh trong cum + 3 canh ngoai cum; them muc kho hon theo gen_syn2.m |
| Canh giua cac snapshot | Paper khong ghi                       | Sinh lai toan bo canh moi snapshot, nhu gen_syn2.m                     |
| So cum                 | Elbow                                 | Dung so cum that cho moi phuong phap                                   |
| Cong thuc tam Eq. 7    | He so khong khop Eq. 6                | Dung nghiem dung cua Eq. 6                                             |
| Cua so PMI             | Sec. 3 ung voi 1, dyesP.m goi 2       | Dung 2; do nhay voi 1 o muc 4                                          |
| r, beta                | r=1000, beta=20 (do thi 30 nghin nut) | Chon tren seed validation 100-102                                      |
| alpha                  | Paper khong ghi                       | Chon tren seed validation 100-102                                      |
| BR o buoc landmark     | Eq. 15 khong co BR                    | Ap dung BR cho ca landmark                                             |

## 6. Gioi han

- Chua chay tren Green, arXiv, Dublin, Wikipedia, Flickr, Youtube day du, nen khong ket luan gi ve cac bo nay.
- NF1 theo cai dat cua thu vien cdlib (Rossetti), khong lam tron F1 ve hai chu so.
- Khong chay duoc ma MATLAB cua tac gia de doi chieu truc tiep.
- `dyesP.m` (ban goc 2023) khong cai Eq. 14: khong co so hang vi tri, va them vao tap nut dong cac nut co `realde ~= 0` xep hang ngoai 30. `realde` khong co tai lieu; co the la nut doi cum that, nhung chua xac nhan duoc.
