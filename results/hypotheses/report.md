# KIEM CHUNG GIA THUYET

Nguong chot truoc khi chay: `docs/superpowers/plans/2026-12-16-hypothesis-validation.md`. Seed xac nhan 200-209 (H7: mot do thi, 5 lan do).

| ID   | Gia thuyet                                 | So do                                                                                               | Ket luan   |
|:-----|:-------------------------------------------|:----------------------------------------------------------------------------------------------------|:-----------|
| H1   | Sinh lai canh gay lech                     | SYN-FIX: thang 10/10, NMI 99.9; SYN-VAR: thang 10/10, NMI 85.8                                      | XAC NHAN   |
| H2   | mu phai du cho nut doi o t va t+1          | du cho: 815/815 buoc dat 100%; thieu cho: recall trung binh 79.9%                                   | XAC NHAN   |
| H2b  | H2 dung khi gap doi so nut chuyen          | du cho: 200/200 buoc dat 100%; thieu cho: recall trung binh 76.4%                                   | XAC NHAN   |
| H3   | Bo t+1 thi mu=16% da du                    | SYN-FIX: recall 100.0%; SYN-VAR: recall 100.0%                                                      | XAC NHAN   |
| H4   | So hang cau truc chi hai khi sinh lai canh | SYN-FIX: sinh lai thang 4/10, giu canh lech +0.0; SYN-VAR: sinh lai thang 10/10, giu canh lech +0.2 | BAC BO     |
| H5   | Du lieu kho: loi do beta=100               | beta chon lai = 0; snapshot 0 NMI 89.2; oracle thang 10/10                                          | XAC NHAN   |
| H6   | SEU tang do chinh xac                      | thang 0/10; SEU so voi t-1 83.0, khong SEU 87.7                                                     | BAC BO     |
| H7   | TSMF cham vi landmark 50%                  | N=4096: landmark 5% 2.99s, 50% 14.99s, MF toan ma tran 4.12s                                        | XAC NHAN   |

## H1-H4: luoi SEU

| Dataset   | Moves   | Edges   | mu     | Window    | Structure   | NMI           | Recall        |
|:----------|:--------|:--------|:-------|:----------|:------------|:--------------|:--------------|
| SYN-FIX   | 1       | regen   | 0.16   | t-1,t,t+1 | True        | 68.6 +/- 3.8  | 64.8 +/- 4.3  |
| SYN-FIX   | 1       | regen   | 0.2    | t-1,t,t+1 | True        | 74.6 +/- 3.0  | 71.7 +/- 2.8  |
| SYN-FIX   | 1       | keep    | 0.16   | t-1,t,t+1 | True        | 91.2 +/- 1.9  | 92.6 +/- 1.6  |
| SYN-FIX   | 1       | keep    | 0.2    | t-1,t,t+1 | True        | 99.9 +/- 0.3  | 100.0 +/- 0.0 |
| SYN-VAR   | 1       | regen   | 0.16   | t-1,t,t+1 | True        | 65.5 +/- 1.0  | 43.4 +/- 2.6  |
| SYN-VAR   | 1       | regen   | 0.2    | t-1,t,t+1 | True        | 67.5 +/- 0.9  | 49.4 +/- 3.1  |
| SYN-VAR   | 1       | keep    | 0.16   | t-1,t,t+1 | True        | 77.2 +/- 1.6  | 73.0 +/- 0.2  |
| SYN-VAR   | 1       | keep    | 0.2    | t-1,t,t+1 | True        | 85.8 +/- 1.5  | 85.9 +/- 0.0  |
| SYN-FIX   | 1       | keep    | 0.18   | t-1,t,t+1 | True        | 99.9 +/- 0.3  | 100.0 +/- 0.0 |
| SYN-FIX   | 1       | keep    | 0.1875 | t-1,t,t+1 | True        | 99.9 +/- 0.3  | 100.0 +/- 0.0 |
| SYN-FIX   | 1       | keep    | 0.23   | t-1,t,t+1 | True        | 99.9 +/- 0.2  | 100.0 +/- 0.0 |
| SYN-FIX   | 1       | keep    | 0.25   | t-1,t,t+1 | True        | 99.9 +/- 0.2  | 100.0 +/- 0.0 |
| SYN-FIX   | 1       | keep    | 0.3    | t-1,t,t+1 | True        | 99.9 +/- 0.2  | 100.0 +/- 0.0 |
| SYN-VAR   | 1       | keep    | 0.18   | t-1,t,t+1 | True        | 81.6 +/- 1.4  | 80.0 +/- 0.1  |
| SYN-VAR   | 1       | keep    | 0.1875 | t-1,t,t+1 | True        | 82.7 +/- 1.4  | 81.2 +/- 0.1  |
| SYN-VAR   | 1       | keep    | 0.23   | t-1,t,t+1 | True        | 91.9 +/- 1.2  | 94.1 +/- 0.1  |
| SYN-VAR   | 1       | keep    | 0.25   | t-1,t,t+1 | True        | 96.9 +/- 1.0  | 100.0 +/- 0.0 |
| SYN-VAR   | 1       | keep    | 0.3    | t-1,t,t+1 | True        | 97.1 +/- 0.8  | 100.0 +/- 0.0 |
| SYN-FIX   | 2       | keep    | 0.2    | t-1,t,t+1 | True        | 52.5 +/- 3.9  | 66.7 +/- 1.9  |
| SYN-FIX   | 2       | keep    | 0.3    | t-1,t,t+1 | True        | 85.1 +/- 3.6  | 91.3 +/- 1.4  |
| SYN-FIX   | 2       | keep    | 0.375  | t-1,t,t+1 | True        | 100.0 +/- 0.0 | 100.0 +/- 0.0 |
| SYN-FIX   | 2       | keep    | 0.45   | t-1,t,t+1 | True        | 99.9 +/- 0.2  | 100.0 +/- 0.0 |
| SYN-FIX   | 1       | regen   | 0.16   | t-1,t,t+1 | False       | 90.9 +/- 1.6  | 92.4 +/- 1.4  |
| SYN-FIX   | 1       | regen   | 0.16   | t-1,t     | True        | 99.6 +/- 0.7  | 99.6 +/- 0.5  |
| SYN-FIX   | 1       | regen   | 0.16   | t-1,t     | False       | 100.0 +/- 0.0 | 100.0 +/- 0.0 |
| SYN-FIX   | 1       | keep    | 0.16   | t-1,t,t+1 | False       | 91.2 +/- 2.9  | 92.6 +/- 2.5  |
| SYN-FIX   | 1       | keep    | 0.16   | t-1,t     | True        | 99.9 +/- 0.3  | 100.0 +/- 0.0 |
| SYN-FIX   | 1       | keep    | 0.16   | t-1,t     | False       | 99.9 +/- 0.3  | 100.0 +/- 0.0 |
| SYN-VAR   | 1       | regen   | 0.16   | t-1,t,t+1 | False       | 78.9 +/- 4.1  | 73.0 +/- 0.0  |
| SYN-VAR   | 1       | regen   | 0.16   | t-1,t     | True        | 88.2 +/- 1.7  | 83.4 +/- 3.1  |
| SYN-VAR   | 1       | regen   | 0.16   | t-1,t     | False       | 98.3 +/- 0.6  | 100.0 +/- 0.0 |
| SYN-VAR   | 1       | keep    | 0.16   | t-1,t,t+1 | False       | 78.2 +/- 3.3  | 72.8 +/- 1.2  |
| SYN-VAR   | 1       | keep    | 0.16   | t-1,t     | True        | 97.0 +/- 0.9  | 100.0 +/- 0.0 |
| SYN-VAR   | 1       | keep    | 0.16   | t-1,t     | False       | 97.2 +/- 0.7  | 100.0 +/- 0.0 |

### Du lieu

| Dataset   | Moves   | Edges   | Deg_in   | Deg_out   | Spectral   |
|:----------|:--------|:--------|:---------|:----------|:-----------|
| SYN-FIX   | 1       | regen   | 13.0     | 3.0       | 100.0      |
| SYN-FIX   | 1       | keep    | 12.9     | 3.0       | 99.9       |
| SYN-VAR   | 1       | regen   | 13.0     | 3.0       | 100.0      |
| SYN-VAR   | 1       | keep    | 11.0     | 3.0       | 99.3       |
| SYN-FIX   | 2       | keep    | 13.0     | 3.0       | 100.0      |

## H5-H6: du lieu kho (SYN-FIX, gen_syn2)

Chon beta tren seed 100-102:

| beta   | NMI           | NMI_first     |
|:-------|:--------------|:--------------|
| 0.0    | 88.3 +/- 2.4  | 89.7 +/- 9.7  |
| 0.1    | 88.0 +/- 2.8  | 88.4 +/- 11.5 |
| 1.0    | 88.0 +/- 2.5  | 86.8 +/- 13.2 |
| 20.0   | 73.0 +/- 8.0  | 72.2 +/- 14.5 |
| 100.0  | 42.2 +/- 14.3 | 45.8 +/- 36.9 |

| Edges   | beta   | Variant    | mu   | NMI           | NMI_first     | Recall        |
|:--------|:-------|:-----------|:-----|:--------------|:--------------|:--------------|
| keep    | 0.0    | full       | 0.2  | 81.3 +/- 5.3  | 89.2 +/- 7.2  | 100.0 +/- 0.0 |
| keep    | 0.0    | prev_seu   | 0.16 | 83.0 +/- 3.8  | 89.2 +/- 7.2  | 96.9 +/- 1.5  |
| keep    | 0.0    | oracle_seu | 0.16 | 82.6 +/- 4.6  | 89.2 +/- 7.2  | 100.0 +/- 0.0 |
| keep    | 0.0    | no_seu     | 0.16 | 87.7 +/- 3.2  | 89.2 +/- 7.2  | 100.0 +/- 0.0 |
| keep    | 0.0    | no_br      | 0.2  | 81.3 +/- 5.3  | 89.2 +/- 7.2  | 100.0 +/- 0.0 |
| keep    | 100.0  | full       | 0.2  | 40.5 +/- 21.4 | 34.3 +/- 27.2 | 100.0 +/- 0.0 |
| keep    | 100.0  | prev_seu   | 0.16 | 39.2 +/- 20.0 | 34.3 +/- 27.2 | 96.9 +/- 1.5  |
| keep    | 100.0  | oracle_seu | 0.16 | 32.7 +/- 25.3 | 34.3 +/- 27.2 | 100.0 +/- 0.0 |
| keep    | 100.0  | no_seu     | 0.16 | 39.8 +/- 9.4  | 34.3 +/- 27.2 | 100.0 +/- 0.0 |
| keep    | 100.0  | no_br      | 0.2  | 81.3 +/- 5.3  | 89.2 +/- 7.2  | 100.0 +/- 0.0 |
| regen   | 0.0    | full       | 0.2  | 45.5 +/- 3.9  | 89.2 +/- 7.2  | 40.6 +/- 4.4  |
| regen   | 0.0    | prev_seu   | 0.16 | 90.3 +/- 3.1  | 89.2 +/- 7.2  | 98.0 +/- 1.6  |
| regen   | 0.0    | oracle_seu | 0.16 | 86.6 +/- 4.3  | 89.2 +/- 7.2  | 100.0 +/- 0.0 |
| regen   | 0.0    | no_seu     | 0.16 | 91.8 +/- 1.9  | 89.2 +/- 7.2  | 100.0 +/- 0.0 |
| regen   | 0.0    | no_br      | 0.2  | 45.5 +/- 3.9  | 89.2 +/- 7.2  | 40.6 +/- 4.4  |
| regen   | 100.0  | full       | 0.2  | 22.3 +/- 15.2 | 34.3 +/- 27.2 | 40.6 +/- 4.4  |
| regen   | 100.0  | prev_seu   | 0.16 | 46.5 +/- 25.9 | 34.3 +/- 27.2 | 98.0 +/- 1.6  |
| regen   | 100.0  | oracle_seu | 0.16 | 43.3 +/- 25.6 | 34.3 +/- 27.2 | 100.0 +/- 0.0 |
| regen   | 100.0  | no_seu     | 0.16 | 74.6 +/- 7.5  | 34.3 +/- 27.2 | 100.0 +/- 0.0 |
| regen   | 100.0  | no_br      | 0.2  | 45.5 +/- 3.9  | 89.2 +/- 7.2  | 40.6 +/- 4.4  |

## H7: thoi gian phan ra (giay, trung vi)

| N    | landmark 5%   | landmark 10%   | landmark 25%   | landmark 50%   | MF toan ma tran   |
|:-----|:--------------|:---------------|:---------------|:---------------|:------------------|
| 512  | 0.041         | 0.051          | 0.087          | 0.133          | 0.037             |
| 1024 | 0.139         | 0.214          | 0.710          | 0.850          | 0.138             |
| 2048 | 0.768         | 1.276          | 2.455          | 3.309          | 0.791             |
| 4096 | 2.990         | 5.099          | 11.512         | 14.988         | 4.115             |

NMI voi N=2048, 50 vong lap:

| landmark_frac   | NMI   |
|:----------------|:------|
| 0.05            | 100.0 |
| 0.1             | 99.7  |
| 0.25            | 100.0 |
| 0.5             | 100.0 |
| 1.0             | 100.0 |
