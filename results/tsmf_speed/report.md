# Tong hop kiem chung toc do TSMF

- **H-T1 (chuan doan exact_eig O(n^3), esP.m / Table 3):** PASS (`ratios={512: 11.69, 1024: 5.76, 2048: 4.09, 4096: 7.18, 8000: 25.8}`, `nmi_gap={512: 0.0, 1024: 0.46, 2048: 0.25, 4096: -25.76}`). note: N=4096 w/o TSMF moi chay 5 vong nen NMI 71.9 vs 97.7
- **H-T2a (u=0.50 vs w/o TSMF SVD, 4thr):** FAIL (`8K_r64=1.00x (nmi_gap=0.09), 8K_r256=1.31x, 16K_r64=1.02x`)
- **H-T2b (toc do, u=0.05 vs w/o TSMF SVD, 4thr):** PASS (`8K_r64=2.51x, 8K_r64_blk=2.73x, 8K_r256=2.21x, 16K_r64=2.72x`)
- **H-T2b (NMI BD8K 3 do thi x 10 snapshot, no_seu):** PASS (`u=0.05`: `99.91`, `u=0.10`: `99.98`)
  - *luu y: dong 'w/o TSMF (svd, mu, no_seu)' trong bd8k_acc.csv thuc te co variant=no_tsmf (SEU 16% bat o t=1..9)*
- **H-T3a (pha phan ra vs StandardMF, u=0.05, 4thr, SEU):** PASS (`8K_r64 vs SMF(r) sparse=2.13x, dense=1.58x, SMF(k) sparse=1.48x, 16K_r64 vs SMF(r) sparse=4.35x`)
- **H-T3b (toan tuyen total_step_s, sparse):** FAIL (`8K_r64 ft_sp=134.07s vs smf_sp=7.37s`)
- **H-T4 (buc tuong RAM):** PARTIAL (`dense_sigkill_9=9/9 (30K/50K/100K); SMF_sparse_OK=[{'Dataset': '30K_muw02', 'peak_ram_mb': 5729.7, 'wall_s': 285.3, 'factorize_s': 117.7}, {'Dataset': '100K_orig', 'peak_ram_mb': 1377.7, 'wall_s': 177.7, 'factorize_s': 65.8}]; BlockSparse_30K=[{'status': 'TIMEOUT', 'wall_s': 900.3}]; BlockSparse_100K=[{'status': 'OK', 'peak_ram_mb': 2019.3, 'wall_s': 647.2, 'factorize_s': 24.7}]`)
- **H-T5 (do truc tiep 30K r=1000):** MEASURED (`30K_muw02 r=1000 u=0.50 s=50: fac(L=1,2,5)=[73.69, 118.58, 243.87]s, prep=31.14s, slope12=44.89s/it, slope25=41.76s/it (slope_diff=7.21%, raw_TL/L_spread=41.12%), est_50it=36.0min/snap`)

## Cay quyet dinh 4 nhanh
- **Nhanh 1 (co che O(n^3) cua paper):** DAT — tai lap duoc tang toc khi dung `exact_eig` (25.8x tai 8K), chi giai thich §4.4/Table 3, khong dung rieng de tuyen bo thang MF thuong.
- **Nhanh 2 (TSMF nhanh hon SVD va MF thuong o pha phan ra khi giam u):** DAT — chi dung khi sua no Eq. 11, dung 4 luong, va giam `u <= 0.05` (khong phai `u=0.50` cua paper).
- **Nhanh 3 (gioi han toan hoc o u=0.50 & nut that ngoai TSMF):** XAC NHAN — o `u=0.50` khong thang on dinh `w/o TSMF (svd)`, va toan tuyen bi nghẽn boi `KMeans` + `PPMI` (95-98% thoi gian buoc).
- **Nhanh 4 (gioi han tai nguyen RAM/CPU o 30K-100K):** XAC NHAN MOT PHAN — ban ma tran dac bi OOM kill (-9) o 30K/50K/100K, NHUNG `StandardMF (sparse)` chay tron ven 30K (5.73 GB, 285 s) va 100K (1.38 GB, 178 s).
