# Tong hop reproduce p-code (SYN regen & Dublin 11K DYNMOGA)

## SYN-FIX

| Method          |   NMI |   NF1 |   ARI |   Modularity |   Step_s |
|:----------------|------:|------:|------:|-------------:|---------:|
| DYNMOGA         | 78.04 | 42.91 | 74.44 |         0.43 |    2.238 |
| DyG-MF          | 68.52 | 88.27 | 71.42 |         0.4  |    0.233 |
| DyG-MF (mu=20%) | 74.11 | 90.67 | 76.76 |         0.44 |    0.252 |
| MF thuong       | 99.33 | 99.3  | 98.96 |         0.56 |    0.089 |
| w/o BR          | 68.52 | 88.27 | 71.42 |         0.4  |    0.198 |
| w/o SEU         | 99.95 | 99.98 | 99.96 |         0.56 |    0.294 |
| w/o TSMF        | 68.55 | 88.29 | 71.44 |         0.4  |    0.179 |

## SYN-VAR

| Method          |    NMI |    NF1 |    ARI |   Modularity |   Step_s |
|:----------------|-------:|-------:|-------:|-------------:|---------:|
| DYNMOGA         |  69.42 |  21.39 |  58.6  |         0.4  |    1.943 |
| DyG-MF          |  65.92 |  51.64 |  60.68 |         0.37 |    0.316 |
| DyG-MF (mu=20%) |  67.83 |  62.4  |  63.66 |         0.4  |    0.328 |
| MF thuong       |  99.52 |  98.14 |  98.85 |         0.63 |    0.097 |
| w/o BR          |  65.76 |  51.95 |  60.57 |         0.37 |    0.284 |
| w/o SEU         | 100    | 100    | 100    |         0.64 |    0.621 |
| w/o TSMF        |  65.91 |  53.92 |  61.19 |         0.38 |    0.235 |

## Dublin 11K

| Method                |   NMI |   NF1 |   ARI |   Modularity |   Step_s |
|:----------------------|------:|------:|------:|-------------:|---------:|
| DYNMOGA               | 90.13 | 35.93 | 53.05 |         0.88 |   72.261 |
| DyG-MF                | 75.71 | 16.73 | 20.21 |         0.53 | 1332.8   |
| MF thuong             | 88.52 | 26.38 | 45.04 |         0.88 |  125.861 |
| Thanh phan lien thong | 84.69 | 22.64 | 35.51 |         0.98 |  nan     |
| w/o BR                | 75.79 | 16.51 | 19.61 |         0.54 | 1214.72  |
| w/o SEU               | 87.47 | 24.5  | 41.1  |         0.84 | 1787.65  |
| w/o TSMF              | 75.22 | 17.37 | 18.39 |         0.57 |  570.878 |

## Verdicts (H-R1..H-R5)

| Hypothesis       | Status   | Detail                                                                                       |
|:-----------------|:---------|:---------------------------------------------------------------------------------------------|
| H-R1             | PASS     | SYN-FIX w/o SEU>DyG-MF 5/5 mean=+31.43; SYN-VAR 5/5 mean=+34.08                              |
| H-R2             | PASS     | SYN-FIX DyG-MF-w/o BR mean=+0.00 wins=0/5; SYN-VAR mean=+0.16 wins=1/5                       |
| H-R3_standard_mf | REPORTED | SYN-FIX DyG-MF-MF thuong mean=-30.81 wins=0/5; SYN-VAR DyG-MF-MF thuong mean=-33.60 wins=0/5 |
| H-R3_dynmoga     | REPORTED | SYN-FIX DyG-MF-DYNMOGA mean=-9.52 wins=0/5; SYN-VAR DyG-MF-DYNMOGA mean=-3.49 wins=0/5       |
| H-R4_CC          | PASS     | NMI(CC, DYNMOGA)=84.69                                                                       |
| H-R5             | PASS     | diffs=[50.18, 42.4, 63.47]                                                                   |
