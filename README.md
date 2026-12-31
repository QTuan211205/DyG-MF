# DyG-MF — Cài đặt lại & Thực nghiệm phân tích

Repository này phục vụ việc cài đặt lại và phân tích bài báo **DyG-MF**: *Revisiting Dynamic Graph Clustering via Matrix Factorization* (WWW '25 / [arXiv:2502.06117](https://arxiv.org/abs/2502.06117)).

Mã nguồn gồm hai nhánh song song:
- **Mã MATLAB gốc của tác giả** (`matlab/`), kèm một số file bổ sung của nhóm (`PMI.m`, `standard_MF.m`, `run_experiments.m`, `Initialize3.m`).
- **Bản cài đặt lại bằng Python** (`reproduction/`, `scripts/`, `tests/`) bám sát công thức trong bài báo, kèm hệ thống kiểm chứng giả thuyết (H1–H13), thử nghiệm cạnh nhiễu, mở rộng quy mô Birth-Death 8.000 nút, chẩn đoán dữ liệu thực và công cụ minh họa từng bước.

> **Nguồn chân lý:** Mọi con số chuẩn nằm trong nhật ký chỉ ghi thêm [results/runs.csv](results/runs.csv) và các file CSV trong `results/`. Lịch sử thay đổi giữa các phiên bản xem [docs/versions.md](docs/versions.md); tổng hợp phát hiện đã xác nhận và các giới hạn xem [docs/findings.md](docs/findings.md).

---

## 1. Pipeline tổng thể của project

```mermaid
flowchart TB
    subgraph S1 ["1. Dữ liệu & Chuẩn bị"]
        D_SYN["Đồ thị tổng hợp SYN<br/>reproduction/dataset.py<br/>SYN-FIX · SYN-VAR · gen_syn2<br/>(giữ cạnh / sinh lại cạnh)"]:::data
        D_BD100["Birth-Death 100K & bộ sinh Greene<br/>data/birthdeath_100k/"]:::data
        S_PRE_BD["scripts/prepare_birthdeath.py<br/>Cắt mẫu 2.394 nút (seed 0)"]:::data
        D_BDSMP["Mẫu Birth-Death 2.394 nút<br/>data/samples/birthdeath_sample_*.csv"]:::data
        D_BD8K["Birth-Death 8.000 nút (3 đồ thị)<br/>bench_birthdeath · seed 1–3 · mixing 0.2"]:::data
        D_REAL_RAW["Dữ liệu thực thô (data/real/raw/)<br/>wiki-Elec · JODIE · Dublin · Flickr mẫu"]:::data
        S_PRE_REAL["scripts/prepare_real.py --full<br/>Nhãn Louvain · 5 snapshot rời"]:::data
        D_WIKI["wiki-Elec 7.189 nút<br/>data/real/wiki_elec_full/"]:::data
        S_DIAG["scripts/diagnose_real_nmi.py<br/>Chẩn đoán nhãn, Q & trần Louvain"]:::exp
    end

    subgraph S2 ["2. Lõi mô hình, Khóa cấu hình & Đóng gói Kaggle"]
        CORE["Lõi Python & Đánh giá<br/>dygmf.py · landmarks.py · models.py · metrics.py"]:::ref
        TUNE["Chọn r trên validation seeds 100–102<br/>reproduction/tune.py (--tune)"]:::config
        CFG["Cấu hình đã khóa (results/config.json)<br/>r=32 · β=20 · α=0.1 · μ=16% · BR=subset_c"]:::config
        NB["Đóng gói & đối chiếu mã chạy Kaggle<br/>scripts/make_notebook.py → notebooks/*.ipynb<br/>Hash CRLF-safe: reproduction/runlog.py"]:::config
    end

    subgraph S3 ["3. Thực nghiệm & Kiểm chứng (Kaggle CPU / Local)"]
        E_MAIN["Exp 1–3: Reproduce, Baselines & Ablation<br/>reproduction/run_experiments.py · Test seeds 0–4"]:::exp
        E_HYP["Kiểm chứng giả thuyết H1–H7<br/>reproduction/hypotheses.py · Seeds 200–209<br/>(config đóng băng riêng, br=full)"]:::exp
        E_NOISE["Thử cạnh nhiễu 0–30% (H8)<br/>reproduction/noise.py · Seeds 300–309"]:::exp
        E_IMP["Cải tiến SEU & Readout (H9–H13)<br/>reproduction/improve.py · Seeds 300–319"]:::exp
        E_8K["Mở rộng quy mô 8.000 nút<br/>scripts/run_birthdeath_8k.py<br/>r=64 · β=20 · subset_c · float32"]:::exp
        E_REAL["Thực nghiệm dữ liệu thực wiki-Elec<br/>scripts/run_real.py<br/>Seeds 0–4 · r=choose_r · float32"]:::exp
    end

    subgraph S4 ["4. Nhật ký chuẩn, Báo cáo, Trực quan hóa & Kiểm thử"]
        CSV["Dữ liệu kết quả chi tiết<br/>results/*.csv · hypotheses/ · birthdeath_8k/ · real/"]:::out
        LOG["Nhật ký chỉ ghi thêm (Nguồn chân lý)<br/>reproduction/runlog.py → results/runs.csv<br/>(Data_hash · Code_hash · tham số thực)"]:::out
        REP["Báo cáo tổng hợp tự động<br/>reproduction/report.py → results/summary_report.md"]:::out
        VIZ["Minh họa từng bước (A0–A7, B1–B4)<br/>scripts/visualize_steps.py → results/figures/steps/<br/>(1 lần chạy seed 0, minh họa cơ chế)"]:::out
        DOCS["Tổng hợp phát hiện & Trình bày<br/>docs/findings.md · docs/versions.md · presentation/"]:::out
        TEST["Kiểm thử hồi quy (163 unit tests)<br/>pytest tests/"]:::ref
    end

    D_BD100 --> S_PRE_BD --> D_BDSMP
    D_BD100 -->|"--generate (Linux)"| D_BD8K
    D_REAL_RAW --> S_PRE_REAL --> D_WIKI
    D_REAL_RAW --> S_DIAG
    D_WIKI --> S_DIAG

    D_SYN --> TUNE --> CFG --> NB
    CORE --> TUNE
    CORE --> NB

    CFG --> E_MAIN
    CFG --> E_NOISE
    CFG --> E_IMP
    CFG --> VIZ

    D_SYN --> E_MAIN
    D_BDSMP --> E_MAIN
    D_SYN --> E_HYP
    D_SYN --> E_NOISE
    D_SYN --> E_IMP
    D_BDSMP --> E_IMP
    D_BD8K --> E_8K
    D_WIKI --> E_REAL
    D_SYN --> VIZ
    D_BDSMP --> VIZ

    E_MAIN --> CSV
    E_HYP --> CSV
    E_NOISE --> CSV
    E_IMP --> CSV
    E_8K --> CSV
    E_REAL --> CSV
    S_DIAG --> CSV

    CSV --> LOG
    CSV --> REP
    LOG --> DOCS
    REP --> DOCS
    VIZ --> DOCS
    TEST -.->|"bảo vệ lõi & dữ liệu"| CORE
    TEST -.->|"khớp trace"| VIZ

    classDef data fill:#e8f4fd,stroke:#257de0,color:#111
    classDef config fill:#fff4e5,stroke:#d97706,color:#111
    classDef exp fill:#eef2ff,stroke:#4f46e5,color:#111
    classDef out fill:#ecfdf5,stroke:#059669,color:#111
    classDef ref fill:#f3f4f6,stroke:#6b7280,color:#111,stroke-dasharray: 4 3
```

### Quy ước tách tập seed

| Tập seed | Mục đích | Kịch bản |
|---|---|---|
| `100–102` | Validation: chọn `r` (không dùng kết quả test để chỉnh tham số) | `reproduction/tune.py` (`--tune`) |
| `0–4` | Test chính cho Exp 1–3 và `wiki-Elec` | `reproduction/run_experiments.py`, `scripts/run_real.py` |
| `200–209` | Xác nhận giả thuyết H1–H7 (ngưỡng chốt trước) | `reproduction/hypotheses.py` |
| `300–309` | Xác nhận nhiễu H8 và các cải tiến SEU H9–H11b, H13 | `reproduction/noise.py`, `reproduction/improve.py` |
| `310–319` | Xác nhận tách BR khỏi cách đọc cụm (H12) | `reproduction/improve.py --only readout` |
| `1–3` *(sinh đồ thị)* | 3 đồ thị Birth-Death 8.000 nút (1 seed mô hình, tham số chốt trước) | `scripts/run_birthdeath_8k.py` |

---

## 2. Pipeline thuật toán DyG-MF trong mỗi snapshot

Bám sát `reproduction/dygmf.py` (`DyGMF.fit_predict`, `_factorize`, `_factorize_subset`, `biclustering`, `read_clusters`) và `reproduction/landmarks.py` (`select_landmarks`, `dynamic_scores`).

```mermaid
flowchart TD
    IN["Đầu vào snapshot t<br/>Ma trận kề A(t) cỡ N × N · số cụm k(t)<br/>Trạng thái trước: C(t-1), H(t-1), M(t-1)"]:::io

    ACT["Bước 0 · Lọc nút hoạt động (dygmf.py)<br/>V(t) = tập nút có bậc ≥ 1"]:::step
    ISO["Nút cô lập (bậc = 0)<br/>Giữ embedding cũ · không vào landmark/SEU<br/>Gán nhãn -1 (bỏ qua khi tính metric)"]:::muted

    PPMI["Bước 1 · Tính ma trận PPMI (models.compute_ppmi)<br/>M(t) đối xứng, không âm, cửa sổ window = 2"]:::step

    LM["Bước 2 · Chọn Landmarks (landmarks.select_landmarks, Eq. 6–7)<br/>K-means trên (M(t) + λ·M(t-1)) / (1 + λ)<br/>Chọn 50% nút gần tâm làm U(t) (w/o TSMF: 100%)"]:::step

    DEC{"t = 0 hoặc<br/>w/o SEU?"}:::decision

    SEU_ALL["Cập nhật toàn bộ D(t) = V(t)<br/>(w/o SEU và t ≥ 1: bật làm mượt α > 0)"]:::branch
    SEU_SEL["Bước 3 · Chọn nút động SEU (landmarks.dynamic_scores)<br/>Top μ nút hoạt động có điểm cao nhất → D(t) (mặc định μ = 16%)<br/>• Paper (full): Eq. 14 trên A trong cửa sổ (t-1, t, t+1)<br/>• Nhóm: norm_seu · prev_seu · PPMI bỏ t+1 · random/oracle"]:::highlight
    STATIC["Nút tĩnh V(t) − D(t)<br/>Giữ nguyên hàng C và cột H từ t-1"]:::muted

    RESTART["(Tùy chọn nhóm init='compact' khi t ≥ 1)<br/>Khởi tạo lại landmark động D(t) ∩ U(t)"]:::opt

    subgraph TSMF ["Bước 4 · Phân rã hai giai đoạn TSMF + Điều chuẩn BR (_factorize)"]
        P1["Giai đoạn I · Khối Landmark (Eq. 15)<br/>M_00 ≈ Φ Ψ trên U(t) × U(t)<br/>PGD cập nhật C[du] (simplex) & H[:, du] ≥ 0 cho du = D(t) ∩ U(t)<br/>(w/o TSMF dừng sau bước này)"]:::step
        P2["Giai đoạn II · s tập con của V(t) − U(t) (Eq. 10–11, 16)<br/>s = 1 (SYN) · s = 10 (Birth-Death, wiki-Elec)<br/>Giải P^i, Q^i cho nút động → C^i = P^i Φ, H^i = Ψ Q^i<br/>Xấp xỉ khối chéo M^ij (Eq. 11) khi s ≥ 2"]:::step
        BR["Điều chuẩn đồ thị hai phía BR (biclustering, Eq. 13)<br/>Cộng β·Tr(F^T L F) vào cập nhật C / P<br/>• subset_c (config hiện tại): trên C^i từng tập con<br/>• subset: trên P^i · full: toàn bộ C · w/o BR: β = 0"]:::opt
        P1 --> P2
        BR -.->|"ràng buộc lặp"| P2
        BR -.->|"chỉ khi br=full"| P1
    end

    READ["Bước 5 · Đọc nhãn cụm (read_clusters, Alg. 1 dòng 20)<br/>• spectral (mặc định): thành phần liên thông đồ thị hai phía C > 10^-6;<br/>  nếu ≠ k(t) thì K-means trên k(t) vector kỳ dị trái của C·D^(-1/2)<br/>• kmeans (tùy chọn): K-means trực tiếp trên C"]:::step

    OUT["Đầu ra snapshot t<br/>labels(t) (nút cô lập = -1) · cập nhật C(t), H(t)<br/>Giải phóng M(t-1) · chuyển (C(t), H(t), M(t)) sang t + 1"]:::io

    IN --> ACT
    ACT -->|"bậc = 0"| ISO
    ACT -->|"bậc ≥ 1"| PPMI --> LM --> DEC
    DEC -->|"Có"| SEU_ALL --> P1
    DEC -->|"Không (t ≥ 1)"| SEU_SEL
    SEU_SEL -->|"không được chọn"| STATIC
    SEU_SEL -->|"nút động D(t)"| RESTART --> P1
    P2 --> READ --> OUT
    ISO -.->|"nhãn -1"| OUT
    STATIC -.->|"giữ hàng C cũ"| READ

    classDef io fill:#e8f4fd,stroke:#257de0,color:#111
    classDef step fill:#eef2ff,stroke:#4f46e5,color:#111
    classDef decision fill:#fff4e5,stroke:#d97706,color:#111
    classDef highlight fill:#fef2f2,stroke:#dc2626,color:#111
    classDef branch fill:#ecfdf5,stroke:#059669,color:#111
    classDef opt fill:#f5f3ff,stroke:#7c3aed,color:#111,stroke-dasharray: 4 3
    classDef muted fill:#f3f4f6,stroke:#6b7280,color:#333
```

### Các biến thể & tùy chọn trong `DyGMF`

| Nhóm | Biến thể / tùy chọn | Mô tả |
|---|---|---|
| **Theo bài báo & ablation chuẩn** | `full` | Eq. 14 gốc (`seu_space="adj"`, `seu_window=(-1, 0, 1)`, `init="dense"`, `readout="spectral"`). |
| | `no_tsmf` | Tắt TSMF (`landmark_frac = 1.0`, BR tính trên toàn bộ `C`). |
| | `no_br` | Tắt số hạng BR (`β = 0`); vẫn giữ cách đọc cụm mặc định qua đồ thị hai phía. |
| | `no_seu` | Cập nhật mọi nút hoạt động ở mỗi snapshot và bật làm mượt thời gian `α > 0` từ `t ≥ 1`. |
| | `random_seu` | Chọn ngẫu nhiên `μ` nút hoạt động để cập nhật (mốc đối chiếu SEU). |
| | `oracle_seu` | Chọn đúng các nút đổi nhãn thật (chẩn đoán cận trên, không dùng khi đánh giá). |
| **Biến thể / thử nghiệm của nhóm** *(không phải phương pháp của paper)* | `norm_seu` | Chuẩn hóa từng số hạng trong Eq. 14 bằng giá trị trung bình của nó trước khi cộng. |
| | `prev_seu` | "SEU so với t-1": điểm bằng độ lệch tâm cụm so với snapshot `t-1` (bỏ `t+1` và bỏ số hạng cấu trúc). |
| | `seu_space="ppmi"`, `seu_window=(-1, 0)` | "PPMI, bỏ t+1": tính Eq. 14 trên ma trận PPMI thay vì ma trận kề và bỏ `t+1`. |
| | `init="compact"` | "Khởi tạo gọn": snapshot đầu hạng thấp (`≤ k + 1`); landmark động khởi tạo lại mỗi bước (không dùng với `no_seu`). |
| | `readout="kmeans"` | K-means trực tiếp trên `C`, bỏ qua bước đồ thị hai phía. |

Chi tiết thiết kế và các điểm bài báo bỏ ngỏ: [docs/superpowers/specs/2026-12-16-dygmf-faithful-reproduction-design.md](docs/superpowers/specs/2026-12-16-dygmf-faithful-reproduction-design.md).

---

## 3. Cấu trúc thư mục

| Thư mục | Nội dung |
|---|---|
| `reproduction/` | Lõi thuật toán (`dygmf.py`, `landmarks.py`, `models.py`), sinh/đọc dữ liệu (`dataset.py`, `real_dataset.py`), metrics (`metrics.py`), tinh chỉnh (`tune.py`), kịch bản thực nghiệm (`run_experiments.py`, `hypotheses.py`, `noise.py`, `improve.py`), báo cáo & nhật ký (`report.py`, `runlog.py`). |
| `scripts/` | Chuẩn bị dữ liệu (`prepare_birthdeath.py`, `prepare_real.py`), chạy Birth-Death 8K & dữ liệu thực (`run_birthdeath_8k.py`, `run_real.py`), chẩn đoán dữ liệu thực (`diagnose_real_nmi.py`), trực quan hóa từng bước (`visualize_steps.py`, `steps_trace.py`, `steps_figures.py`), đồng bộ notebook Kaggle (`make_notebook.py`). |
| `tests/` | Bộ kiểm thử hồi quy cho `reproduction/` và `scripts/` (163 unit tests). |
| `notebooks/` | Notebook chạy thực nghiệm trên Kaggle ([kaggle_dygmf_reproduction.ipynb](notebooks/kaggle_dygmf_reproduction.ipynb)). |
| `data/birthdeath_100k/` | Dữ liệu Birth-Death 100K nút do tác giả cung cấp và file chạy Linux `bench_birthdeath` (bộ sinh động của Derek Greene, gói `gen-dynamic-20161220`, GPL v2). |
| `data/samples/` | Mẫu nhỏ cắt từ Birth-Death (2.394 nút, seed 0) và mẫu Flickr không nhãn. |
| `data/real/` | Tài liệu mô tả dữ liệu thực ([data/real/README.md](data/real/README.md)); file thô (`data/real/raw/`) nằm trong `.gitignore`. |
| `results/` | Đầu ra CSV, cấu hình đã khóa ([config.json](results/config.json)), nhật ký chuẩn ([runs.csv](results/runs.csv)), báo cáo ([summary_report.md](results/summary_report.md)), kết quả giả thuyết (`hypotheses/`), Birth-Death 8K (`birthdeath_8k/`), dữ liệu thực (`real/`), và hình minh họa từng bước (`figures/steps/`). |
| `docs/` | Phát hiện đã xác nhận ([findings.md](docs/findings.md)), lịch sử các version ([versions.md](docs/versions.md)), đặc tả thiết kế và kế hoạch (`docs/superpowers/`). |
| `presentation/` | Slide báo cáo và hệ thống thiết kế ([DESIGN_SYSTEM.md](presentation/DESIGN_SYSTEM.md)). |
| `matlab/` | Mã nguồn MATLAB gốc của tác giả (`Algorithm/`, `Initialization/`, `Baselines/`) cùng một số file bổ sung của nhóm (`PMI.m`, `standard_MF.m`, `run_experiments.m`, `Initialize3.m`). |

---

## 4. Cài đặt & Hướng dẫn chạy

### Yêu cầu Python
`numpy`, `scipy`, `scikit-learn`, `pandas`, `joblib`, `networkx`, `matplotlib`, `tabulate` (cho báo cáo Markdown), `pytest` (cho kiểm thử).

### Lưu ý thực thi
- Các thực nghiệm dài chạy trên **Kaggle CPU** (thuần NumPy/SciPy, không cần GPU); máy local chỉ chạy unit test, smoke test nhỏ và vẽ minh họa.
- Khi đo/chạy cục bộ trên máy nhiều nhân CPU, nên đặt `OPENBLAS_NUM_THREADS=4` để tránh OpenBLAS chiếm quá nhiều luồng làm chậm đáng kể trên Birth-Death.

### Các lệnh thường dùng *(chạy từ thư mục gốc repo)*

```bash
# Kiểm thử đơn vị & hồi quy
python -m pytest tests -q

# Tinh chỉnh r trên validation seeds 100-102 và chạy Exp 1-3 trên test seeds 0-4
python reproduction/run_experiments.py --tune
python reproduction/run_experiments.py

# Kiểm chứng giả thuyết H1-H7 (seeds 200-209)
python reproduction/hypotheses.py [--only seu|beta|speed|report]

# Thử nghiệm cạnh nhiễu 0-30% cho BR (H8, seeds 300-309)
python reproduction/noise.py

# Kiểm chứng cải tiến SEU & tách BR khỏi Readout (H9-H13, seeds 300-319)
python reproduction/improve.py [--only syn|readout|birthdeath]

# Birth-Death 8.000 nút (bước --generate chỉ chạy trên Linux)
python scripts/run_birthdeath_8k.py --generate DIR --seed 1
python scripts/run_birthdeath_8k.py --data DIR --out OUT --method "DyG-MF"

# Dữ liệu thực: chuẩn bị, chẩn đoán cấu trúc/nhãn và chạy mô hình
python scripts/prepare_real.py --full --out data/real/wiki_elec_full
python scripts/diagnose_real_nmi.py --wiki-elec DIR --jodie FILE
python scripts/run_real.py --data data/real/wiki_elec_full --method "DyG-MF" --seed 0

# Minh họa từng bước (sinh A0-A7, B1-B4 vào results/figures/steps/)
python scripts/visualize_steps.py --dataset all --method "DyG-MF" --compare "w/o SEU"

# Đồng bộ Kaggle notebook & tính SHA-256 bỏ qua khác biệt CRLF/LF
python scripts/make_notebook.py
python reproduction/runlog.py FILE...
```

### Chạy mã MATLAB gốc (từ thư mục gốc repo)

```matlab
run('matlab/Algorithm/run_experiments.m')
% Hoặc gọi riêng:
%   Snapshot đầu:          matlab/Algorithm/esP.m
%   Từ snapshot thứ hai:   matlab/Algorithm/dyesP.m
```

---

## 5. Tóm tắt kết quả & Phát hiện chính

### Bảng A — Tái lập trên SYN (giữ cạnh & sinh lại cạnh) và Birth-Death mẫu

NMI (thang 0–100), trung bình trên test seeds `0–4`. Nguồn: `results/exp3_ablation_seu.csv` và [results/summary_report.md](results/summary_report.md) (version hiện hành `buoc7-config-hien-tai`, cấu hình khóa trong [results/config.json](results/config.json): `r = 32`, `β = 20`, `α = 0.1`, `br = "subset_c"`).

| Bộ dữ liệu | Paper | DyG-MF (μ=16%) | DyG-MF (μ=20%) | w/o SEU | SEU so với t-1 *(nhóm)* | MF thường |
|---|---:|---:|---:|---:|---:|---:|
| SYN-FIX (giữ cạnh) | 100\* | 90.6 | 99.6 | 99.9 | 99.7 | 98.7 |
| SYN-FIX (sinh lại cạnh) | 100\* | 68.5 | 74.1 | 99.9 | 99.9 | 99.3 |
| SYN-VAR (giữ cạnh) | 100\* | 76.7 | 85.0 | 99.5 | 96.5 | 98.5 |
| SYN-VAR (sinh lại cạnh) | 100\* | 65.9 | 67.8 | 100.0 | 97.4 | 99.5 |
| SYN-FIX (`gen_syn2`, giữ cạnh) | — | 79.9 | 84.0 | 87.6 | 84.8 | 85.5 |
| SYN-FIX (`gen_syn2`, sinh lại cạnh) | — | 43.2 | 46.4 | 88.1 | 91.6 | 88.9 |
| Birth-Death mẫu (2.394 nút)† | 99.9† *(30K, không so 1-1)* | 71.9 | 72.7 | 100.0 | 91.7 | 98.8 |

*\*Paper không ghi rõ giữ cạnh của nút không đổi cụm hay sinh lại toàn bộ cạnh ở mỗi snapshot, nên mốc Paper đặt chung cho cả hai bản. †Mẫu 2.394 nút cắt từ bộ 100K (1 đồ thị cố định), không có cạnh giữa các cụm có nhãn nên thành phần liên thông đạt NMI 100; không so trực tiếp với bộ 30K của paper.*

### Bảng B — Quan sát trên 3 đồ thị Birth-Death 8.000 nút

Nguồn: `results/birthdeath_8k/` và [results/runs.csv](results/runs.csv) (version `pilot-birthdeath-8k` & `buoc4-birthdeath-8k`). Tham số chốt trước khi xem điểm: `r = 64`, `β = 20`, `br = "subset_c"`, `μ = 16%`, `float32`, 1 seed mô hình mỗi đồ thị.

| Phương pháp | NMI TB (3 đồ thị) | Recall nút đổi cụm | Giây/bước (TB) |
|---|---:|---:|---:|
| DyG-MF (Eq. 14) | 90.4 | 59% | 552 |
| w/o SEU | 100.0 | (toàn bộ) | 1.075 |
| SEU so với t-1 *(nhóm)* | 100.0 | 100% | 426 |
| PPMI, bỏ t+1 *(nhóm)* | 100.0 | 100% | 499 |
| MF thường | 99.8 | — | 21 |

### Các phát hiện chính *(chi tiết & giới hạn xem [docs/findings.md](docs/findings.md))*

1. **SEU (Eq. 14) là nguyên nhân mất điểm chính:** Eq. 14 nhìn cả snapshot `t+1`, khiến ngân sách `μ` phải đủ cho cả nút đổi cụm ở `t` và `t+1` (18,75% ở SYN-FIX, 25% ở SYN-VAR; xác nhận ở H2, H2b, H3). Bỏ `t+1` (cùng PPMI hoặc `prev_seu`) cải thiện rõ rệt, nhưng chưa có bản SEU nào thắng ổn định `w/o SEU` (H13 bác bỏ).
2. **Cách sinh cạnh giữa các snapshot ảnh hưởng mạnh:** Giữ cạnh của các nút không đổi cụm thắng sinh lại toàn bộ cạnh 10/10 seed trên cả SYN-FIX và SYN-VAR (H1).
3. **Bi-clustering Regularization (BR) & Readout:** Chưa thấy số hạng `β·Tr(FᵀLF)` cải thiện NMI trên SYN (H8 bác bỏ), trên Top 5 ngày Dublin `N = 272–410` (H-D2 không đạt `0/5` ngày ở nhiễu 20–30%, E9), hay trên 3 đồ thị Birth-Death 8.000 nút kèm 30% cạnh nhiễu hoạt động (chênh `0,00`, D7). Về readout: trên SYN, đồ thị hai phía hơn K-means trên `C` (H12); trên Dublin, K-means trên `C` thường hơn ở nhiễu 20–30% (H-D3); trên Birth-Death 8K chênh dưới `0,2` điểm. Chưa thử trên Birth-Death 30K hay Dublin 11K gốc, nên **không** kết luận tuyệt đối BR vô ích nói chung.
4. **Hiệu năng:** SEU giảm thời gian chạy trong nội bộ DyG-MF (nhanh hơn ~6,5× ở N=2.048 và ~2,2–2,5× ở N=8.000 so với `w/o SEU`), nhưng trong bản cài đặt Python chưa tối ưu này, `StandardMF` vẫn nhanh hơn mọi biến thể DyG-MF trên 20× ở N=8.000 với NMI tương đương.
5. **Dữ liệu thực (`wiki-Elec`, `JODIE`, `Dublin`):** Trên `wiki-Elec` (7.189 nút, 5 snapshot rời), nhãn Louvain tĩnh gắn với giai đoạn thời gian (trần NMI Louvain từng snapshot chỉ 10,8; modularity đáng tin hơn: MF thường `0.208`, `w/o SEU` `0.199`, DyG-MF `0.101`) và mỗi snapshot có 55–65% nút mới vượt ngân sách `μ = 16%`. Chẩn đoán E7 cho thấy **JODIE Wikipedia** khớp mô tả mạng hai phía user–trang và số lượt tương tác của paper hơn (chưa chạy DyG-MF trên JODIE).
6. **Minh họa từng bước:** Các hình trong `results/figures/steps/` (bộ A0–A7 và B1–B4) sinh từ một lần chạy (`seed = 0`) nhằm giải thích cơ chế, không thay thế bằng chứng đa seed.
7. **Kiểm chứng mã MATLAB và file `.p` của tác giả (`results/matlab_audit/`, Mục I trong `docs/findings.md`):** Chạy tự động trên MATLAB R2026b (GitHub Actions, `matlab/run_matlab_audit.m`) xác nhận: (a) `Initialize.p` dựng `H1` (`28 × 32`) là ma trận 0/1 khớp chỉ thị cùng cụm từ nhãn thật `real1` (`DiffRandH = 1,0`, `DiffPermH = 0,0`, `ExactMatchSameClusterH = 0,8125`) và `B1` (`28 × 32`) cũng phụ thuộc trực tiếp vào `real1` (`DiffRandB = 1,0`, `DiffPermB = 0,0`), trong khi `Initialize2.p` và `Initialize3.p` báo lỗi runtime (`v1`, `kk`); (b) chính `dyesP.m` gốc trên `gen_syn2` chỉ đạt `26,4–37,4` NMI khi `realde = 0, BR = 20` (`27,7–40,9` khi `BR = 0`), tăng mạnh khi bơm nút đổi cụm thật vào `realde`, và bật BR (`alpha = 20`) làm giảm NMI ở `12/12` cặp; (c) `DYNMOGA` (`.p`, mặc định `gen=10, popSize=10`) trên đồ thị gộp của Top 5 ngày Dublin chia thành 14–24 cụm (`Q` thấp hơn Louvain `0,12–0,17`, chỉ khớp Louvain `61,4–65,1` NMI).

---

## 6. Tài liệu & Tham chiếu gốc từ repo tác giả

### Môi trường thí nghiệm gốc của tác giả

```text
We use normalized mutual information (NMI) and normalized F1-score (NF1) to measure clustering accuracy.
For baselines, we follow their reported settings to reproduce their model.
And all experimental results are the average of ten runs by random seeds and are conducted on Matlab-2023 with Powergraph, a parallel computation framework, on eight machines.
Each machine consists of 4 Intel i7-4790 3.60-GHz cores, and 16-GB RAM connects via 1-GB Ethernet.
And we use a multiple t-test with Benjamini-Hochberg correction to evaluate whether the difference between baselines and DyG-MF is significant.
```

> **Ghi chú về nguồn bộ sinh Birth-Death:** File `data/birthdeath_100k/bench_birthdeath` là bản build Linux của bộ sinh đồ thị động của **Derek Greene** (`gen-dynamic-20161220`, GPL v2, <http://mlg.ucd.ie/dynamic/>, dựa trên bộ sinh LFR của Lancichinetti và Fortunato). Trích dẫn đúng: *D. Greene, D. Doyle, P. Cunningham, "Tracking the evolution of communities in dynamic social networks", ASONAM 2010*.

<details>
<summary>Danh sách Datasets & Baselines tham chiếu từ bài báo gốc</summary>

#### Datasets

**Artificial Temporal Networks**
- SYN-FIX and SYN-VAR: [A Particle-and-Density Based Evolutionary Clustering Method for Dynamic Networks](http://www.vldb.org/pvldb/vol2/vldb09-404.pdf), Min-Soo Kim and Jiawei Han.
- Green Datasets: [An Evolutionary Multiobjective Approach for Community Discovery in Dynamic Networks](https://staff.icar.cnr.it/pizzuti/pubblicazioni/TKDE2014.pdf), Francesco Folino, Clara Pizzuti.

**Real-World Temporal Networks**
- arXiv Dataset: [Graphs over Time: Densification Laws, Shrinking Diameters and Possible Explanations](https://www.cs.cornell.edu/home/kleinber/kdd05-time.pdf), Jure Leskovec, Jon Kleinberg, Christos Faloutsos.
- Dublin Dataset: [What's in a crowd? Analysis of face-to-face behavioral networks](https://arxiv.org/pdf/1006.1260.pdf), Lorenzo Isella, Ciro Cattuto, and Wouter Van den Broeck.
- Flickr Dataset: [Growth of the flickr social network](https://dl.acm.org/doi/pdf/10.1145/1397735.1397742), Alan Mislove, Hema Swetha Koppula, Krishna P.Gummadi, Peter Druschel, Bobby Bhattacharjee.
- Wikipedia Dataset: [Governance in Social Media: A case study of the Wikipedia promotion process](https://www.cs.cornell.edu/home/kleinber/icwsm10-govern.pdf), Jure Leskovec, Daniel Huttenlocher, Jon Kleinberg.
- Youtube Dataset: [Growth of the flickr social network](https://dl.acm.org/doi/pdf/10.1145/1397735.1397742), Alan Mislove, Hema Swetha Koppula, Krishna P.Gummadi, Peter Druschel, Bobby Bhattacharjee.

#### Baselines Methods

**Coupling Methods**
- CSEA: [A novel network core structure extraction algorithm utilized variational autoencoder for community detection](https://www.sciencedirect.com/science/article/pii/S0957417423002762), Rong Fei, Yuxin Wan, Bo Hu, Aimin Li, Qian Li, **[Source Code](https://github.com/PeterWana/CSEA)**.
- DSCPCD: [Dual Structural Consistency Preserving Community Detection on Social Networks](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=10017356), Yuyao Wang, Jie Cao, Zhan Bu, Jia Wu, and Youquan Wang, **[Source Code](https://github.com/wyy-cs/DSCPCD)**.

**Two-stage Methods**
- SepNE: [Sepne: Bringing separability to network embedding](https://arxiv.org/pdf/1811.05614.pdf), Ziyao Li, Liang Zhang, Guojie Song. (Contact to authors for codes).
- Deepwalk: [DeepWalk: Online Learning of Social Representations](https://arxiv.org/pdf/1403.6652.pdf), Bryan Perozzi, Rami Al-Rfou, Steven Skiena. [Source Code](https://github.com/phanein/deepwalk).
- node2vec: [node2vec: Scalable Feature Learning for Networks](https://arxiv.org/pdf/1607.00653.pdf), Aditya Grover, Jure Leskovec, **[Source Code](https://github.com/aditya-grover/node2vec)**.
- LINE: [LINE: Large-scale Information Network Embedding](https://arxiv.org/pdf/1503.03578.pdf), Jian Tang, Meng Qu, Mingzhe Wang, Ming Zhang, Jun Yan, Qiaozhu Mei, **[Source Code](https://github.com/tangjianpku/LINE)**.
- RNNGCN: [Interpretable Clustering on Dynamic Graphs with Recurrent Graph Neural Networks](https://arxiv.org/pdf/2012.08740.pdf), Yuhang Yao, Carlee Joe-Wong, **[Source Code](https://github.com/yh-yao/InterpretableClustering)**.
- ROLAND: [ROLAND: Graph Learning Framework for Dynamic Graphs](https://arxiv.org/pdf/2208.07239.pdf), Jiaxuan You, Tianyu Du, Jure Leskovec, **[Source Code](https://github.com/snap-stanford/roland)**.

**Evolutionary Methods**
- PisCES: [Global spectral clustering in dynamic networks](https://www.pnas.org/doi/epdf/10.1073/pnas.1718449115), Fuchen Liua, David Choib, Lu Xiea, and Kathryn Roeder, **[Source Code](https://github.com/letitiaLiu/PisCES)**.
- DYNMOGA: [An Evolutionary Multiobjective Approach for Community Discovery in Dynamic Network](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=6573961&tag=1), Francesco Folino and Clara Pizzuti, (Use ours or contact author for code).
- NE2NMF: [Detecting dynamic community by fusing network embedding and nonnegative matrix factorization](https://www.sciencedirect.com/science/article/pii/S0950705121002240), Dongyuan Li, Xiaoxiong Zhong, Zengfa Dou, Maoguo Gong, Xiaoke Ma. (Use ours or contact authors for code).
- RTSC: [Robust Dynamic Clustering for Temporal Networks](https://dl.acm.org/doi/pdf/10.1145/3459637.3482473), Jingyi You, Chenlong Hu, Hidetaka Kamigaito, Kotaro Funakoshi, Manabu Okumura, (Contact authors for code).

</details>

## License

The software is distributed under 3-Clause BSD License (https://opensource.org/licenses/BSD-3-Clause).

## Acknowledgements

We are very grateful to all the reviewers for taking the time to help us review the paper!!
