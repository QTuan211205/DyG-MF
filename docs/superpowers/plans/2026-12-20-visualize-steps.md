# Trực quan hóa từng bước của DyG-MF: plan triển khai

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Một lệnh sinh PNG cho từng bước của DyG-MF (bộ A) và hình theo dấu nút bị SEU bỏ sót (bộ B), từ chính lần chạy của code và cấu hình thực nghiệm.

**Architecture:** Chạy `DyGMF.fit_predict` bình thường, rồi tính lại PPMI, landmark và điểm SEU ở ngoài bằng các hàm của `reproduction` (cách 3 trong spec). Một test cố định so phần tính lại với `out["landmarks"]` và `out["dynamic"]` để bắt lệch. Ba file: tính dữ liệu (`steps_trace.py`), vẽ (`steps_figures.py`), lệnh (`visualize_steps.py`).

**Tech Stack:** Python, numpy, scipy (`linear_sum_assignment`), matplotlib, networkx, pytest.

**Spec:** `docs/superpowers/specs/2026-12-20-visualize-steps-design.md`

## Global Constraints

- Không sửa `reproduction/`. Chỉ thêm file trong `scripts/`, `tests/`, và một dòng trong `AGENTS.md`.
- Dataset từ `run_experiments.DATASETS` (`"SYN-FIX"`, `"SYN-VAR"`, `run_experiments.BIRTH`); tham số `{**run_experiments.params_for(config, name), **METHOD_PARAMS[method]}`, `config` đọc từ `results/config.json`; số cụm `run_experiments.cluster_counts(truth)`.
- Mọi giá trị tính lại lấy từ thuộc tính của `model` (`window`, `dtype`, `lam`, `landmark_frac`, `seed`, `seu_window`, `seu_structure`, `seu_space`, `variant`, `dynamic_frac`), không viết lại hằng số.
- Seed mặc định 0. Chỉ PNG. Không dependency mới.
- Chữ trong hình: tiếng Việt có dấu; tên phương pháp giữ như trong code. Console in tiếng Việt không dấu như phần còn lại của repo.
- Mọi hình có dòng chân: dataset, phương pháp, μ, cách sinh cạnh (`run_experiments.DATA_NOTES`), seed, "một lần chạy, không phải bằng chứng". Hình B thêm "Eq. 14 đúng công thức paper" khi `--method` là `DyG-MF`.
- Không áp dụng `presentation/DESIGN_SYSTEM.md`. Màu kiểm tra bằng skill `dataviz`; quy tắc không làm sai lệch dữ liệu theo skill `scientific-visualization`.
- Chạy local. Commit chỉ khi người dùng đồng ý; push phải hỏi trước.
- Sau khi chạy hình thật, ghi quan sát vào `docs/findings.md` (bắt buộc theo AGENTS.md).

## Review Focus

1. **SYN-VAR đổi số cụm (4 → 8 → 4):** nhãn 0-7 phải giữ cùng màu ở mọi snapshot, nhãn -1 màu xám. Test ở Task 3 (`test_label_colors_stable_across_snapshots`).
2. **Nút nhãn -1 và nút không có cạnh (Birth-Death):** không được tính là "đổi cụm", không được chọn làm nút theo dấu. Test ở Task 2 (`test_moved_nodes_ignore_unlabeled_and_isolated`).
3. **`--t` bằng snapshot cuối:** không có t+1; A0 chỉ vẽ các snapshot có thật. Test ở Task 5 (`test_last_snapshot_renders`).
4. **`--t 0`:** chưa có SEU và chưa có C_{t-1}; phải báo lỗi rõ, không vẽ hình sai. Test ở Task 5 (`test_t_zero_rejected`).
5. **Tên phương pháp có dấu phẩy, dấu cách, dấu +** (`"PPMI, bo t+1"`): tên thư mục phải hợp lệ trên Windows và không trùng nhau. Test ở Task 5 (`test_slug_is_safe_and_unique`).

---

### Task 1: Tính lại dữ liệu trung gian và test cố định

**Files:**
- Create: `scripts/steps_trace.py`
- Test: `tests/test_visualize_steps.py`

**Interfaces:**
- Consumes: `reproduction.models.compute_ppmi`, `reproduction.landmarks.select_landmarks`, `dynamic_scores`, `top_dynamic`, `reproduction.run_experiments` (`DATASETS`, `BIRTH`, `METHODS`, `params_for`, `cluster_counts`), `reproduction.improve.SYN_METHODS`.
- Produces:
  - `METHOD_PARAMS: dict[str, dict]`: hợp của `run_experiments.METHODS` và `improve.SYN_METHODS`, bỏ `"MF thuong"`. Tên trùng mà tham số khác thì `raise ValueError` lúc import.
  - `DATASETS: dict[str, str] = {"syn_fix": "SYN-FIX", "syn_var": "SYN-VAR", "birthdeath": BIRTH}`.
  - `SCORE_VARIANTS = ("full", "prev_seu", "norm_seu")`.
  - `load_dataset(key: str, seed: int) -> tuple[list[np.ndarray], list[np.ndarray]]`.
  - `build_model(key: str, method: str, seed: int, config: dict, **overrides) -> DyGMF`. Tên sai thì `raise KeyError` kèm danh sách tên hợp lệ.
  - `@dataclass Trace`: `dataset: str`, `method: str`, `graphs`, `truth`, `ks: list[int]`, `active: list[np.ndarray]`, `model: DyGMF`, `out: dict`, `M: list[np.ndarray]`, `landmarks: list[np.ndarray]`, `partitions: list[np.ndarray]`, `scores: list[np.ndarray | None]` (`None` ở t = 0 và với variant không thuộc `SCORE_VARIANTS`).
  - `recompute(model: DyGMF, graphs, ks) -> tuple[M, landmarks, partitions, scores]`.
  - `selected_from_scores(scores: np.ndarray, active: np.ndarray, frac: float) -> np.ndarray`.
  - `run_trace(graphs, truth, model, dataset: str = "", method: str = "") -> Trace`.

- [x] **Step 1: Viết test cố định (sẽ fail)**

Đầu file import `json`, `re`, `Path`, `numpy as np`, `pytest`, `DyGMF`, `generate_syn_fix`, `from scripts import steps_trace`, và `ROOT = Path(__file__).resolve().parents[1]`. Task 3 thêm `from scripts import steps_figures`, Task 5 thêm `from scripts import visualize_steps`, để test của các task trước vẫn chạy được.

```python
DRIFT_METHODS = ["DyG-MF", "Eq. 14 chuan hoa", "SEU so voi t-1", "Eq. 14 tren PPMI", "PPMI, bo t+1", "DyG-MF, gon", "w/o TSMF"]

def small_graph():
    """SYN-FIX 64 nut, 4 snapshot, giu canh; 6 nut khong co canh o snapshot 0 de di qua nhanh `active`."""
    graphs, truth = generate_syn_fix(0, n=64, T=4, edges="keep")
    graphs[0][:6] = 0; graphs[0][:, :6] = 0
    truth = [np.where(A.any(axis=1), y, -1) for A, y in zip(graphs, truth)]
    return graphs, truth

@pytest.mark.parametrize("method", DRIFT_METHODS)
def test_recompute_matches_model(method):
    """
    Test nay ton tai vi scripts/steps_trace.py chep logic cua DyGMF.fit_predict (prepare() va phan chon SEU).
    Fail nghia la model da doi: sua steps_trace.py cho khop, khong sua test cho qua.
    """
    graphs, truth = small_graph()
    model = DyGMF(seed=0, r=16, n_iter=2, n_subsets=2, **steps_trace.METHOD_PARAMS[method])
    tr = steps_trace.run_trace(graphs, truth, model)
    for t in range(len(graphs)):
        assert np.array_equal(tr.landmarks[t], tr.out["landmarks"][t])
        if t > 0 and tr.scores[t] is not None:
            chosen = steps_trace.selected_from_scores(tr.scores[t], tr.active[t], model.dynamic_frac)
            assert np.array_equal(chosen, tr.out["dynamic"][t])

def test_method_params_cover_both_tables_without_mf():
    assert "MF thuong" not in steps_trace.METHOD_PARAMS
    assert {"DyG-MF", "w/o SEU", "PPMI, bo t+1", "SEU so voi t-1", "w/o BR"} <= set(steps_trace.METHOD_PARAMS)

def test_unknown_method_lists_valid_names():
    with pytest.raises(KeyError, match="DyG-MF"):
        steps_trace.build_model("syn_fix", "khong co", 0, {"r": 16})
```

- [x] **Step 2: Chạy, xác nhận fail**

Run: `python -m pytest tests/test_visualize_steps.py -q`
Expected: FAIL, `ImportError` / không có module `scripts.steps_trace`.

- [x] **Step 3: Viết `scripts/steps_trace.py`**

`recompute` chép đúng `prepare(t)` trong `reproduction/dygmf.py:155-159` (PPMI ép `float64` rồi về `model.dtype`; `select_landmarks(M[t], M[t-1] hoặc None, ks[t], round(model.landmark_frac * len(active[t])), model.lam, model.seed, active[t])`) và nhánh `else` ở `dygmf.py:177-183` (`source` là `graphs` nếu `model.seu_space == "adj"`, ngược lại là danh sách PPMI; `partitions` là dict theo snapshot; `normalize=model.variant == "norm_seu"`). Tính landmark cho mọi t, kể cả khi `seu_window` không có t+1. Đầu file ghi một dòng: file này chép logic của `fit_predict`, xem `test_recompute_matches_model`.

- [x] **Step 4: Chạy, xác nhận pass**

Run: `python -m pytest tests/test_visualize_steps.py -q`
Expected: 9 passed.

- [x] **Step 5: Thêm dòng vào `AGENTS.md`** (mục Architecture, sau đoạn về `report.py`): "`scripts/visualize_steps.py` (và `steps_trace.py`) chép logic chọn landmark và SEU của `DyGMF.fit_predict`; sửa `fit_predict` thì chạy `tests/test_visualize_steps.py`."

- [ ] **Step 6: Commit** (khi người dùng đồng ý)

```bash
git add -- scripts/steps_trace.py tests/test_visualize_steps.py AGENTS.md
git commit -m "Add step tracing for figures, with a drift test against fit_predict" -- scripts/steps_trace.py tests/test_visualize_steps.py AGENTS.md
```

### Task 2: Chọn snapshot, nút theo dấu, các đại lượng phụ

**Files:**
- Modify: `scripts/steps_trace.py`
- Test: `tests/test_visualize_steps.py`

**Interfaces:**
- Consumes: `Trace` (Task 1), `reproduction.dygmf.biclustering`.
- Produces:
  - `moved_nodes(truth: list[np.ndarray], active: list[np.ndarray], t: int) -> np.ndarray`: `truth[t] != truth[t-1]`, cả hai ≥ 0, nút thuộc `active[t]`; đã sắp xếp.
  - `missed_nodes(truth, active, dynamic, t) -> np.ndarray`: `moved_nodes` không nằm trong `dynamic[t]`.
  - `default_snapshot(truth, active, dynamic) -> tuple[int, str]`: t ≥ 1 có nhiều nút bị bỏ sót nhất, hòa lấy t nhỏ nhất, không có thì `(1, ...)`. Chuỗi lý do bằng tiếng Việt không dấu, nêu số nút bị bỏ sót.
  - `wrong_nodes(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray`: ghép nhãn bằng Hungarian (`scipy.optimize.linear_sum_assignment` trên bảng đếm), trả về các nút có `y_true ≥ 0` mà nhãn sau khi ghép khác nhãn thật.
  - `traced_nodes(trace: Trace, t: int, limit: int = 3) -> np.ndarray`: lấy từ `missed_nodes`, ưu tiên nút thuộc `wrong_nodes(truth[t], out["labels"][t])`, rồi theo chỉ số tăng dần.
  - `br_value(C: np.ndarray, active: np.ndarray, k: int) -> float`: `float((C[active] * biclustering(C[active], k)[0]).sum())`.
  - `landmark_reconstruction(trace: Trace, t: int) -> tuple[np.ndarray, np.ndarray, float]`: `(M00, PhiPsi, ||M00 - PhiPsi||_F / ||M00||_F)` với `U = out["landmarks"][t]`, `C = out["C"][t]`, `H = out["H"][t]`.

- [x] **Step 1: Viết test (sẽ fail)**

```python
def test_moved_nodes_ignore_unlabeled_and_isolated():
    truth = [np.array([0, 0, 1, -1, 1]), np.array([1, 0, 1, 0, -1])]
    active = [np.arange(5), np.array([0, 1, 2, 3])]
    assert steps_trace.moved_nodes(truth, active, 1).tolist() == [0]

def test_default_snapshot_picks_most_missed_then_earliest():
    truth = [np.array([0, 0, 1, 1])] + [np.array([1, 1, 0, 0]), np.array([0, 0, 1, 1]), np.array([1, 1, 0, 0])]
    active = [np.arange(4)] * 4
    dynamic = [np.arange(4), np.array([0, 1, 2]), np.array([0, 1]), np.array([0, 1])]
    t, reason = steps_trace.default_snapshot(truth, active, dynamic)
    assert t == 2 and "2" in reason

def test_default_snapshot_without_misses_is_one():
    truth = [np.array([0, 1])] * 3
    assert steps_trace.default_snapshot(truth, [np.arange(2)] * 3, [np.arange(2)] * 3)[0] == 1

def test_wrong_nodes_uses_best_matching():
    assert steps_trace.wrong_nodes(np.array([0, 0, 1, 1, -1]), np.array([5, 5, 9, 5, 9])).tolist() == [3]

def test_reconstruction_error_is_relative():
    graphs, truth = small_graph()
    tr = steps_trace.run_trace(graphs, truth, DyGMF(seed=0, r=16, n_iter=2))
    M00, approx, err = steps_trace.landmark_reconstruction(tr, 1)
    assert M00.shape == approx.shape == (len(tr.out["landmarks"][1]),) * 2 and 0 <= err
```

- [x] **Step 2: Chạy, xác nhận fail**

Run: `python -m pytest tests/test_visualize_steps.py -q`
Expected: FAIL, `AttributeError: module 'scripts.steps_trace' has no attribute 'moved_nodes'`.

- [x] **Step 3: Viết các hàm theo Interfaces ở trên.**

- [x] **Step 4: Chạy, xác nhận pass**

Run: `python -m pytest tests/test_visualize_steps.py -q`
Expected: 14 passed.

- [ ] **Step 5: Commit** (khi người dùng đồng ý), như Task 1 nhưng chỉ hai file.

### Task 3: Hình bộ A

**Files:**
- Create: `scripts/steps_figures.py`
- Test: `tests/test_visualize_steps.py`

**Interfaces:**
- Consumes: `Trace` và các hàm của Task 2; `reproduction.metrics.evaluate_clustering`; `run_experiments.DATA_NOTES`.
- Produces:
  - `class Skip(Exception)`: hình không áp dụng; `str(e)` là lý do (tiếng Việt có dấu, ghi vào `meta.json`).
  - `NODE_LINK_MAX = 300`: `n` lớn hơn thì vẽ heatmap / biểu đồ thay node-link.
  - `label_colors(truth: list[np.ndarray]) -> dict[int, str]`: mỗi nhãn ≥ 0 xuất hiện ở bất kỳ snapshot nào có một màu cố định; `-1` là `"#BDBDBD"`.
  - `shared_layout(graphs: list[np.ndarray], seed: int = 0) -> np.ndarray` (n × 2): `networkx.spring_layout` trên đồ thị hợp mọi snapshot.
  - `footer(trace: Trace, t: int) -> str`: dòng chân theo Global Constraints.
  - Mỗi hàm `(trace: Trace, t: int) -> matplotlib.figure.Figure`, gặp bước không áp dụng thì `raise Skip`:
    `fig_input`, `fig_ppmi`, `fig_landmarks`, `fig_seu(trace, t, highlight: np.ndarray | None = None)`, `fig_tsmf`, `fig_br`, `fig_readout`.
  - `FIGURES_A: dict[str, Callable] = {"A0_input": fig_input, "A1_ppmi": fig_ppmi, "A2_landmarks": fig_landmarks, "A3_seu": fig_seu, "A4_tsmf": fig_tsmf, "A5_br": fig_br, "A6_readout": fig_readout}`. A7 ở Task 4.

Nội dung từng hình theo bảng "Bộ A" của spec. Các điểm spec chốt:
- A0: các snapshot t-1, t, t+1 có thật. Node-link, viền đậm cho `moved_nodes(..., t)`; `n > NODE_LINK_MAX` thì heatmap ma trận kề, nút sắp theo `truth[t]`.
- A3: `raise Skip` khi `trace.scores[t] is None`. Vạch ngưỡng ở hạng `ceil(model.dynamic_frac * len(active[t]))`. Panel 2: recall theo t của lần chạy này, dùng `moved_nodes`; chú thích "không tính nút mới xuất hiện".
- A4: tiêu đề panel 2 ghi sai số tương đối từ `landmark_reconstruction`.
- A5: ghi `Tr(FᵀLF)` từ `br_value`, kèm "tính trên toàn bộ C, model tính theo từng tập con". `model.beta == 0` thì ghi "BR tắt" nhưng vẫn vẽ.
- A6: Birth-Death (dataset `BIRTH`) thêm chú thích: giữa các cộng đồng có nhãn không có cạnh nào, nên tách theo thành phần liên thông đã đủ đúng nhãn.
- `w/o TSMF`: A2 ghi "toàn bộ nút là landmark".

- [x] **Step 1: Viết test (sẽ fail)**

```python
@pytest.fixture(scope="module")
def traces():
    graphs, truth = small_graph()
    run = lambda m: steps_trace.run_trace(graphs, truth, DyGMF(seed=0, r=16, n_iter=2, **steps_trace.METHOD_PARAMS[m]), "SYN-FIX", m)
    return {m: run(m) for m in ("DyG-MF", "w/o SEU", "w/o BR", "w/o TSMF")}

@pytest.mark.parametrize("name", list(steps_figures.FIGURES_A))
def test_every_a_figure_renders(traces, name):
    fig = steps_figures.FIGURES_A[name](traces["DyG-MF"], 1)
    assert fig.axes

def test_seu_skipped_without_seu(traces):
    with pytest.raises(steps_figures.Skip):
        steps_figures.fig_seu(traces["w/o SEU"], 1)

def test_label_colors_stable_across_snapshots():
    truth = [np.array([0, 1, -1]), np.array([0, 7, 1])]
    colors = steps_figures.label_colors(truth)
    assert set(colors) == {-1, 0, 1, 7} and len(set(colors.values())) == 4

def test_large_graph_uses_heatmap(traces, monkeypatch):
    monkeypatch.setattr(steps_figures, "NODE_LINK_MAX", 10)
    assert steps_figures.fig_input(traces["DyG-MF"], 1).axes
```

- [x] **Step 2: Chạy, xác nhận fail**

Run: `python -m pytest tests/test_visualize_steps.py -q`
Expected: FAIL, không import được `scripts.steps_figures`.

- [x] **Step 3: Viết `scripts/steps_figures.py`.** `matplotlib.use("Agg")` ở đầu file. Kiểm tra bảng màu của `label_colors` bằng script validator của skill `dataviz` (cần phân biệt được 8 nhãn của SYN-VAR).

- [x] **Step 4: Chạy, xác nhận pass**

Run: `python -m pytest tests/test_visualize_steps.py -q`
Expected: 24 passed.

- [ ] **Step 5: Commit** (khi người dùng đồng ý).

### Task 4: Hình bộ B và hình tổng hợp A7

**Files:**
- Modify: `scripts/steps_figures.py`
- Test: `tests/test_visualize_steps.py`

**Interfaces:**
- Consumes: Task 2 (`traced_nodes`, `wrong_nodes`), Task 3 (`fig_seu`, `footer`, `label_colors`, `shared_layout`, `Skip`).
- Produces:
  - `fig_summary(trace: Trace, results_dir: Path) -> Figure`: NMI của `trace.method` cạnh các phương pháp khác cùng dataset. Thứ tự nguồn: `exp3_ablation_seu.csv` (theo snapshot, seed 0-4, trung bình theo seed) nếu có phương pháp đó; nếu không thì `improve_syn.csv` hoặc `improve_birthdeath.csv` (NMI trung bình, ghi seed lấy từ cột `Seed`). Không có ở đâu thì `raise Skip`. Ghi tên file nguồn và seed trên hình.
  - `fig_seu_trace(trace, t, nodes) -> Figure`: gọi `fig_seu(trace, t, highlight=nodes)`, ghi chỉ số từng nút theo dấu.
  - `fig_embedding_trace(trace, compare: Trace, t, nodes) -> Figure`: hàng `out["C"][t-1]` và `out["C"][t]` của các nút, hai phương pháp.
  - `fig_readout_trace(trace, compare, t, nodes) -> Figure`: SYN là node-link ba panel (thật, `trace`, `compare`); `n > NODE_LINK_MAX` thì là bảng (nút, nhãn thật, nhãn sau khi ghép của hai bên).
  - `fig_errors(trace, compare) -> Figure`: NMI và `len(wrong_nodes(...))` theo mọi t, hai phương pháp.
  - `FIGURES_B: dict[str, Callable]` với các khóa `"B1_seu_trace"`, `"B2_embedding_trace"`, `"B3_readout_trace"`, `"B4_errors"`; mọi hàm nhận `(trace, compare, t, nodes)`, hàm nào không dùng tham số thì bỏ qua nó. `nodes` rỗng thì B1-B3 `raise Skip("khong co nut bi bo sot o t")`, B4 vẫn vẽ.

- [x] **Step 1: Viết test (sẽ fail)**

```python
@pytest.mark.parametrize("name", list(steps_figures.FIGURES_B))
def test_every_b_figure_renders(traces, name):
    tr, cmp = traces["DyG-MF"], traces["w/o SEU"]
    nodes = np.array([0, 1])
    assert steps_figures.FIGURES_B[name](tr, cmp, 1, nodes).axes

def test_b_without_traced_nodes_only_errors(traces):
    tr, cmp, empty = traces["DyG-MF"], traces["w/o SEU"], np.array([], dtype=int)
    with pytest.raises(steps_figures.Skip):
        steps_figures.FIGURES_B["B1_seu_trace"](tr, cmp, 1, empty)
    assert steps_figures.FIGURES_B["B4_errors"](tr, cmp, 1, empty).axes

def test_summary_reads_existing_csv(traces):
    assert steps_figures.fig_summary(traces["DyG-MF"], ROOT / "results").axes

def test_summary_skips_unknown_method(traces, tmp_path):
    with pytest.raises(steps_figures.Skip):
        steps_figures.fig_summary(traces["DyG-MF"], tmp_path)
```

- [x] **Step 2: Chạy, xác nhận fail**

Run: `python -m pytest tests/test_visualize_steps.py -q`
Expected: FAIL, `AttributeError: ... has no attribute 'FIGURES_B'`.

- [x] **Step 3: Viết các hàm theo Interfaces ở trên.**

- [x] **Step 4: Chạy, xác nhận pass**

Run: `python -m pytest tests/test_visualize_steps.py -q`
Expected: 31 passed.

- [ ] **Step 5: Commit** (khi người dùng đồng ý).

### Task 5: Lệnh `visualize_steps.py`

**Files:**
- Create: `scripts/visualize_steps.py`
- Test: `tests/test_visualize_steps.py`

**Interfaces:**
- Consumes: `steps_trace` (`DATASETS`, `load_dataset`, `build_model`, `run_trace`, `default_snapshot`, `traced_nodes`), `steps_figures` (`FIGURES_A`, `fig_summary`, `FIGURES_B`, `Skip`).
- Produces:
  - `slug(name: str) -> str`: chữ thường, ký tự không phải `[a-z0-9]` thành `_`, gộp `_` liên tiếp, bỏ `_` ở hai đầu; thêm `_p` nếu tên gốc có `+` để `"PPMI, bo t+1"` và `"PPMI, bo t 1"` không trùng (`"ppmi_bo_t_1_p"`).
  - `main(argv: list[str] | None = None) -> int`: tham số `--dataset {syn_fix,syn_var,birthdeath,all}` (bắt buộc), `--method` (mặc định `"DyG-MF"`), `--compare`, `--seed` (0), `--t`, `--out` (mặc định `results/figures/steps`), `--results` (mặc định `results`, thư mục chứa CSV cho A7). `--t` < 1 hoặc ≥ T thì in lỗi và trả về 2. Tên phương pháp sai thì in danh sách tên và trả về 2.
  - Thư mục ra: `<out>/<dataset key>/<slug(method)>[__vs__<slug(compare)>]/`, gồm `A*.png`, `B*.png` và `meta.json` với các khóa: `dataset`, `method`, `compare`, `seed`, `t`, `t_reason`, `params` (dict thuộc tính model, mảng đổi thành list), `traced_nodes`, `commit` (`git rev-parse --short HEAD`, kèm `+` nếu cây làm việc có thay đổi), `run_seconds`, `skipped` (`{tên hình: lý do}`).
  - PNG lưu với `dpi=200`, `bbox_inches="tight"`, rồi `plt.close(fig)`.

- [x] **Step 1: Viết test (sẽ fail)**

```python
@pytest.fixture
def fast(monkeypatch):
    monkeypatch.setattr(steps_trace, "load_dataset", lambda key, seed: small_graph())
    build = steps_trace.build_model
    monkeypatch.setattr(steps_trace, "build_model", lambda *a, **k: build(*a, **{**k, "r": 16, "n_iter": 2}))

def test_smoke_writes_pngs_and_meta(fast, tmp_path):
    assert visualize_steps.main(["--dataset", "syn_fix", "--method", "w/o SEU", "--out", str(tmp_path)]) == 0
    folder = tmp_path / "syn_fix" / "w_o_seu"
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    assert "A3_seu" in meta["skipped"] and not (folder / "A3_seu.png").exists()
    assert (folder / "A0_input.png").exists() and meta["seed"] == 0 and meta["t"] >= 1

def test_compare_adds_b_figures(fast, tmp_path):
    assert visualize_steps.main(["--dataset", "syn_fix", "--compare", "w/o SEU", "--out", str(tmp_path)]) == 0
    folder = tmp_path / "syn_fix" / "dyg_mf__vs__w_o_seu"
    assert (folder / "B4_errors.png").exists()

def test_last_snapshot_renders(fast, tmp_path):
    assert visualize_steps.main(["--dataset", "syn_fix", "--t", "3", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "syn_fix" / "dyg_mf" / "A0_input.png").exists()

def test_t_zero_rejected(fast, tmp_path, capsys):
    assert visualize_steps.main(["--dataset", "syn_fix", "--t", "0", "--out", str(tmp_path)]) == 2
    assert not any(tmp_path.rglob("*.png"))

def test_unknown_method_rejected(fast, tmp_path, capsys):
    assert visualize_steps.main(["--dataset", "syn_fix", "--method", "khong co", "--out", str(tmp_path)]) == 2
    assert "DyG-MF" in capsys.readouterr().out

def test_slug_is_safe_and_unique():
    names = list(steps_trace.METHOD_PARAMS)
    slugs = [visualize_steps.slug(n) for n in names]
    assert len(set(slugs)) == len(names)
    assert all(re.fullmatch(r"[a-z0-9_]+", s) for s in slugs)
```

- [x] **Step 2: Chạy, xác nhận fail**

Run: `python -m pytest tests/test_visualize_steps.py -q`
Expected: FAIL, không import được `scripts.visualize_steps`.

- [x] **Step 3: Viết `scripts/visualize_steps.py`.** Thêm thư mục gốc repo vào `sys.path` như `scripts/run_birthdeath_8k.py:17-18`. Gọi hàm qua tên module (`steps_trace.load_dataset`, `steps_trace.build_model`), không `from ... import`, để test thay được. Docstring ở đầu file ghi lệnh mẫu. `--dataset all` chạy lần lượt cả ba. Có `--compare` thì chạy thêm một `Trace` cho phương pháp so sánh, cùng dữ liệu và seed. In t đã chọn, lý do, và mỗi hình bị bỏ kèm lý do.

- [x] **Step 4: Chạy, xác nhận pass, rồi chạy toàn bộ test**

Run: `python -m pytest tests -q`
Expected: mọi test pass (các test cũ không đổi).

- [ ] **Step 5: Commit** (khi người dùng đồng ý).

### Task 6: Chạy hình thật và ghi findings

**Files:**
- Create: `results/figures/steps/**` (PNG, `meta.json`)
- Modify: `docs/findings.md`

- [x] **Step 1: Chạy cả 3 dataset**

Run: `python scripts/visualize_steps.py --dataset all --method "DyG-MF" --compare "w/o SEU"`
Expected: 3 thư mục `results/figures/steps/<dataset>/dyg_mf__vs__w_o_seu/`, mỗi thư mục có A0-A7, B1-B4 (hoặc lý do bỏ trong `meta.json`). SYN vài giây, Birth-Death khoảng 2 phút.

- [x] **Step 2: Xem từng hình** (mở PNG). Kiểm tra: chữ không tràn, màu nhãn giống nhau giữa các hình, dòng chân có đủ thông tin, nút theo dấu trong B1-B3 là cùng một tập. Kiểm tra màu và độ tương phản theo skill `scientific-visualization` (`scripts/palette_audit.py`). Sửa rồi chạy lại nếu cần.

- [x] **Step 3: Đối chiếu với số đã có.** Recall trong A3 theo t, trung bình lại, phải gần `results/exp3_seu_recall.csv` (SYN-FIX, DyG-MF, seed 0: 0,9167); khác thì giải thích (A3 không tính nút mới xuất hiện). NMI trong A6 ở mọi t phải trùng `exp3_ablation_seu.csv` seed 0 nếu cùng phương pháp và code model không đổi từ lần chạy đó (so `Code_hash` trong `results/runs.csv`). Lệch thì dừng và tìm nguyên nhân trước khi ghi findings.

- [x] **Step 4: Ghi `docs/findings.md`.** Thêm một mục: quan sát một seed, đường dẫn hình, t đã chọn, số nút bị bỏ sót ở t của mỗi dataset, và các nút theo dấu có bị gán sai nhãn không. Ghi rõ đây là minh họa một lần chạy, không phải bằng chứng mới.

- [ ] **Step 5: Commit** (khi người dùng đồng ý).

```bash
git add -- results/figures/steps docs/findings.md
git commit -m "Add step-by-step figures for SYN-FIX, SYN-VAR and the Birth-Death sample" -- results/figures/steps docs/findings.md
```
