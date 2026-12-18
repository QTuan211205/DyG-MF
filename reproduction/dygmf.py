"""
DyG-MF theo paper (arXiv:2502.06117): M_t ~ C_t H_t, C_t >= 0, C_t 1 = 1, H_t >= 0.

Moi snapshot: chon landmark (Eq. 6-7) -> chon nut dong (Eq. 14) -> phan ra landmark (Eq. 15)
-> phan ra tung tap con (Eq. 10, 11, 16) co bi-clustering regularization -> doc cum tu C.

Cho paper khong ghi ro va lua chon cua nhom: xem docs/superpowers/specs/2026-12-16-*.md, muc 5.
"""
import time

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans

from reproduction.landmarks import dynamic_scores, select_landmarks, top_dynamic
from reproduction.models import compute_ppmi

EPS = 1e-12
VARIANTS = ("full", "no_tsmf", "no_br", "no_seu", "random_seu", "oracle_seu", "prev_seu", "norm_seu")


def project_simplex(X):
    """Chieu tung hang cua X len {x >= 0, sum x = 1}."""
    S = -np.sort(-X, axis=1)
    css = np.cumsum(S, axis=1) - 1.0
    rho = (S - css / np.arange(1, X.shape[1] + 1) > 0).sum(axis=1)
    theta = css[np.arange(len(X)), rho - 1] / rho
    return np.maximum(X - theta[:, None], 0.0)


def _largest_eigenvalue(S):
    """Tri rieng lon nhat cua ma tran doi xung; ma tran lon thi dung Lanczos thay vi tinh het moi tri rieng."""
    if len(S) <= 1500:
        return np.linalg.eigvalsh(S)[-1]
    # Lanczos hoi tu tu duoi len: cong them 1% de buoc 1/L van an toan.
    return 1.01 * eigsh(S, k=1, which="LA", tol=1e-3, v0=np.ones(len(S), dtype=S.dtype), return_eigenvectors=False)[0]


def _top_singular(B, k):
    """k vector ky di lon nhat; ma tran lon thi qua ma tran Gram cua chieu nho hon."""
    k = min(k, min(B.shape))
    if min(B.shape) <= 64:
        U, _, Vt = np.linalg.svd(B, full_matrices=False)
        return U[:, :k], Vt[:k]
    wide = B.shape[0] <= B.shape[1]
    G = B @ B.T if wide else B.T @ B
    w, X = eigh(G, subset_by_index=(len(G) - k, len(G) - 1))
    X, s = X[:, ::-1], np.sqrt(np.maximum(w[::-1], EPS))
    return (X, (B.T @ X / s).T) if wide else (B @ X / s, X.T)


def biclustering(C, k):
    """
    Theorem 2 / Eq. 13. Vi C1 = 1, k vector rieng nho nhat cua Laplacian chuan hoa cua [[0, C], [C^T, 0]]
    la k vector ky di lon nhat cua C D^{-1/2}. Tra ve (X, U) voi Tr(F^T L F) = sum C * X khi F co dinh,
    va U la vector cua cac nut.
    """
    d = np.sqrt(np.maximum(C.sum(axis=0), EPS))
    U, Vt = _top_singular(C / d, k)
    F, G = U / np.sqrt(2.0), Vt.T / np.sqrt(2.0) / d[:, None]
    X = (F ** 2).sum(1)[:, None] + (G ** 2).sum(1)[None] - 2.0 * F @ G.T
    return np.maximum(X, 0.0), U


def read_clusters(C, k, seed=0, readout="spectral"):
    """
    Algorithm 1, dong 20: thanh phan lien thong neu co dung k, neu khong thi K-means tren vector nut.
    readout="kmeans": K-means thang tren C nhu dyesP.m, khong dung do thi hai phia.
    """
    if readout == "kmeans":
        return KMeans(n_clusters=k, random_state=seed, n_init=10).fit_predict(C)
    n, r = C.shape
    rows, cols = np.where(C > 1e-6)
    graph = coo_matrix((np.ones(len(rows)), (rows, n + cols)), shape=(n + r, n + r))
    labels = np.unique(connected_components(graph, directed=False)[1][:n], return_inverse=True)[1]
    if labels.max() + 1 == k:
        return labels
    U = biclustering(C, k)[1]
    U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), EPS)
    return KMeans(n_clusters=k, random_state=seed, n_init=10).fit_predict(U)


def quadratic_gradient(Z, B, Y, linear, alpha=0.0, A=None, anchor=None):
    """Gradient theo Z cua ||Y - Z B||^2 + <linear, Z> + alpha * ||Z A - anchor||^2."""
    grad = 2.0 * (Z @ (B @ B.T) - Y @ B.T) + linear
    if alpha > 0:
        grad += 2.0 * alpha * (Z @ A - anchor) @ A.T
    return grad


def _descend(Z, B, Y, project, steps, linear=0.0, alpha=0.0, A=None, anchor=None):
    """Projected gradient voi buoc 1/L nen ham muc tieu khong tang."""
    if len(Z) == 0:
        return Z
    BB, YB = B @ B.T, Y @ B.T
    if alpha > 0:
        BB, YB = BB + alpha * A @ A.T, YB + alpha * anchor @ A.T
    step = 1.0 / (2.0 * np.linalg.norm(BB, 2) + EPS)
    for _ in range(steps):
        Z = project(Z - step * (2.0 * (Z @ BB - YB) + linear))
    return Z


def _nonneg(Z):
    return np.maximum(Z, 0.0)


class DyGMF:
    def __init__(self, r=16, beta=20.0, alpha=1.0, lam=0.2, landmark_frac=0.5, dynamic_frac=0.16,
                 n_subsets=1, n_iter=50, inner_steps=5, window=2, variant="full", seed=0,
                 seu_window=(-1, 0, 1), seu_structure=True, br="subset", dtype=np.float64,
                 seu_space="adj", init="dense", readout="spectral"):
        if variant not in VARIANTS:
            raise ValueError(f"variant khong hop le: {variant}")
        if br not in ("subset", "subset_c", "full"):
            raise ValueError(f"br khong hop le: {br}")
        if seu_space not in ("adj", "ppmi") or init not in ("dense", "compact") or readout not in ("spectral", "kmeans"):
            raise ValueError(f"tuy chon khong hop le: {seu_space}, {init}, {readout}")
        if init == "compact" and variant == "no_seu":
            raise ValueError("init='compact' can SEU")
        # Ba tuy chon duoi day la cua nhom, gia tri dau la ban theo paper.
        # seu_space: Eq. 14 tinh tren ma tran ke W_t ("adj") hay tren PPMI M_t ("ppmi").
        # init "compact": snapshot dau chi co k cot khac nhau, cac cot con lai giong het nhau; landmark dong duoc khoi tao lai o moi buoc.
        # Khong dung voi no_seu: o do khong co buoc khoi tao lai nen cac cot giong nhau khong bao gio tach ra.
        self.seu_space, self.init, self.readout = seu_space, init, readout
        # "subset": Eq. 13, BR tren do thi nut-landmark P^i cua tung tap con (cach cua Tuan, giong dyesP.m);
        # "subset_c": BR tren do thi nut-dac trung C^i cua tung tap con, ca nut dong lan nut tinh (Theorem 2-3, Fig. 2d);
        # "full": BR tren toan bo C, ke ca landmark (ban truoc khi gop).
        # w/o TSMF khong co tap con nao, nen BR tinh tren C.
        self.br = "full" if variant == "no_tsmf" else br
        self.r, self.alpha, self.lam = r, alpha, lam
        self.beta = 0.0 if variant == "no_br" else beta
        self.landmark_frac = 1.0 if variant == "no_tsmf" else landmark_frac
        self.dynamic_frac, self.n_subsets = dynamic_frac, n_subsets
        self.n_iter, self.inner_steps, self.window = n_iter, inner_steps, window
        self.variant, self.seed, self.dtype = variant, seed, dtype
        self.seu_window, self.seu_structure = ((-1, 0), False) if variant == "prev_seu" else (tuple(seu_window), seu_structure)

    def fit_predict(self, graphs, ks, truth=None):
        """
        graphs: list ma tran ke; ks: so cum tung snapshot; truth chi dung cho variant 'oracle_seu'.
        Tra ve dict: labels, times, dynamic, landmarks, C, H (moi muc la list theo snapshot).
        """
        if max(ks) > self.r:
            raise ValueError("r phai >= so cum lon nhat")
        self.rng = np.random.default_rng(self.seed)
        n, T = len(graphs[0]), len(graphs)
        # V_t la cac nut co canh; nut khong co canh giu embedding cu, khong tinh vao ngan sach, va co nhan -1.
        active = [np.where(A.sum(axis=1) > 0)[0] for A in graphs]
        M, selected = {}, {}

        def prepare(t):
            if t < T and t not in selected:
                M[t] = compute_ppmi(graphs[t].astype(np.float64), self.window).astype(self.dtype, copy=False)
                selected[t] = select_landmarks(M[t], M.get(t - 1), ks[t], round(self.landmark_frac * len(active[t])),
                                               self.lam, self.seed, active[t])

        out = {key: [] for key in ("labels", "times", "dynamic", "landmarks", "C", "H")}
        C = self.rng.dirichlet(np.ones(self.r), n).astype(self.dtype)
        H = None
        for t in range(T):
            start = time.perf_counter()
            prepare(t)
            if H is None:
                H = (self.rng.random((self.r, n)) * 2.0 * M[t].mean()).astype(self.dtype)
                if self.init == "compact":
                    C, H = self._compact_start(H, ks[0])
            if t == 0 or self.variant == "no_seu":
                dynamic = active[t]
            elif self.variant == "random_seu":
                dynamic = active[t][top_dynamic(self.rng.random(len(active[t])), self.dynamic_frac)]
            elif self.variant == "oracle_seu":
                dynamic = np.intersect1d(np.where(truth[t] != truth[t - 1])[0], active[t])
            else:
                if 1 in self.seu_window:
                    prepare(t + 1)
                source = graphs if self.seu_space == "adj" else [M.get(s) for s in range(T)]
                scores = dynamic_scores(source, {s: selected[s][1] for s in selected}, t, self.seu_window, self.seu_structure,
                                        normalize=self.variant == "norm_seu")
                dynamic = active[t][top_dynamic(scores[active[t]], self.dynamic_frac)]
            alpha = self.alpha if (self.variant == "no_seu" and t > 0) else 0.0
            landmarks = selected[t][0]
            if self.init == "compact" and t > 0:
                C, H = self._restart(C, H, np.intersect1d(dynamic, landmarks), 2.0 * M[t].mean())
            C, H = self._factorize(M[t], C, H, landmarks, dynamic, ks[t], alpha, first=t == 0, nodes=active[t])
            labels = np.full(n, -1)
            labels[active[t]] = read_clusters(C[active[t]], ks[t], self.seed, self.readout)
            out["times"].append(time.perf_counter() - start)
            for key, value in (("labels", labels), ("dynamic", dynamic), ("landmarks", landmarks), ("C", C), ("H", H)):
                out[key].append(value)
            M.pop(t - 1, None)  # buoc sau chi con can M[t] va M[t + 1]
        return out

    def _compact_start(self, H, k):
        """k cot dau ngau nhien, cac cot con lai bang 0: chung luon bang nhau, nen snapshot dau co hang nhieu nhat k + 1."""
        C = np.zeros(H.T.shape, self.dtype)
        C[:, :k] = self.rng.dirichlet(np.ones(k), len(C))
        H = H.copy()
        H[k:] = 0.0
        return C, H

    def _restart(self, C, H, nodes, scale):
        """Khoi tao lai landmark dong, de chung khong bat dau tu cum cu."""
        C, H = C.copy(), H.copy()
        C[nodes] = self.rng.dirichlet(np.ones(self.r), len(nodes))
        H[:, nodes] = self.rng.random((self.r, len(nodes))) * scale
        return C, H

    def _factorize(self, M, C, H, U, dynamic, k, alpha, first=False, nodes=None):
        nodes = np.arange(len(C)) if nodes is None else nodes
        C_prev, C, H = C, C.copy(), H.copy()
        is_dynamic = np.zeros(len(C), dtype=bool)
        is_dynamic[dynamic] = True

        # Phan II: M00 ~ Phi Psi, chi cap nhat landmark dong (Eq. 15).
        du = U[is_dynamic[U]]
        M00 = M[np.ix_(U, U)]
        if len(du):
            pos = np.searchsorted(U, du)
            for _ in range(self.n_iter):
                H[:, du] = _descend(H[:, du].T, C[U].T, M00[:, pos].T, _nonneg, self.inner_steps).T
                # O snapshot dau, cac nut ngoai landmark chua co embedding nen BR chi tinh tren landmark.
                linear = 0.0  # Eq. 15 khong co BR
                if self.beta and self.br == "full":
                    placed = U if first else nodes
                    linear = self.beta * biclustering(C[placed], k)[0][np.searchsorted(placed, du)]
                C[du] = _descend(C[du], H[:, U], M00[pos], project_simplex, self.inner_steps,
                                 linear, alpha, np.eye(self.r), C_prev[du])

        others = np.setdiff1d(nodes, U)
        if len(others) == 0:
            return C, H

        # Phan III: C^i = P^i Phi, H^i = Psi Q^i, chi cap nhat nut dong (Eq. 10, 11, 16).
        Phi, Psi = C[U].copy(), H[:, U].copy()
        subsets = np.array_split(self.rng.permutation(others), self.n_subsets)
        # Phan tu xap xi dung cho tap con khac (Eq. 11): M^ij ~ P^i M00 Q^j; nut tinh dung thang C, H da co.
        right, left = np.zeros((len(U), len(C)), self.dtype), np.zeros((len(C), len(U)), self.dtype)
        if self.n_subsets > 1:
            fixed = others[~is_dynamic[others]] if first else others
            right[:, fixed], left[fixed] = Phi @ H[:, fixed], C[fixed] @ Psi
        done = [] if first else [others]
        for idx in subsets:
            idx = np.sort(idx)
            dyn = idx[is_dynamic[idx]]
            if len(dyn):
                # O snapshot dau, tap con chua xu ly chua co embedding nen khong tinh vao Eq. 11.
                known = np.setdiff1d(np.concatenate(done), idx) if done else np.array([], dtype=int)
                P, Q = self._factorize_subset(M, C, H, C_prev, U, idx, dyn, known, Phi, Psi, right, left, k, alpha, first, nodes)
                if self.n_subsets > 1:
                    right[:, dyn], left[dyn] = M00 @ Q, P @ M00
            if first:
                done.append(idx)
        return C, H

    def _factorize_subset(self, M, C, H, C_prev, U, idx, dyn, known, Phi, Psi, right, left, k, alpha, first, nodes):
        """
        Cap nhat tai cho C[dyn], H[:, dyn]. Moi tich deu di qua Phi/Psi (r chieu) nen khong phai lap ma tran |U| x |U|
        trong vong lap; phan Eq. 11 khong doi trong vong lap nen chi tinh mot lan.
        """
        PhiPhi, PsiPsi = Phi.T @ Phi, Psi @ Psi.T
        K, T = right[:, known], left[known]
        KK, TT = K @ K.T, T.T @ T
        KY, TY = M[np.ix_(dyn, known)] @ K.T, T.T @ M[np.ix_(known, dyn)]
        lip_K, lip_T = (_largest_eigenvalue(KK), _largest_eigenvalue(TT)) if len(known) else (0.0, 0.0)
        M_dU, M_Ud, M_di, M_id = M[np.ix_(dyn, U)], M[np.ix_(U, dyn)], M[np.ix_(dyn, idx)], M[np.ix_(idx, dyn)]
        MPsi, PhiM = M_dU @ Psi.T, Phi.T @ M_Ud

        def update_P(P, G, Y, steps, linear=0.0):
            # ||Y - P Phi B||^2 voi G = B B^T, Y = target B^T (da gom so hang tuyen tinh va alpha).
            step = 1.0 / (2.0 * (np.linalg.eigvals(G @ PhiPhi).real.max() + lip_K) + EPS)
            for _ in range(steps):
                grad = ((P @ Phi) @ G - Y) @ Phi.T + linear
                P = project_simplex(P - 2.0 * step * (grad + P @ KK - KY if len(known) else grad))
            return P

        def update_Q(Q, G, Y, steps):
            step = 1.0 / (2.0 * (np.linalg.eigvals(G @ PsiPsi).real.max() + lip_T) + EPS)
            for _ in range(steps):
                grad = Psi.T @ (G @ (Psi @ Q) - Y)
                Q = _nonneg(Q - 2.0 * step * (grad + TT @ Q - TY if len(known) else grad))
            return Q

        P = update_P(np.full((len(dyn), len(U)), 1.0 / len(U), self.dtype), PsiPsi, MPsi, self.inner_steps * 4)
        Q = update_Q(np.zeros((len(U), len(dyn)), self.dtype), PhiPhi, PhiM, self.inner_steps * 4)
        C[dyn], H[:, dyn] = P @ Phi, Psi @ Q
        placed = np.concatenate([U, idx]) if first else nodes
        for _ in range(self.n_iter):
            G = PsiPsi + H[:, idx] @ H[:, idx].T + alpha * np.eye(self.r, dtype=self.dtype)
            Y = MPsi + M_di @ H[:, idx].T + alpha * C_prev[dyn]
            linear = 0.0
            if self.beta and self.br == "full":
                cost = np.zeros_like(C)
                cost[placed] = biclustering(C[placed], k)[0]
                Y = Y - 0.5 * self.beta * cost[dyn]
            elif self.beta and self.br == "subset_c":
                Y = Y - 0.5 * self.beta * biclustering(C[idx], k)[0][np.searchsorted(idx, dyn)]
            elif self.beta:
                linear = 0.5 * self.beta * biclustering(P, k)[0]
            P = update_P(P, G, Y, self.inner_steps, linear)
            C[dyn] = P @ Phi
            Q = update_Q(Q, PhiPhi + C[idx].T @ C[idx], PhiM + C[idx].T @ M_id, self.inner_steps)
            H[:, dyn] = Psi @ Q
        return P, Q
