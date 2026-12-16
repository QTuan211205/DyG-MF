"""
Cai dat lai DyG-MF (Li et al., "Revisiting Dynamic Graph Clustering via Matrix Factorization",
WWW'25, arXiv:2502.06117) va cac baseline MF.

Ky hieu theo bai bao (snapshot t, PMI matrix M_t, nhung C_t (n x r), H_t (r x n), M_t ~ C_t H_t):

  MFClustering(alpha=0)  : MF thuong, Eq.(1)-(2)  min ||M_t - C_t H_t||^2, moi snapshot doc lap.
  MFClustering(alpha>0)  : MF + lam tron thoi gian, Eq.(4) = bien the "w/o TSMF" trong ablation
                           cua bai bao: min ||M_t - C_t H_t||^2 + alpha ||C_t - C_{t-1}||^2.
  DyGMF                  : day du 3 thanh phan
      (1) TSMF  - Temporal Separated MF:
            * chon landmark theo thoi gian (Eq.6-7),
            * phan ra landmark M^00 ~ Phi Psi (Eq.8),
            * chia nut con lai thanh s tap con, C^i = P^i Phi, H^i = Psi Q^i (Thm.1, Eq.10-11).
      (2) BR    - Bi-clustering Regularization (Eq.13): beta * Tr(F^T L_S F) tren do thi hai phia
                  landmark-nut cua tung tap con (Thm.3), L_S la Laplacian chuan hoa.
      (3) SEU   - Selective Embedding Updating (Eq.14-16): chi cap nhat mu% nut co diem bien dong
                  Delta-epsilon lon nhat, cac nut con lai giu nguyen nhung tu snapshot truoc.
      Ablation: selective_updating=False -> "w/o SEU" (cap nhat moi nut, dung Eq.13 co alpha);
                use_br=False -> "w/o BR".

Nhung cho chua ro trong bai bao / chon khac (ghi ro de bao cao):
  * r = so cum (giong code goc: Whole co dung KK cot), khong phai r = 1000 nhu bai bao ghi.
  * So tam landmark rho = so cum (bai bao dung elbow method).
  * Toi uu bang luat nhan (multiplicative update) - mot dang gradient descent co buoc thich nghi.
  * Nhan cum: k-means tren hang cua C da chuan hoa (code goc: kmeans(Whole, ...));
    assign="argmax" de dung dung cach cua bai bao (Sec.3).
  * alpha nhan voi trace(H H^T)/r; beta la trong so TUONG DOI (gradient BR duoc dua ve cung thang voi
    gradient tai tao) - beta = 20 cua bai bao gan voi thang do rieng cua code goc, khong dung truc tiep duoc.
    beta duoc chon bang grid search tren snapshot dau tien (giong quy trinh Sec.5.5 cua bai bao).
  * Eq.14: hai so hang (adjacency va khoang cach tam PMI) duoc chuan hoa theo trung binh truoc khi cong
    (normalize_score=True). normalize_score=False = cong thuc nguyen ban.
  * Thoi gian moi buoc KHONG tinh buoc tinh PPMI (dung chung cho moi phuong phap).
"""
import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
import time
import numpy as np
from sklearn.cluster import KMeans
from reproduction.metrics import evaluate_clustering

EPS = 1e-10


# ---------------------------------------------------------------------------
# Tien xu ly
# ---------------------------------------------------------------------------
def compute_ppmi(A, window_size=2, b=1.0):
    """PPMI kieu NetMF, giong Algorithm/PMI.m: log( vol/(b*T) * sum_r (D^-1 A)^r D^-1 ), cat am."""
    A = np.asarray(A, dtype=np.float64)
    deg = A.sum(axis=1)
    deg[deg == 0] = 1e-12
    vol = deg.sum()
    inv_d = 1.0 / deg
    P = A * inv_d[:, None]
    accum = np.zeros_like(A)
    P_pow = P.copy()
    for r in range(1, window_size + 1):
        accum += P_pow * inv_d[None, :]
        if r < window_size:
            P_pow = P_pow @ P
    val = (vol / b) * accum / window_size
    val[val <= 1e-12] = 1e-12
    M = np.maximum(np.log(val) - np.log(b), 0.0)
    return (M + M.T) / 2.0


def _k_list(k, T):
    return [int(x) for x in k] if np.ndim(k) else [int(k)] * T


def extract_labels(C, k, active, method="kmeans", seed=0):
    """Nhan cum tu nhung C. Nut co lap (bac 0) khong the phan cum -> nhan -1."""
    labels = np.full(C.shape[0], -1, dtype=int)
    Cn = C[active] / (C[active].sum(axis=1, keepdims=True) + EPS)
    if method == "argmax":
        labels[active] = Cn.argmax(axis=1)
    else:
        labels[active] = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(Cn)
    return labels


def _summarize(name, preds, times, ground_truth, embeddings=None):
    steps = []
    if ground_truth is not None:
        for t, (p, y) in enumerate(zip(preds, ground_truth)):
            r = evaluate_clustering(y, p)
            r.update(step=t, time=times[t])
            steps.append(r)
    out = {"model": name, "predictions": preds, "times": times, "step_results": steps,
           "mean_time": float(np.mean(times)), "total_time": float(np.sum(times))}
    for key in ("nmi", "nf1", "ari", "f1"):
        out["mean_" + key] = float(np.mean([s[key] for s in steps])) if steps else None
    if embeddings is not None:
        out["embeddings"] = embeddings
    return out


# ---------------------------------------------------------------------------
# Baseline: MF thuong (Eq.1-2) va MF + temporal smoothing (Eq.4, "w/o TSMF")
# ---------------------------------------------------------------------------
class MFClustering:
    def __init__(self, n_clusters=4, alpha=0.0, n_iter=100, assign="kmeans", seed=0):
        self.n_clusters = n_clusters
        self.alpha = alpha
        self.n_iter = n_iter
        self.assign = assign
        self.seed = seed

    @property
    def name(self):
        return "MF + temporal smoothing (w/o TSMF)" if self.alpha > 0 else "Standard MF"

    def fit_predict(self, graphs, ground_truth=None, k_per_step=None, ppmi=None):
        T, n = len(graphs), graphs[0].shape[0]
        ks = _k_list(k_per_step if k_per_step is not None else self.n_clusters, T)
        r = max(ks)
        rng = np.random.default_rng(self.seed)
        preds, times = [], []
        C_prev = H_prev = None
        for t in range(T):
            M = ppmi[t] if ppmi is not None else compute_ppmi(graphs[t])
            t0 = time.perf_counter()
            smooth = self.alpha > 0 and C_prev is not None
            if smooth:
                C, H = C_prev.copy() + 1e-6, H_prev.copy() + 1e-6
            else:
                C = rng.uniform(0.1, 1.0, (n, r))
                H = rng.uniform(0.1, 1.0, (r, n))
            for _ in range(self.n_iter):
                H *= (C.T @ M) / (C.T @ C @ H + EPS)
                HHt = H @ H.T
                num, den = M @ H.T, C @ HHt
                if smooth:
                    a = self.alpha * np.trace(HHt) / r
                    num, den = num + a * C_prev, den + a * C
                C *= num / (den + EPS)
            active = graphs[t].sum(axis=1) > 0
            preds.append(extract_labels(C, ks[t], active, self.assign, self.seed))
            times.append(time.perf_counter() - t0)
            C_prev, H_prev = C, H
        return _summarize(self.name, preds, times, ground_truth)


# Ten cu giu lai de khong vo code cu
def StandardMF(n_clusters=4, max_iter=100, seed=0, **kw):
    return MFClustering(n_clusters=n_clusters, alpha=0.0, n_iter=max_iter, seed=seed, **kw)


# ---------------------------------------------------------------------------
# DyG-MF
# ---------------------------------------------------------------------------
def _br_penalty(P, k):
    """
    Bi-clustering regularization cho mot tap con (Eq.13, Thm.2-3).
    Do thi hai phia S = [[0, P], [P^T, 0]] (nut x landmark), L = I - D^-1/2 S D^-1/2.
    k vector rieng nho nhat cua L <-> k vector ky di lon nhat cua B = D_u^-1/2 P D_a^-1/2
    (f = [u; v] / sqrt(2)), giong svd2uv.m trong code goc.
    Tr(F^T L F) = sum_{u,a} P_ua ||f_u/sqrt(d_u) - f_a/sqrt(d_a)||^2  -> dao ham theo P_ua.
    """
    du = P.sum(axis=1) + EPS
    da = P.sum(axis=0) + EPS
    B = P / np.sqrt(du)[:, None] / np.sqrt(da)[None, :]
    k = max(1, min(k, min(B.shape) - 1))
    if B.shape[0] <= B.shape[1]:
        # SVD qua ma tran Gram nho hon: B B^T = U S^2 U^T, V = B^T U / S
        w, U = np.linalg.eigh(B @ B.T)
        U, s = U[:, ::-1][:, :k], np.sqrt(np.maximum(w[::-1][:k], EPS))
        V = (B.T @ U) / s
    else:
        w, V = np.linalg.eigh(B.T @ B)
        V, s = V[:, ::-1][:, :k], np.sqrt(np.maximum(w[::-1][:k], EPS))
        U = (B @ V) / s
    Fu = U / np.sqrt(2) / np.sqrt(du)[:, None]
    Fa = V / np.sqrt(2) / np.sqrt(da)[:, None]
    X = (Fu ** 2).sum(1)[:, None] + (Fa ** 2).sum(1)[None, :] - 2 * Fu @ Fa.T
    return np.maximum(X, 0.0)


class DyGMF:
    def __init__(self, n_clusters=4, landmark_ratio=0.5, n_subsets=1, mu=0.16, lam=0.2,
                 beta=0.1, alpha=1.0, n_iter=50, n_iter_landmark=100,
                 selective_updating=True, use_br=True, normalize_score=True,
                 oracle_dynamic=False, assign="kmeans", seed=0):
        self.n_clusters = n_clusters
        self.landmark_ratio = landmark_ratio   # |U_t| / |V| (bai bao: 0.5)
        self.n_subsets = n_subsets             # s (bai bao: 1 cho SYN-FIX/VAR, 50 cho do thi lon)
        self.mu = mu                           # ty le nut dong (bai bao: 16%)
        self.lam = lam                         # lambda trong Eq.6 (bai bao: 0.2)
        self.beta = beta                       # trong so BR (tuong doi, chon bang grid search o t=0)
        self.alpha = alpha                     # lam tron thoi gian, chi dung khi tat SEU (Eq.13)
        self.n_iter = n_iter                   # l1
        self.n_iter_landmark = n_iter_landmark  # l2
        self.selective_updating = selective_updating
        self.use_br = use_br
        self.normalize_score = normalize_score  # chuan hoa 2 so hang cua Eq.14 (xem _dynamics_score)
        # CHI DE CHAN DOAN: tap nut dong = cac nut that su doi nhan (dung ground truth).
        # Cho biet SEU dat duoc gi neu buoc phat hien nut dong la hoan hao.
        self.oracle_dynamic = oracle_dynamic
        self.assign = assign
        self.seed = seed

    @property
    def name(self):
        if not self.selective_updating:
            return "DyG-MF w/o SEU" + ("" if self.alpha > 0 else " (alpha=0)")
        if self.oracle_dynamic:
            return "DyG-MF + SEU oracle (chan doan)"
        if not self.use_br:
            return "DyG-MF w/o BR"
        if not self.normalize_score:
            return "DyG-MF (Eq.14 nguyen ban)"
        return "DyG-MF" if self.mu == 0.16 else f"DyG-MF (mu={self.mu:.0%})"

    # --- Eq.6-7: chon landmark theo thoi gian -------------------------------
    def _select_landmarks(self, M_t, M_prev, active, rho):
        """
        argmin sum_l sum_a ||m_a,t - th_l||^2 + lam ||m_a,t-1 - th_l||^2.
        Voi moi tam th, tong tren bang (1+lam)||th - z_a||^2 + const, z_a = (m_a,t + lam m_a,t-1)/(1+lam),
        nen bai toan chinh la k-means tren z (tam = trung binh z trong cum). Cong thuc Eq.7 in trong
        bai bao nhan (1+lam) vao tu so - nhieu kha nang la loi in; o day dung nghiem dung.
        Sau do lay |U|/rho nut gan moi tam nhat lam landmark.
        """
        Z = M_t if M_prev is None else (M_t + self.lam * M_prev) / (1.0 + self.lam)
        cand = np.where(active)[0]
        km = KMeans(n_clusters=rho, n_init=3, random_state=self.seed).fit(Z[cand])
        centers = km.cluster_centers_
        dist = ((Z[cand, None, :] - centers[None]) ** 2).sum(-1) if len(cand) * rho * Z.shape[1] < 3e7 \
            else (Z[cand] ** 2).sum(1)[:, None] + (centers ** 2).sum(1)[None] - 2 * Z[cand] @ centers.T
        m = int(round(self.landmark_ratio * len(cand)))
        order = [list(cand[np.argsort(dist[:, l])]) for l in range(rho)]
        chosen, seen, pos = [], set(), [0] * rho
        while len(chosen) < m:
            for l in range(rho):
                while pos[l] < len(order[l]) and order[l][pos[l]] in seen:
                    pos[l] += 1
                if pos[l] < len(order[l]) and len(chosen) < m:
                    u = order[l][pos[l]]
                    chosen.append(u)
                    seen.add(u)
        # tam gan nhat cua moi nut theo m_a,t (dung cho Eq.14)
        D_all = (M_t ** 2).sum(1)[:, None] + (centers ** 2).sum(1)[None] - 2 * M_t @ centers.T
        return np.array(sorted(chosen)), centers, D_all.argmin(axis=1)

    # --- Eq.14: diem bien dong -----------------------------------------------
    @staticmethod
    def _dynamics_score(graphs, t, centers, assign, normalize=True):
        T = len(graphs)
        nbr = [s for s in (t - 1, t, t + 1) if 0 <= s < T]
        W_bar = sum(graphs[s] for s in nbr) / len(nbr)
        term1 = ((graphs[t] - W_bar) ** 2).sum(axis=1)
        # term2 = ||theta_bar_a - theta_a,t||^2, tinh qua ma tran Gram cua cac tam (khong tao n x n)
        G = np.vstack([centers[s] for s in nbr])
        K = G @ G.T
        off = np.cumsum([0] + [len(centers[s]) for s in nbr])
        n = graphs[t].shape[0]
        Wt = np.zeros((n, G.shape[0]))
        rows = np.arange(n)
        for j, s in enumerate(nbr):
            Wt[rows, off[j] + assign[s]] += 1.0 / len(nbr)
        Wt[rows, off[nbr.index(t)] + assign[t]] -= 1.0
        term2 = np.maximum(np.einsum("ij,jk,ik->i", Wt, K, Wt), 0.0)
        if normalize:
            # term1 o khong gian ke (adjacency), term2 o khong gian PMI -> khac thang do.
            # Chia moi so hang cho trung binh cua no de hai so hang dong gop ngang nhau.
            # (Bai bao cong truc tiep; normalize=False de chay dung Eq.14 nguyen ban.)
            term1 = term1 / (term1.mean() + EPS)
            term2 = term2 / (term2.mean() + EPS)
        return term1 + term2

    def fit_predict(self, graphs, ground_truth=None, k_per_step=None, ppmi=None):
        T, n = len(graphs), graphs[0].shape[0]
        ks = _k_list(k_per_step if k_per_step is not None else self.n_clusters, T)
        r = max(ks)
        rho = r
        rng = np.random.default_rng(self.seed)
        Ms = ppmi if ppmi is not None else [compute_ppmi(A) for A in graphs]
        actives = [A.sum(axis=1) > 0 for A in graphs]

        # Luot 1: landmark + tam cho moi snapshot (Eq.14 can tam cua t-1, t, t+1)
        prep_time, landmarks, centers, assign = [], [], [], []
        for t in range(T):
            t0 = time.perf_counter()
            U, cen, asg = self._select_landmarks(Ms[t], Ms[t - 1] if t > 0 else None, actives[t], rho)
            landmarks.append(U); centers.append(cen); assign.append(asg)
            prep_time.append(time.perf_counter() - t0)

        preds, times = [], []
        C_prev = H_prev = None
        for t in range(T):
            t0 = time.perf_counter()
            M, U = Ms[t], landmarks[t]
            m = len(U)
            is_lm = np.zeros(n, bool); is_lm[U] = True

            # --- SEU: tap nut dong X_t (Eq.14) ---
            if t == 0 or not self.selective_updating:
                dyn = np.ones(n, bool)
            elif self.oracle_dynamic:
                dyn = np.asarray(ground_truth[t]) != np.asarray(ground_truth[t - 1])
            else:
                score = self._dynamics_score(graphs, t, centers, assign, self.normalize_score)
                dyn = np.zeros(n, bool)
                dyn[np.argsort(-score)[:int(np.ceil(self.mu * n))]] = True
            smooth = (not self.selective_updating) and t > 0  # Eq.13 (w/o SEU)

            # --- Eq.8 / Eq.15: phan ra landmark, Phi_y, Psi_y cua landmark tinh giu nguyen ---
            M00 = M[np.ix_(U, U)]
            if C_prev is None:
                Phi = rng.uniform(0.1, 1.0, (m, r)); Psi = rng.uniform(0.1, 1.0, (r, m))
            else:
                Phi = C_prev[U] + 1e-6; Psi = H_prev[:, U] + 1e-6
            upd = dyn[U]
            for _ in range(self.n_iter_landmark):
                Psi_new = Psi * (Phi.T @ M00) / ((Phi.T @ Phi) @ Psi + EPS)
                Psi[:, upd] = Psi_new[:, upd]
                PsiPsiT = Psi @ Psi.T
                num, den = M00 @ Psi.T, Phi @ PsiPsiT
                if smooth:
                    a = self.alpha * np.trace(PsiPsiT) / r
                    num, den = num + a * C_prev[U], den + a * Phi
                Phi_new = Phi * num / (den + EPS)
                Phi[upd] = Phi_new[upd]

            C = np.zeros((n, r)); H = np.zeros((r, n))
            C[U], H[:, U] = Phi, Psi
            static = ~dyn & ~is_lm
            if C_prev is not None:
                C[static], H[:, static] = C_prev[static], H_prev[:, static]

            # --- TSMF: chia nut khong phai landmark thanh s tap con (ngau nhien) ---
            non_lm = rng.permutation(np.where(~is_lm)[0])
            subsets = [s[dyn[s]] for s in np.array_split(non_lm, self.n_subsets)]
            subsets = [s for s in subsets if len(s) > 0]
            P, Q = {}, {}
            Mrows = [M[idx] for idx in subsets]  # M doi xung -> M[:, idx] = Mrows[i].T
            for i, idx in enumerate(subsets):
                # khoi tao: C_u la to hop loi cua landmark theo PMI voi landmark
                Pi = M[np.ix_(idx, U)] + 1e-3
                P[i] = Pi / Pi.sum(axis=1, keepdims=True)
                Qi = M[np.ix_(U, idx)] + 1e-3
                Q[i] = Qi / Qi.sum(axis=0, keepdims=True)
                C[idx], H[:, idx] = P[i] @ Phi, Psi @ Q[i]

            PhiT = Phi.T
            for _ in range(self.n_iter):
                for i, idx in enumerate(subsets):
                    # P^i: [M^i0, M^ii, M^ij] ~ C^i [H^0, H^i, H^j], C^i = P^i Phi (Eq.10-11)
                    HHt = H @ H.T
                    num = (Mrows[i] @ H.T) @ PhiT
                    den = ((P[i] @ Phi) @ HHt) @ PhiT       # thu tu nhan: khong tao ma tran m x m
                    if self.use_br and self.beta > 0:
                        X = _br_penalty(P[i], r)
                        # beta tuong doi: beta = 1 -> gradient BR cung thang voi gradient tai tao
                        den = den + self.beta * den.mean() / (X.mean() + EPS) * X
                    if smooth:
                        a = self.alpha * np.trace(HHt) / r
                        num = num + a * C_prev[idx] @ PhiT
                        den = den + a * (P[i] @ Phi) @ PhiT
                    P[i] *= num / (den + EPS)
                    C[idx] = P[i] @ Phi
                    # Q^i: [M^0i; M^ii; M^ji] ~ [C^0; C^i; C^j] H^i, H^i = Psi Q^i
                    CtC = C.T @ C
                    Q[i] *= (Psi.T @ (Mrows[i] @ C).T) / (Psi.T @ (CtC @ (Psi @ Q[i])) + EPS)
                    H[:, idx] = Psi @ Q[i]

            preds.append(extract_labels(C, ks[t], actives[t], self.assign, self.seed))
            times.append(time.perf_counter() - t0 + prep_time[t])
            C_prev, H_prev = C, H
        return _summarize(self.name, preds, times, ground_truth)
