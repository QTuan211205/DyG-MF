import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
import numpy as np
import time
from scipy.linalg import eigh
from sklearn.cluster import KMeans
from reproduction.metrics import evaluate_clustering

def compute_ppmi(A, window_size=2, b=1.0):
    """
    Compute Positive Pointwise Mutual Information (PPMI) matrix (NetMF style).
    A: Adjacency matrix (n x n)
    """
    n = A.shape[0]
    deg = np.sum(A, axis=1)
    deg[deg == 0] = 1e-12
    vol = np.sum(deg)
    
    # Transition probability matrix P = D^-1 * A
    inv_D = 1.0 / deg
    P = A * inv_D[:, np.newaxis]
    
    # Accumulate sum_{r=1}^T P^r * D^-1
    accum = np.zeros((n, n), dtype=np.float64)
    P_power = np.copy(P)
    for r in range(1, window_size + 1):
        accum += P_power * inv_D[np.newaxis, :]
        if r < window_size:
            P_power = np.dot(P_power, P)
            
    accum = accum / window_size
    val = (vol / b) * accum
    val[val <= 1e-12] = 1e-12
    M = np.log(val) - np.log(b)
    M = np.maximum(M, 0)
    # Symmetrize
    M = (M + M.T) / 2.0
    return M


class StandardMF:
    """
    Baseline: Standard / Vanilla Matrix Factorization on the full PPMI matrix.
    Operates on the entire n x n matrix at each timestamp with no temporal separation
    and no selective updating (all nodes are factorized every step).
    """
    def __init__(self, n_clusters=4, max_iter=30, seed=42):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.seed = seed
        
    def fit_predict(self, graphs, ground_truth=None):
        T = len(graphs)
        n = graphs[0].shape[0]
        np.random.seed(self.seed)
        eps = 1e-10
        
        results_per_step = []
        all_preds = []
        runtimes = []
        
        for t in range(T):
            t0 = time.time()
            A = graphs[t]
            M = compute_ppmi(A)
            
            # Initialize full representation matrix H (n x c)
            H = np.random.uniform(0.1, 1.0, (n, self.n_clusters))
            
            # Symmetric NMF multiplicative update: H = H * (M*H) / (H*H^T*H)
            for it in range(self.max_iter):
                MH = np.dot(M, H)
                HHH = np.dot(H, np.dot(H.T, H))
                H = H * (MH / (HHH + eps))
                
            # Row-normalize embeddings
            row_sum = np.sum(H, axis=1, keepdims=True)
            row_sum[row_sum == 0] = eps
            H_norm = H / row_sum
            
            # K-means clustering
            kmeans = KMeans(n_clusters=self.n_clusters, random_state=self.seed, n_init=10).fit(H_norm)
            pred = kmeans.labels_
            elapsed = time.time() - t0
            
            all_preds.append(pred)
            runtimes.append(elapsed)
            
            if ground_truth is not None:
                eval_metrics = evaluate_clustering(ground_truth[t], pred)
                eval_metrics["time"] = elapsed
                eval_metrics["step"] = t
                results_per_step.append(eval_metrics)
                
        summary = {
            "model": "Standard MF",
            "mean_nmi": np.mean([r["nmi"] for r in results_per_step]) if results_per_step else None,
            "mean_ari": np.mean([r["ari"] for r in results_per_step]) if results_per_step else None,
            "mean_f1": np.mean([r["f1"] for r in results_per_step]) if results_per_step else None,
            "mean_time": np.mean(runtimes),
            "total_time": np.sum(runtimes),
            "step_results": results_per_step,
            "predictions": all_preds
        }
        return summary


class DyGMF:
    """
    DyG-MF: Dynamic Graph Clustering via Matrix Factorization
    - Temporal Separated Matrix Factorization (TSMF)
    - Bi-clustering Regularization (BR)
    - Selective Embedding Updating (SEU)
    
    Ablation mode:
      selective_updating=False (updates all nodes instead of only dynamic nodes)
    """
    def __init__(self, n_clusters=4, n_landmarks=16, k_dyn=32, 
                 alpha=0.01, max_iter=25, selective_updating=True, seed=42):
        self.n_clusters = n_clusters
        self.n_landmarks = n_landmarks
        self.k_dyn = k_dyn
        self.alpha = alpha
        self.max_iter = max_iter
        self.selective_updating = selective_updating
        self.seed = seed
        
    def fit_predict(self, graphs, ground_truth=None):
        T = len(graphs)
        n = graphs[0].shape[0]
        np.random.seed(self.seed)
        eps = 1e-10
        
        results_per_step = []
        all_preds = []
        runtimes = []
        
        # Select landmark nodes (top degree nodes from snapshot 0)
        degrees = np.sum(graphs[0], axis=1)
        landmarks = np.argsort(degrees)[::-1][:self.n_landmarks]
        m = self.n_landmarks
        
        # Step 0 (t = 0): Initial full embedding estimation
        t0 = time.time()
        M0 = compute_ppmi(graphs[0])
        H0 = np.random.uniform(0.1, 1.0, (n, self.n_clusters))
        for it in range(30):
            MH = np.dot(M0, H0)
            HHH = np.dot(H0, np.dot(H0.T, H0))
            H0 = H0 * (MH / (HHH + eps))
            
        Whole = H0 / (np.sum(H0, axis=1, keepdims=True) + eps)
        kmeans = KMeans(n_clusters=self.n_clusters, random_state=self.seed, n_init=10).fit(Whole)
        pred0 = kmeans.labels_
        elapsed0 = time.time() - t0
        
        all_preds.append(pred0)
        runtimes.append(elapsed0)
        if ground_truth is not None:
            eval0 = evaluate_clustering(ground_truth[0], pred0)
            eval0["time"] = elapsed0
            eval0["step"] = 0
            results_per_step.append(eval0)
            
        # Timesteps t = 1..T-1: Temporal Separated MF + Bi-clustering + Selective Updating
        for t in range(1, T):
            t0 = time.time()
            A_curr = graphs[t]
            A_prev = graphs[t-1]
            A_next = graphs[min(t+1, T-1)]
            
            # Temporal context & change score delta
            CA = (0.64 * A_curr + 0.36 * (A_prev + A_next)) / 3.0
            delta = np.linalg.norm(A_curr - CA, axis=1)
            
            # Selective Embedding Updating (SEU)
            if self.selective_updating:
                sorted_nodes = np.argsort(delta)[::-1]
                dynamic_candidates = [u for u in sorted_nodes if u not in landmarks]
                dynamic_nodes = np.array(dynamic_candidates[:self.k_dyn], dtype=int)
            else:
                # Ablation: update ALL non-landmark nodes
                dynamic_nodes = np.array([u for u in range(n) if u not in landmarks], dtype=int)
                
            d = len(dynamic_nodes)
            static_nodes = np.array([u for u in range(n) if u not in landmarks and u not in dynamic_nodes], dtype=int)
            
            # Sub-matrix separation (TSMF)
            M = compute_ppmi(A_curr)
            M00 = M[np.ix_(landmarks, landmarks)]
            M0D = M[np.ix_(landmarks, dynamic_nodes)]
            MD0 = M[np.ix_(dynamic_nodes, landmarks)]
            MDD = M[np.ix_(dynamic_nodes, dynamic_nodes)]
            
            M0S = M[np.ix_(landmarks, static_nodes)] if len(static_nodes) > 0 else np.zeros((m, 0))
            MS0 = M[np.ix_(static_nodes, landmarks)] if len(static_nodes) > 0 else np.zeros((0, m))
            MDS = M[np.ix_(dynamic_nodes, static_nodes)] if len(static_nodes) > 0 else np.zeros((d, 0))
            MSD = M[np.ix_(static_nodes, dynamic_nodes)] if len(static_nodes) > 0 else np.zeros((0, d))
            
            hatMDD = np.block([[M00, M0D], [MD0, MDD]])
            hatMDS = np.block([[M00, M0S], [MD0, MDS]]) if len(static_nodes) > 0 else hatMDD[:, :m]
            hatMSD = np.block([[M00, M0D], [MS0, MSD]]) if len(static_nodes) > 0 else hatMDD[:m, :]
            
            na = m
            nb = m + d
            
            Phi = Whole[landmarks, :].T # (c, m)
            Psi = np.copy(Phi)
            
            # Initialize H1, B1 (na x nb)
            H1 = np.zeros((na, nb))
            H1[:, :na] = np.eye(na) * 0.5 + 0.1
            H1[:, na:] = np.maximum(M0D, 0.05)
            B1 = np.copy(H1)
            
            if len(static_nodes) > 0:
                M00_MS0 = np.vstack([M00, MS0])
                M00_M0S = np.hstack([M00, M0S])
            else:
                M00_MS0 = M00
                M00_M0S = M00
                
            term_b_const = np.dot(M00_MS0.T, M00_MS0)
            term_bb_const = np.dot(M00_M0S, M00_M0S.T)
            
            Q = np.dot(Psi.T, Phi)
            QT = Q.T
            
            # Alternating multiplicative updates with Bi-clustering Regularization
            for it in range(self.max_iter):
                # Bipartite graph Laplacian
                zero1 = np.zeros((na, na))
                zero2 = np.zeros((nb, nb))
                S_bip = np.block([[zero1, H1], [H1.T, zero2]])
                deg_S = np.sum(S_bip, axis=1)
                L_S = np.diag(deg_S) - S_bip
                
                vals, vecs = eigh(L_S)
                F = vecs[:, :self.n_clusters]
                
                # Pairwise distance matrix X (na x nb)
                diff = F[:na, np.newaxis, :] - F[na:na+nb, :]
                X = np.linalg.norm(diff, axis=2)
                
                # Update B1 dynamic columns
                H1_sq = np.dot(H1, H1.T)
                Q_H1_sq_QT = np.dot(np.dot(Q, H1_sq), QT)
                Q_H1 = np.dot(Q, H1)
                for j in range(na, nb):
                    num_b = np.dot(Q_H1, hatMDD[:, j]) + np.dot(M00_MS0.T, hatMSD[:, j])
                    den_b = np.dot(Q_H1_sq_QT, B1[:, j]) + np.dot(term_b_const, B1[:, j]) + eps
                    B1[:, j] = B1[:, j] * (num_b / den_b)
                    
                # Update H1 dynamic columns
                B1_sq = np.dot(B1, B1.T)
                QT_B1_sq_Q = np.dot(np.dot(QT, B1_sq), Q)
                QT_B1 = np.dot(QT, B1)
                for j in range(na, nb):
                    num_h = np.dot(QT_B1, hatMDD[j, :]) + np.dot(M00_M0S, hatMDS[j, :])
                    den_h = np.dot(QT_B1_sq_Q, H1[:, j]) + self.alpha * X[:, j] + np.dot(term_bb_const, H1[:, j]) + eps
                    H1[:, j] = H1[:, j] * (num_h / den_h)
                    
            # Reconstruct updated embeddings for dynamic nodes
            WW1 = np.dot(Phi, H1).T # (nb, c)
            Whole[dynamic_nodes, :] = WW1[na:na+d, :]
            # (Static nodes remain fixed from previous timestep!)
            
            # Row normalization
            row_sum = np.sum(Whole, axis=1, keepdims=True)
            row_sum[row_sum == 0] = eps
            Whole_norm = Whole / row_sum
            
            # K-means clustering
            kmeans = KMeans(n_clusters=self.n_clusters, random_state=self.seed, n_init=10).fit(Whole_norm)
            pred = kmeans.labels_
            elapsed = time.time() - t0
            
            all_preds.append(pred)
            runtimes.append(elapsed)
            
            if ground_truth is not None:
                eval_metrics = evaluate_clustering(ground_truth[t], pred)
                eval_metrics["time"] = elapsed
                eval_metrics["step"] = t
                results_per_step.append(eval_metrics)
                
        model_name = "DyG-MF (Proposed)" if self.selective_updating else "DyG-MF w/o SEU (Ablation)"
        summary = {
            "model": model_name,
            "mean_nmi": np.mean([r["nmi"] for r in results_per_step]) if results_per_step else None,
            "mean_ari": np.mean([r["ari"] for r in results_per_step]) if results_per_step else None,
            "mean_f1": np.mean([r["f1"] for r in results_per_step]) if results_per_step else None,
            "mean_time": np.mean(runtimes),
            "total_time": np.sum(runtimes),
            "step_results": results_per_step,
            "predictions": all_preds
        }
        return summary
