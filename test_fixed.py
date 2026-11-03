import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
import numpy as np
from scipy.linalg import eigh
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score, f1_score
import time
from test_dygmf import compute_ppmi
from test_dataset import generate_syn_dataset

def run_dyg_mf_fixed(graphs, ground_truth, n_clusters=4, n_landmarks=16, k_dyn=32, 
                     alpha=0.01, max_iter=25, selective_updating=True, seed=42):
    T = len(graphs)
    n = graphs[0].shape[0]
    np.random.seed(seed)
    eps = 1e-10
    
    nmis, aris, f1s = [], [], []
    runtimes = []
    
    # Select landmark nodes (top degree nodes at t=0)
    degrees = np.sum(graphs[0], axis=1)
    landmarks = np.argsort(degrees)[::-1][:n_landmarks]
    m = n_landmarks
    
    # Step 1 (t=0): Initialize full embeddings via NMF
    t0 = time.time()
    M0 = compute_ppmi(graphs[0])
    H0 = np.random.uniform(0.1, 1.0, (n, n_clusters))
    for it in range(30):
        MH = np.dot(M0, H0)
        HHH = np.dot(H0, np.dot(H0.T, H0))
        H0 = H0 * (MH / (HHH + eps))
        
    Whole = H0 / (np.sum(H0, axis=1, keepdims=True) + eps)
    kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit(Whole)
    pred0 = kmeans.labels_
    elapsed0 = time.time() - t0
    
    true0 = ground_truth[0]
    nmis.append(normalized_mutual_info_score(true0, pred0))
    aris.append(adjusted_rand_score(true0, pred0))
    f1s.append(f1_score(true0, pred0, average='macro'))
    runtimes.append(elapsed0)
    
    Phi = Whole[landmarks, :].T # shape (c, m)
    Psi = np.copy(Phi)
    
    # Timesteps t = 1..T-1
    for t in range(1, T):
        t0 = time.time()
        A_curr = graphs[t]
        A_prev = graphs[t-1]
        A_next = graphs[min(t+1, T-1)]
        
        # Temporal context
        CA = (0.64 * A_curr + 0.36 * (A_prev + A_next)) / 3.0
        delta = np.linalg.norm(A_curr - CA, axis=1)
        
        if selective_updating:
            sorted_nodes = np.argsort(delta)[::-1]
            dynamic_candidates = [u for u in sorted_nodes if u not in landmarks]
            dynamic_nodes = np.array(dynamic_candidates[:k_dyn], dtype=int)
        else:
            dynamic_nodes = np.array([u for u in range(n) if u not in landmarks], dtype=int)
            
        d = len(dynamic_nodes)
        static_nodes = np.array([u for u in range(n) if u not in landmarks and u not in dynamic_nodes], dtype=int)
        
        # Compute PPMI for current timestep
        M = compute_ppmi(A_curr)
        
        # Sub-matrices
        M00 = M[np.ix_(landmarks, landmarks)]
        M0D = M[np.ix_(landmarks, dynamic_nodes)]
        MD0 = M[np.ix_(dynamic_nodes, landmarks)]
        MDD = M[np.ix_(dynamic_nodes, dynamic_nodes)]
        
        M0S = M[np.ix_(landmarks, static_nodes)] if len(static_nodes) > 0 else np.zeros((m, 0))
        MS0 = M[np.ix_(static_nodes, landmarks)] if len(static_nodes) > 0 else np.zeros((0, m))
        MDS = M[np.ix_(dynamic_nodes, static_nodes)] if len(static_nodes) > 0 else np.zeros((d, 0))
        MSD = M[np.ix_(static_nodes, dynamic_nodes)] if len(static_nodes) > 0 else np.zeros((0, d))
        
        hatMDD = np.block([[M00, M0D], [MD0, MDD]]) # (m+d, m+d)
        hatMDS = np.block([[M00, M0S], [MD0, MDS]]) if len(static_nodes) > 0 else hatMDD[:, :m]
        hatMSD = np.block([[M00, M0D], [MS0, MSD]]) if len(static_nodes) > 0 else hatMDD[:m, :]
        
        na = m
        nb = m + d
        
        # Initialize H1, B1: size (na, nb)
        # Landmark block: initialize from existing landmark embeddings
        H1 = np.zeros((na, nb))
        H1[:, :na] = np.eye(na) * 0.5 + 0.1
        # Dynamic block: initialize from M0D
        H1[:, na:] = np.maximum(M0D, 0.05)
        B1 = np.copy(H1)
        
        if len(static_nodes) > 0:
            M00_MS0 = np.vstack([M00, MS0]) # (m+s, m)
            M00_M0S = np.hstack([M00, M0S]) # (m, m+s)
        else:
            M00_MS0 = M00
            M00_M0S = M00
            
        term_b_const = np.dot(M00_MS0.T, M00_MS0) # (m, m)
        term_bb_const = np.dot(M00_M0S, M00_M0S.T) # (m, m)
        
        Q = np.dot(Psi.T, Phi) # (m, m)
        QT = Q.T
        
        for it in range(max_iter):
            # Bipartite Laplacian distance X
            zero1 = np.zeros((na, na))
            zero2 = np.zeros((nb, nb))
            S_bip = np.block([[zero1, H1], [H1.T, zero2]])
            deg_S = np.sum(S_bip, axis=1)
            L_S = np.diag(deg_S) - S_bip
            
            vals, vecs = eigh(L_S)
            F = vecs[:, :n_clusters] # (na + nb, n_clusters)
            
            F_na = F[:na, :]
            F_nb = F[na:na+nb, :]
            diff = F_na[:, np.newaxis, :] - F_nb[np.newaxis, :, :]
            X = np.linalg.norm(diff, axis=2) # (na, nb)
            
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
                den_h = np.dot(QT_B1_sq_Q, H1[:, j]) + alpha * X[:, j] + np.dot(term_bb_const, H1[:, j]) + eps
                H1[:, j] = H1[:, j] * (num_h / den_h)
                
        # Reconstruct dynamic embeddings
        WW1 = np.dot(Phi, H1).T # (nb, c)
        
        # Selective updating: update ONLY dynamic nodes
        Whole[dynamic_nodes, :] = WW1[na:na+d, :]
        
        # Row normalization
        Whole_norm = Whole / (np.sum(Whole, axis=1, keepdims=True) + eps)
        
        # Clustering
        kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit(Whole_norm)
        pred = kmeans.labels_
        elapsed = time.time() - t0
        
        true = ground_truth[t]
        nmis.append(normalized_mutual_info_score(true, pred))
        aris.append(adjusted_rand_score(true, pred))
        f1s.append(f1_score(true, pred, average='macro'))
        runtimes.append(elapsed)
        
    return {
        "nmi": np.mean(nmis),
        "ari": np.mean(aris),
        "f1": np.mean(f1s),
        "time_per_step": np.mean(runtimes),
        "total_time": np.sum(runtimes),
        "nmis": nmis
    }

graphs, ground_truth = generate_syn_dataset(T=10, n=128, n_clusters=4, z=3, nb_change=3, seed=42, mode="fix")
res_dyg = run_dyg_mf_fixed(graphs, ground_truth, selective_updating=True)
print(f"DyG-MF Fixed (SEU=True):  NMI={res_dyg['nmi']:.4f}, ARI={res_dyg['ari']:.4f}, F1={res_dyg['f1']:.4f}, Time={res_dyg['time_per_step']:.4f}s")

res_ablation = run_dyg_mf_fixed(graphs, ground_truth, selective_updating=False)
print(f"DyG-MF Fixed (SEU=False): NMI={res_ablation['nmi']:.4f}, ARI={res_ablation['ari']:.4f}, F1={res_ablation['f1']:.4f}, Time={res_ablation['time_per_step']:.4f}s")
