import numpy as np
from scipy.linalg import eigh
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score, f1_score
import time
from test_dygmf import compute_ppmi
from test_dataset import generate_syn_dataset

def run_standard_mf(graphs, ground_truth, n_clusters=4, max_iter=30, seed=42):
    """
    Standard / Vanilla Non-negative Matrix Factorization baseline on full PPMI matrix.
    No landmark separation, no selective updating.
    """
    T = len(graphs)
    n = graphs[0].shape[0]
    np.random.seed(seed)
    
    nmis, aris, f1s = [], [], []
    runtimes = []
    
    for t in range(T):
        t0 = time.time()
        A = graphs[t]
        M = compute_ppmi(A)
        
        # Initialize full factor matrix H (n, n_clusters)
        H = np.random.uniform(0.1, 1.0, (n, n_clusters))
        eps = 1e-10
        
        # Standard symmetric NMF update: H = H * (M*H) / (H*H^T*H)
        for it in range(max_iter):
            MH = np.dot(M, H)
            HHH = np.dot(H, np.dot(H.T, H))
            H = H * (MH / (HHH + eps))
            
        # Normalize rows
        H_norm = H / (np.sum(H, axis=1, keepdims=True) + eps)
        
        # K-Means clustering
        kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit(H_norm)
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

def run_dyg_mf(graphs, ground_truth, n_clusters=4, n_landmarks=16, k_dyn=32, 
               alpha=0.1, max_iter=20, selective_updating=True, seed=42):
    """
    DyG-MF Framework:
    - Temporal Separated Matrix Factorization (TSMF)
    - Bi-clustering Regularization (BR)
    - Selective Embedding Updating (SEU)
    If selective_updating is False, updates all nodes (Ablation).
    """
    T = len(graphs)
    n = graphs[0].shape[0]
    np.random.seed(seed)
    eps = 1e-10
    
    nmis, aris, f1s = [], [], []
    runtimes = []
    
    # Select landmark nodes (e.g. top degree nodes at t=0)
    degrees = np.sum(graphs[0], axis=1)
    landmarks = np.argsort(degrees)[::-1][:n_landmarks]
    m = n_landmarks
    
    # Step 1 (t=0): Initialize full embeddings
    t0 = time.time()
    M0 = compute_ppmi(graphs[0])
    H0 = np.random.uniform(0.1, 1.0, (n, n_clusters))
    for it in range(max_iter):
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
            # Sort delta descending to find dynamic nodes
            sorted_nodes = np.argsort(delta)[::-1]
            # Exclude landmarks
            dynamic_candidates = [u for u in sorted_nodes if u not in landmarks]
            dynamic_nodes = np.array(dynamic_candidates[:k_dyn], dtype=int)
        else:
            # Ablation: update ALL non-landmark nodes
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
        
        # Separated blocks
        hatMDD = np.block([[M00, M0D], [MD0, MDD]]) # (m+d, m+d)
        hatMDS = np.block([[M00, M0S], [MD0, MDS]]) if len(static_nodes) > 0 else hatMDD[:, :m]
        hatMSD = np.block([[M00, M0D], [MS0, MSD]]) if len(static_nodes) > 0 else hatMDD[:m, :]
        
        na = m
        nb = m + d
        
        # Initialize H1, B1
        H1 = np.random.uniform(0.1, 1.0, (na, nb))
        B1 = np.random.uniform(0.1, 1.0, (na, nb))
        
        # Precompute static terms
        if len(static_nodes) > 0:
            M00_MS0 = np.vstack([M00, MS0])
            M00_M0S = np.hstack([M00, M0S])
        else:
            M00_MS0 = M00
            M00_M0S = M00
            
        term_b_const = np.dot(M00_MS0.T, M00_MS0)
        term_bb_const = np.dot(M00_M0S, M00_M0S.T)
        
        # Alternating optimization with Bi-clustering Regularization
        for it in range(max_iter):
            # Bipartite Laplacian
            # S = [0, H1; H1^T, 0]
            # Since S is (na + nb) x (na + nb), compute smallest eigenvalues
            # For speed and stability, compute X distance:
            zero1 = np.zeros((na, na))
            zero2 = np.zeros((nb, nb))
            S_bip = np.block([[zero1, H1], [H1.T, zero2]])
            deg_S = np.sum(S_bip, axis=1)
            L_S = np.diag(deg_S) - S_bip
            
            # Compute top-k smallest eigenvectors of L_S
            # eigh returns eigenvalues in ascending order
            vals, vecs = eigh(L_S)
            F = vecs[:, :n_clusters] # (na + nb, n_clusters)
            
            # Distance matrix X (na, nb)
            F_na = F[:na, :]
            F_nb = F[na:na+nb, :]
            # Broadcast norm
            diff = F_na[:, np.newaxis, :] - F_nb[np.newaxis, :, :]
            X = np.linalg.norm(diff, axis=2)
            
            # Multiplicative updates for columns na..nb (dynamic nodes)
            PtP = np.dot(Psi.T, Phi) # (m, m)
            PtP_H1 = np.dot(PtP, H1)
            H1_PtP = np.dot(H1, H1.T)
            
            # Update B1 dynamic columns
            for j in range(na, nb):
                num_b = np.dot(PtP_H1, hatMDD[:, j]) + np.dot(M00_MS0.T, hatMSD[:, j])
                den_b = np.dot(np.dot(PtP, H1_PtP), np.dot(Phi.T, np.dot(Psi, B1[:, j]))) + np.dot(term_b_const, B1[:, j]) + eps
                B1[:, j] = B1[:, j] * (num_b / den_b)
                
            # Update H1 dynamic columns
            B1_PtP = np.dot(B1, B1.T)
            for j in range(na, nb):
                num_h = np.dot(PtP.T, np.dot(B1, hatMDD[j, :])) + np.dot(M00_M0S, hatMDS[j, :])
                den_h = np.dot(np.dot(Phi.T, np.dot(Psi, B1_PtP)), np.dot(Psi.T, np.dot(Phi, H1[:, j]))) + alpha * X[:, j] + np.dot(term_bb_const, H1[:, j]) + eps
                H1[:, j] = H1[:, j] * (num_h / den_h)
                
        # Reconstruct dynamic embeddings
        WW1 = np.dot(Phi, H1).T # (nb, c)
        
        # Selective updating: update ONLY dynamic nodes
        Whole[dynamic_nodes, :] = WW1[na:na+d, :]
        # (Static nodes remain unchanged from previous timestep!)
        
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

print("Testing algorithms on SYN-FIX dataset...")
graphs, ground_truth = generate_syn_dataset(T=5, n=128, n_clusters=4, z=3, nb_change=3, seed=42, mode="fix")

res_smf = run_standard_mf(graphs, ground_truth)
print(f"Standard MF: NMI={res_smf['nmi']:.4f}, ARI={res_smf['ari']:.4f}, F1={res_smf['f1']:.4f}, Time={res_smf['time_per_step']:.4f}s")

res_dyg = run_dyg_mf(graphs, ground_truth, selective_updating=True)
print(f"DyG-MF (Proposed): NMI={res_dyg['nmi']:.4f}, ARI={res_dyg['ari']:.4f}, F1={res_dyg['f1']:.4f}, Time={res_dyg['time_per_step']:.4f}s")

res_ablation = run_dyg_mf(graphs, ground_truth, selective_updating=False)
print(f"DyG-MF w/o Selective Updating: NMI={res_ablation['nmi']:.4f}, ARI={res_ablation['ari']:.4f}, F1={res_ablation['f1']:.4f}, Time={res_ablation['time_per_step']:.4f}s")
