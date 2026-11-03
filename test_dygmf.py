import numpy as np
import scipy.sparse as sp
from scipy.linalg import eig, eigh
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score, f1_score
import time

def compute_ppmi(A, window_size=2, b=1.0):
    """
    Compute Positive Pointwise Mutual Information (PPMI) matrix (NetMF style).
    A: binary/weighted adjacency matrix (n, n)
    """
    n = A.shape[0]
    deg = np.sum(A, axis=1)
    deg[deg == 0] = 1e-12
    vol = np.sum(deg)
    
    # Transition probability P = D^-1 * A
    P = A / deg[:, np.newaxis]
    
    # Sum P^r * D^-1 for r = 1..T
    inv_D = 1.0 / deg
    accum = np.zeros((n, n), dtype=np.float64)
    P_power = np.copy(P)
    for r in range(1, window_size + 1):
        accum += P_power * inv_D[np.newaxis, :]
        if r < window_size:
            P_power = np.dot(P_power, P)
            
    accum = accum / window_size
    # M = max(log(vol / b * accum) - log(b), 0)
    val = (vol / b) * accum
    val[val <= 1e-12] = 1e-12
    M = np.log(val) - np.log(b)
    M = np.maximum(M, 0)
    # Symmetrize
    M = (M + M.T) / 2.0
    return M

print("PPMI function defined successfully")
