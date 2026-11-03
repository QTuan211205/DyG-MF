import numpy as np
from scipy.linalg import eigh
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score, f1_score
import time

def generate_syn_dataset(T=10, n=128, n_clusters=4, z=3, nb_change=3, avg_degree=16, seed=42, mode="fix"):
    """
    Generate synthetic dynamic graph (Newman benchmark).
    mode: 'fix' for SYN-FIX (constant community size, switching members),
          'var' for SYN-VAR (variable community sizes).
    """
    np.random.seed(seed)
    cluster_size = n // n_clusters
    p_out = z / (n * 3.0 / 4.0)
    p_in = (avg_degree / 2.0 - p_out * 3.0 * cluster_size) / (cluster_size - 1.0)
    p_in = max(p_in, p_out * 1.5)
    
    # Initial communities
    labels = np.zeros(n, dtype=int)
    for c in range(n_clusters):
        labels[c * cluster_size:(c + 1) * cluster_size] = c
        
    graphs = []
    ground_truth = []
    
    current_labels = np.copy(labels)
    
    for t in range(T):
        if t > 0:
            if mode == "fix":
                # Switch nb_change nodes between clusters cyclically
                for c in range(n_clusters):
                    nodes_in_c = np.where(current_labels == c)[0]
                    chosen = np.random.choice(nodes_in_c, min(nb_change, len(nodes_in_c)), replace=False)
                    current_labels[chosen] = (c + 1) % n_clusters
            else: # mode == "var"
                # Random migration causing variable sizes
                for _ in range(nb_change * 2):
                    src_node = np.random.randint(0, n)
                    new_c = np.random.randint(0, n_clusters)
                    current_labels[src_node] = new_c
                    
        # Generate adjacency matrix based on current_labels
        A = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(i + 1, n):
                prob = p_in if current_labels[i] == current_labels[j] else p_out
                if np.random.rand() < prob:
                    A[i, j] = 1.0
                    A[j, i] = 1.0
                    
        # Ensure no isolated nodes
        for i in range(n):
            if np.sum(A[i, :]) == 0:
                same_comm = np.where(current_labels == current_labels[i])[0]
                partner = np.random.choice(same_comm[same_comm != i])
                A[i, partner] = 1.0
                A[partner, i] = 1.0
                
        graphs.append(A)
        ground_truth.append(np.copy(current_labels))
        
    return graphs, ground_truth

print("Dataset generator ready")
