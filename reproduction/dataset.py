import numpy as np

def generate_syn_fix(T=10, n=128, n_clusters=4, z=3, nb_change=1, avg_degree=16, seed=42):
    """
    Generate synthetic dynamic network benchmark SYN-FIX (Newman benchmark).
    Each cluster has a fixed size (n / n_clusters). At each timestep,
    nb_change nodes switch membership between clusters.
    
    Parameters:
      T: Number of timestamps (default: 10)
      n: Number of nodes (default: 128)
      n_clusters: Number of clusters (default: 4)
      z: Inter-cluster average degree (noise level, default: 3)
      nb_change: Number of switching nodes per cluster per timestep (default: 1)
      avg_degree: Average degree of nodes (default: 16)
      seed: Random seed (default: 42)
      
    Returns:
      graphs: List of adjacency matrices [A_1, A_2, ..., A_T] (each n x n)
      ground_truth: List of cluster assignment arrays [y_1, y_2, ..., y_T] (each n,)
    """
    np.random.seed(seed)
    cluster_size = n // n_clusters
    p_out = z / (n * 0.75)
    p_in = (avg_degree / 2.0 - p_out * 3.0 * cluster_size) / (cluster_size - 1.0)
    p_in = max(p_in, p_out * 1.5)
    
    labels = np.zeros(n, dtype=int)
    for c in range(n_clusters):
        labels[c * cluster_size:(c + 1) * cluster_size] = c
        
    graphs = []
    ground_truth = []
    current_labels = np.copy(labels)
    
    for t in range(T):
        if t > 0:
            for c in range(n_clusters):
                nodes_in_c = np.where(current_labels == c)[0]
                chosen = np.random.choice(nodes_in_c, min(nb_change, len(nodes_in_c)), replace=False)
                current_labels[chosen] = (c + 1) % n_clusters
                
        # Generate adjacency matrix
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


def generate_syn_var(T=10, n=128, n_clusters=4, z=3, nb_change=2, avg_degree=16, seed=42):
    """
    Generate synthetic dynamic network benchmark SYN-VAR.
    Communities can grow, shrink, and split dynamically, simulating variable community sizes.
    """
    np.random.seed(seed)
    cluster_size = n // n_clusters
    p_out = z / (n * 0.75)
    p_in = (avg_degree / 2.0 - p_out * 3.0 * cluster_size) / (cluster_size - 1.0)
    p_in = max(p_in, p_out * 1.5)
    
    labels = np.zeros(n, dtype=int)
    for c in range(n_clusters):
        labels[c * cluster_size:(c + 1) * cluster_size] = c
        
    graphs = []
    ground_truth = []
    current_labels = np.copy(labels)
    
    for t in range(T):
        if t > 0:
            # Random non-uniform migrations creating variable community sizes
            for _ in range(nb_change * n_clusters):
                src_node = np.random.randint(0, n)
                # biased migration towards certain clusters
                target_c = np.random.choice(n_clusters, p=[0.4, 0.3, 0.2, 0.1])
                current_labels[src_node] = target_c
                
        A = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(i + 1, n):
                prob = p_in if current_labels[i] == current_labels[j] else p_out
                if np.random.rand() < prob:
                    A[i, j] = 1.0
                    A[j, i] = 1.0
                    
        for i in range(n):
            if np.sum(A[i, :]) == 0:
                same_comm = np.where(current_labels == current_labels[i])[0]
                if len(same_comm) > 1:
                    partner = np.random.choice(same_comm[same_comm != i])
                else:
                    partner = (i + 1) % n
                A[i, partner] = 1.0
                A[partner, i] = 1.0
                
        graphs.append(A)
        ground_truth.append(np.copy(current_labels))
        
    return graphs, ground_truth
