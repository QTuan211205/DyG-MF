import numpy as np
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score, f1_score
from scipy.optimize import linear_sum_assignment

def compute_best_mapping_f1(y_true, y_pred):
    """
    Compute Normalized F1-score (NF1 / Macro-F1) by finding the optimal
    bipartite matching (Hungarian algorithm) between ground truth and predicted clusters.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    
    classes_true = np.unique(y_true)
    classes_pred = np.unique(y_pred)
    
    cost_matrix = np.zeros((len(classes_true), len(classes_pred)))
    for i, c_t in enumerate(classes_true):
        for j, c_p in enumerate(classes_pred):
            # negative overlap for maximum weight bipartite matching
            overlap = np.sum((y_true == c_t) & (y_pred == c_p))
            cost_matrix[i, j] = -overlap
            
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    # Map predictions to matched true labels
    mapping = {classes_pred[j]: classes_true[i] for i, j in zip(row_ind, col_ind)}
    mapped_pred = np.array([mapping.get(p, p) for p in y_pred])
    
    return f1_score(y_true, mapped_pred, average='macro')

def evaluate_clustering(y_true, y_pred):
    """
    Calculate NMI, ARI, and Macro-F1 score.
    """
    nmi = normalized_mutual_info_score(y_true, y_pred)
    ari = adjusted_rand_score(y_true, y_pred)
    f1 = compute_best_mapping_f1(y_true, y_pred)
    return {
        "nmi": float(nmi),
        "ari": float(ari),
        "f1": float(f1)
    }
