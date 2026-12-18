import numpy as np
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score, f1_score
from scipy.optimize import linear_sum_assignment

def compute_best_mapping_f1(y_true, y_pred):
    """
    Macro-F1 (Hungarian), KHONG phai NF1 cua paper: best one-to-one bipartite
    matching (Hungarian algorithm) between ground truth and predicted clusters.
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

def compute_nf1(y_true, y_pred):
    """
    NF1 (Rossetti 2017) = F1 trung binh * coverage / redundancy, theo cdlib/evaluation/internal/NF1.py
    (khong lam tron F1 ve 2 chu so nhu cdlib). Moi cum du doan ghep voi cum that chiem da so trong no.
    """
    true_ids, t = np.unique(y_true, return_inverse=True)
    pred_ids, p = np.unique(y_pred, return_inverse=True)
    overlap = np.zeros((len(pred_ids), len(true_ids)))
    np.add.at(overlap, (p, t), 1)
    rows, cols = np.where(overlap == overlap.max(axis=1, keepdims=True))
    hit = overlap[rows, cols]
    f1 = 2 * hit / (overlap.sum(axis=1)[rows] + overlap.sum(axis=0)[cols])
    matched = len(np.unique(cols))
    return float(f1.mean() * (matched / len(true_ids)) / (len(pred_ids) / matched))


def compute_modularity(A, labels):
    two_m = A.sum()
    if two_m == 0:
        return 0.0
    degree = A.sum(axis=1)
    return float(sum(A[np.ix_(labels == c, labels == c)].sum() / two_m - (degree[labels == c].sum() / two_m) ** 2
                     for c in np.unique(labels)))


def evaluate_clustering(y_true, y_pred):
    """Bo cac nut khong co nhan that (y_true < 0), nhu o Birth-Death."""
    known = np.asarray(y_true) >= 0
    y_true, y_pred = np.asarray(y_true)[known], np.asarray(y_pred)[known]
    return {
        "NMI": float(normalized_mutual_info_score(y_true, y_pred)),
        "NF1": compute_nf1(y_true, y_pred),
        "ARI": float(adjusted_rand_score(y_true, y_pred)),
        "MacroF1": float(compute_best_mapping_f1(y_true, y_pred)),
    }


def seu_recall(dynamic, truth):
    """Ti le nut doi cum (ke ca landmark va nut moi co nhan) nam trong tap nut dong, trung binh tren cac buoc co nut doi cum."""
    hits = []
    for t in range(1, len(truth)):
        moved = np.where((truth[t] != truth[t - 1]) & (truth[t] >= 0))[0]
        if len(moved):
            hits.append(np.isin(moved, dynamic[t]).mean())
    return float(np.mean(hits))
