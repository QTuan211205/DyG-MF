import collections
import numpy as np
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score, f1_score
from scipy.optimize import linear_sum_assignment


def _groups(labels):
    g = collections.defaultdict(list)
    for i, c in enumerate(labels):
        g[c].append(i)
    return g


def compute_nf1(y_true, y_pred):
    """
    Normalized F1 (NF1) - Rossetti et al. (2016), chi so bai bao DyG-MF dung cung NMI.
      * Moi cong dong du doan duoc ghep voi cong dong that chiem da so trong no -> F1 cua cap do.
      * Voi moi cong dong that duoc ghep, lay F1 lon nhat; F1_mean = trung binh cac gia tri nay.
      * coverage   = (#cong dong that duoc ghep) / (#cong dong that)
      * redundancy = (#cong dong du doan) / (#cong dong that duoc ghep)
      * NF1 = F1_mean * coverage / redundancy
    (Cai dat theo dinh nghia trong bai bao NF1, khong dung thu vien nf1 goc.)
    """
    true_groups = _groups(y_true)
    pred_groups = _groups(y_pred)
    best = {}
    for nodes in pred_groups.values():
        lab, hit = collections.Counter(y_true[nodes]).most_common(1)[0]
        prec = hit / len(nodes)
        rec = hit / len(true_groups[lab])
        f1 = 2 * prec * rec / (prec + rec)
        best[lab] = max(best.get(lab, 0.0), f1)
    coverage = len(best) / len(true_groups)
    redundancy = len(pred_groups) / len(best)
    return float(np.mean(list(best.values())) * coverage / redundancy)


def compute_best_mapping_f1(y_true, y_pred):
    """Macro-F1 sau khi ghep cum du doan voi cum that bang thuat toan Hungarian."""
    classes_true = np.unique(y_true)
    classes_pred = np.unique(y_pred)
    cost = np.zeros((len(classes_true), len(classes_pred)))
    for i, c_t in enumerate(classes_true):
        for j, c_p in enumerate(classes_pred):
            cost[i, j] = -np.sum((y_true == c_t) & (y_pred == c_p))
    row_ind, col_ind = linear_sum_assignment(cost)
    mapping = {classes_pred[j]: classes_true[i] for i, j in zip(row_ind, col_ind)}
    mapped = np.array([mapping.get(p, -12345) for p in y_pred])
    return float(f1_score(y_true, mapped, labels=classes_true, average="macro"))


def evaluate_clustering(y_true, y_pred):
    """
    NMI, NF1, ARI, F1 (Hungarian). Nut co nhan that < 0 (khong ton tai / khong thuoc cong dong
    nao duoc chon o thoi diem do) bi bo qua.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    mask = y_true >= 0
    yt, yp = y_true[mask], y_pred[mask]
    return {
        "nmi": float(normalized_mutual_info_score(yt, yp)),
        "nf1": compute_nf1(yt, yp),
        "ari": float(adjusted_rand_score(yt, yp)),
        "f1": compute_best_mapping_f1(yt, yp),
    }


def compute_modularity(A, labels):
    """Modularity Q cua phan hoach labels tren do thi vo huong A."""
    labels = np.asarray(labels, dtype=int)
    m2 = A.sum()
    if m2 == 0:
        return 0.0
    k = A.sum(axis=1)
    Q = 0.0
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        Q += A[np.ix_(idx, idx)].sum() / m2 - (k[idx].sum() / m2) ** 2
    return float(Q)
