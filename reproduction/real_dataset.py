import numpy as np
import scipy.sparse as sp
import pandas as pd

def load_real_world_network(edge_file, num_snapshots=5, max_nodes=None, sep=','):
    """
    Doc du lieu do thi dong thuc te tu file danh sach canh co timestamp.
    Tu dong nhan dien cac cot source, target, time va chia thanh T snapshot dong deu.
    """
    print(f"[*] Dang doc du lieu thuc te tu: {edge_file}")
    
    first_line = pd.read_csv(edge_file, nrows=1, sep=sep)
    cols = [c.strip().lower() for c in first_line.columns]
    
    if 'source' in cols and 'target' in cols:
        df = pd.read_csv(edge_file, sep=sep, comment='#')
        df.columns = [c.strip().lower() for c in df.columns]
        src_col = 'source'
        dst_col = 'target'
        time_col = 'time' if 'time' in df.columns else df.columns[-1]
    else:
        df = pd.read_csv(edge_file, sep=sep, comment='#', header=None)
        src_col = 0
        dst_col = 1
        time_col = df.columns[-1]
        
    df = df[[src_col, dst_col, time_col]].copy()
    df.columns = ['src', 'dst', 'time']
    
    df['src'] = pd.to_numeric(df['src'], errors='coerce')
    df['dst'] = pd.to_numeric(df['dst'], errors='coerce')
    df['time'] = pd.to_numeric(df['time'], errors='coerce')
    df = df.dropna().sort_values('time').reset_index(drop=True)
    
    df['src'] = df['src'].astype(int)
    df['dst'] = df['dst'].astype(int)
    
    print(f"    -> Tong so tuong tac: {len(df):,} dong.")
    
    if max_nodes is not None and max_nodes > 0:
        active_nodes = pd.concat([df['src'], df['dst']]).value_counts().head(max_nodes).index
        df = df[df['src'].isin(active_nodes) & df['dst'].isin(active_nodes)].copy().reset_index(drop=True)
        print(f"    -> Da loc tap con cua {len(active_nodes):,} nut hoat dong tich cuc ({len(df):,} canh).")
        
    unique_nodes = np.unique(np.concatenate([df['src'].values, df['dst'].values]))
    node_to_idx = {node: i for i, node in enumerate(unique_nodes)}
    n = len(unique_nodes)
    
    df['src_idx'] = df['src'].map(node_to_idx)
    df['dst_idx'] = df['dst'].map(node_to_idx)
    
    # Chia thanh T snapshot dong deu theo luong tuong tac (Quantile-based slicing)
    chunk_size = len(df) // num_snapshots
    graphs = []
    print(f"[*] Dang chia thanh {num_snapshots} snapshots dong deu:")
    for t in range(num_snapshots):
        start_idx = t * chunk_size
        end_idx = len(df) if t == num_snapshots - 1 else (t + 1) * chunk_size
        sub_df = df.iloc[start_idx:end_idx]
        
        A = np.zeros((n, n), dtype=np.float32)
        srcs = sub_df['src_idx'].values
        dsts = sub_df['dst_idx'].values
        A[srcs, dsts] = 1.0
        A[dsts, srcs] = 1.0
        np.fill_diagonal(A, 0.0)
        
        # Dam bao khong co nut co lap hoan toan bang cach ket noi voi nut co bac cao
        isolated = np.where(np.sum(A, axis=1) == 0)[0]
        if len(isolated) > 0:
            top_deg = np.argmax(np.sum(A, axis=1))
            for iso in isolated:
                A[iso, top_deg] = A[top_deg, iso] = 1.0
                
        graphs.append(A)
        print(f"    - Snapshot {t+1}: {np.sum(A > 0)//2:,} canh.")
        
    return graphs, n

def compute_modularity(A, labels):
    labels = np.asarray(labels, dtype=int)
    m = np.sum(A) / 2.0
    if m == 0: return 0.0
    k = np.sum(A, axis=1)
    Q = 0.0
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        if len(idx) == 0: continue
        A_sub = A[np.ix_(idx, idx)]
        Q += (np.sum(A_sub) / (2.0 * m)) - ((np.sum(k[idx]) / (2.0 * m)) ** 2)
    return float(Q)
