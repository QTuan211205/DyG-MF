import os
import time
import pandas as pd
import numpy as np

def sample_flickr_edges(input_path, output_path, max_nodes=3000, read_lines=1500000):
    """
    Trich xuat mot phan (subset) tu toan bo file edges.csv cua Flickr.
    - input_path: Datasets/edges.csv (file goc ~901MB)
    - output_path: Datasets/flickr_sample.csv (file trich mau ~5-10MB)
    - max_nodes: So luong nut hoat dong tich cuc nhat can lay (mac dinh: 3,000 nut)
    - read_lines: So dong doc vao de loc top nodes (1.5 trieu dong dau giup tiet kiem RAM)
    """
    print("=" * 60)
    print("BAT DAU TRICH XUAT MOT PHAN DATASET FLICKR")
    print(f"File goc: {input_path}")
    print(f"Muc tieu lay: Top {max_nodes:,} nut hoat dong tich cuc nhat")
    print("=" * 60)
    
    t0 = time.time()
    
    # Buoc 1: Doc mot phan file edges.csv de tranh tran RAM
    print("[1/3] Dang doc du lieu tu edges.csv (khoang 1.5 trieu dong dau)...")
    df = pd.read_csv(input_path, comment='#', header=None, nrows=read_lines,
                     names=['source', 'target', 'weight', 'time'])
    print(f"      -> Da doc thanh cong {len(df):,} dong tuong tac.")
    
    # Buoc 2: Tim top max_nodes nut co nhieu ket noi nhat (Degree cao nhat)
    print(f"[2/3] Dang tim top {max_nodes:,} nut hoat dong soi noi nhat...")
    all_users = pd.concat([df['source'], df['target']])
    top_nodes = all_users.value_counts().head(max_nodes).index
    top_nodes_set = set(top_nodes)
    
    # Loc ra cac canh noi giua cac nut trong tap top_nodes nay (Induced subgraph)
    sub_df = df[df['source'].isin(top_nodes_set) & df['target'].isin(top_nodes_set)].copy()
    
    # Sap xep theo thu tu thoi gian tang dan
    sub_df = sub_df.sort_values('time')
    
    # Buoc 3: Luu ra file flickr_sample.csv
    print(f"[3/3] Dang luu mang con ra file: {output_path}...")
    sub_df.to_csv(output_path, index=False)
    
    num_unique_nodes = len(set(sub_df['source']).union(set(sub_df['target'])))
    file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
    
    print("-" * 60)
    print("TRICH XUAT HOAN TAT!")
    print(f"- So nut thuc te trong mau   : {num_unique_nodes:,} nut")
    print(f"- So luong canh (tuong tac)  : {len(sub_df):,} canh")
    print(f"- Kich thuoc file mau        : {file_size_mb:.2f} MB")
    print(f"- Thoi gian xu ly            : {time.time() - t0:.2f} giay")
    print("=" * 60)

if __name__ == "__main__":
    raw_edges = os.path.join("Datasets", "edges.csv")
    sample_edges = os.path.join("Datasets", "flickr_sample.csv")
    sample_flickr_edges(raw_edges, sample_edges, max_nodes=2000, read_lines=1500000)
