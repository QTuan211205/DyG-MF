"""
Trich mot tap con nho cua bo Birth-Death (thu muc data/birthdeath_100k/, 100K nut, 10 snapshot)
de chay duoc voi ma tran day du n x n.

Cach chon (giu nguyen su kien sinh/chet cong dong cua bo goc):
  1. Doc birthdeath.timeline -> moi "meta-community" M_k va chi so cong dong cua no o moi t.
  2. Voi moi cong dong MOI SINH (khong co o t=1), tim cong dong DANG CHET da dong gop
     nhieu nut nhat cho no -> mot cap (chet -> sinh).
  3. Lay n_pairs cap co thoi diem chet o giua chuoi thoi gian + n_stable cong dong ton tai
     suot 10 snapshot (chon ngau nhien theo seed).
  4. Tap nut = hop moi thanh vien cua cac cong dong da chon o moi thoi diem.
     Nhan o thoi diem t = chi so cong dong da chon chua nut do, hoac -1 neu nut khong ton tai
     / dang o cong dong khong duoc chon (bi bo qua khi danh gia).
  5. Canh o thoi diem t = do thi con cam sinh tren tap nut.

Dau ra: data/samples/birthdeath_sample_edges.csv (t,u,v) va data/samples/birthdeath_sample_labels.csv,
kem data/samples/birthdeath_sample_info.json ghi lai cach cat (results/runs.csv doc file nay).

Mau 2394 nut dang co trong repo duoc cat voi seed=0. Chay script voi seed mac dinh hien tai (42) se ghi de bang mot mau khac
(2446 nut), khi do phai chay lai moi thi nghiem Birth-Death.
"""
import os
import json
import collections
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(ROOT, "data", "birthdeath_100k")
OUT_DIR = os.path.join(ROOT, "data", "samples")
T = 10


def read_timeline(path):
    tl = {}
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        name, rest = line.split(":")
        tl[name] = {int(a): int(b) for a, b in (x.split("=") for x in rest.strip(",").split(",") if x)}
    return tl


def read_comms(t):
    path = os.path.join(SRC_DIR, f"birthdeath.t{t:02d}.comm")
    return [set(map(int, l.split())) for l in open(path) if l.strip()]


def main(n_pairs=3, n_stable=4, seed=42):
    tl = read_timeline(os.path.join(SRC_DIR, "birthdeath.timeline"))
    comms = {t: read_comms(t) for t in range(1, T + 1)}

    def members(meta, t):
        return comms[t][tl[meta][t] - 1] if t in tl[meta] else set()

    born = [m for m, d in tl.items() if min(d) > 1]
    pairs = []
    for b in born:
        tb = min(tl[b])
        src = collections.Counter()
        for m, d in tl.items():
            if (tb - 1) in d and m != b:
                src[m] = len(members(m, tb - 1) & members(b, tb))
        parent, cnt = src.most_common(1)[0]
        if max(tl[parent]) < T:  # nguon chinh la mot cong dong dang chet
            pairs.append((parent, b, max(tl[parent]), cnt))
    # uu tien cac cap chet o giua chuoi (de thay ro truoc/sau su kien)
    pairs.sort(key=lambda x: abs(x[2] - T / 2))
    pairs = pairs[:n_pairs]

    rng = np.random.default_rng(seed)
    stable_pool = sorted(m for m, d in tl.items() if len(d) == T)
    stable = list(rng.choice(stable_pool, size=n_stable, replace=False))
    selected = [p[0] for p in pairs] + [p[1] for p in pairs] + stable
    print("Cap chet -> sinh:", [(d, b, f"chet sau t={td}", f"{c} nut chuyen sang") for d, b, td, c in pairs])
    print("Cong dong on dinh:", stable)

    node_set = set()
    for m in selected:
        for t in range(1, T + 1):
            node_set |= members(m, t)
    nodes = np.array(sorted(node_set))
    idx = {u: i for i, u in enumerate(nodes)}
    n = len(nodes)

    labels = np.full((n, T), -1, dtype=int)
    for k, m in enumerate(selected):
        for t in range(1, T + 1):
            for u in members(m, t):
                labels[idx[u], t - 1] = k

    edge_rows = []
    for t in range(1, T + 1):
        e = pd.read_csv(os.path.join(SRC_DIR, f"birthdeath.t{t:02d}.edges"), sep=r"\s+",
                        header=None, names=["u", "v"], engine="c")
        e = e[e["u"].isin(node_set) & e["v"].isin(node_set)]
        u = e["u"].map(idx).values
        v = e["v"].map(idx).values
        a, b = np.minimum(u, v), np.maximum(u, v)
        keep = a != b
        uv = np.unique(np.stack([a[keep], b[keep]], 1), axis=0)
        edge_rows.append(pd.DataFrame({"t": t - 1, "u": uv[:, 0], "v": uv[:, 1]}))
        alive = labels[:, t - 1] >= 0
        print(f"  t={t:2d}: {len(uv):6d} canh, {alive.sum():5d} nut co nhan, "
              f"{len(np.unique(labels[alive, t - 1]))} cong dong")

    os.makedirs(OUT_DIR, exist_ok=True)
    pd.concat(edge_rows).to_csv(os.path.join(OUT_DIR, "birthdeath_sample_edges.csv"), index=False)
    lab = pd.DataFrame(labels, columns=[f"t{t}" for t in range(T)])
    lab.insert(0, "orig_id", nodes)
    lab.insert(0, "node", np.arange(n))
    lab.to_csv(os.path.join(OUT_DIR, "birthdeath_sample_labels.csv"), index=False)
    info = {"source": "data/birthdeath_100k", "n_pairs": n_pairs, "n_stable": n_stable, "seed": seed, "nodes": n, "selected": [str(m) for m in selected]}
    with open(os.path.join(OUT_DIR, "birthdeath_sample_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print(f"Da luu tap con: {n} nut, {len(selected)} cong dong.")


if __name__ == "__main__":
    main()
