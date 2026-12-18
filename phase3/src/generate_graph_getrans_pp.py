# ==============================================
# Purpose: Build GETrans++ graph (single PyG Data) from flow CSV
# Status: Phase 3 best-practice – chunked, offset-correct, labeled, logged
# ==============================================

import os
import argparse
import time
from typing import Iterable, Tuple, List

import torch
from torch_geometric.data import Data
import pandas as pd

# ------------------------------
# # Feature construction
# ------------------------------

import numpy as np

def build_features(df: pd.DataFrame, label_col: str = "Label") -> torch.Tensor:
    """
    Auto-select numeric flow columns, exclude the label, log1p + per-chunk min-max normalize.
    Fast, memory-light, and requires no global pass.
    """
    # Pick numeric columns except the label
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if label_col in num_cols:
        num_cols.remove(label_col)
    if not num_cols:
        return torch.ones((len(df), 1), dtype=torch.float32)

    X = df[num_cols].astype(float).fillna(0.0).clip(lower=0.0)  # clip negatives for log1p
    X = np.log1p(X)

    minv = X.min(axis=0)
    maxv = X.max(axis=0)
    denom = (maxv - minv).replace(0.0, 1.0)
    X = (X - minv) / denom

    return torch.tensor(X.values, dtype=torch.float32)

# ------------------------------
# Label mapping utilities
# ------------------------------
def map_labels(series: pd.Series, attack_values: List[str]) -> torch.Tensor:
    """
    Map raw labels to {0,1} where 1 = attack, 0 = benign.
    attack_values is a list of strings that should be considered 'attack'.
    Everything else becomes 0 by default.
    """
    # Lowercase compare for robust mapping
    attack_set = {str(v).strip().lower() for v in attack_values}
    mapped = series.astype(str).str.lower().str.strip().apply(lambda v: 1 if v in attack_set else 0)
    return torch.tensor(mapped.values, dtype=torch.long)

def _is_attack_label(raw_label: str, attack_tokens, mode: str = "substring") -> bool:
    if raw_label is None:
        return False
    lab = str(raw_label).strip().lower()
    toks = [t.strip().lower() for t in attack_tokens]
    if mode == "exact":
        return lab in toks
    # substring: match if *any* token appears anywhere in the label string
    return any(t and (t in lab) for t in toks)

def chunk_iter(csv_path: str, chunk_size: int) -> Iterable[pd.DataFrame]:
    return pd.read_csv(csv_path, chunksize=chunk_size, low_memory=True)

from typing import List
import time
import torch
from torch_geometric.data import Data

def build_graph(csv_path: str,
                label_col: str,
                attack_values: List[str],
                chunk_size: int = 100_000,
                match_mode: str = "substring") -> Data:
    # Defensive normalize tokens once
    attack_tokens = [t.strip().lower() for t in (attack_values or []) if str(t).strip()]

    def _is_attack_label(raw_label) -> bool:
        if raw_label is None:
            return False
        lab = str(raw_label).strip().lower()
        if not lab or not attack_tokens:
            return False
        if match_mode == "exact":
            return lab in attack_tokens
        # substring: any token contained in the label string
        return any(tok in lab for tok in attack_tokens)

    x_list, y_list, ei_list = [], [], []
    node_offset = 0

    total_rows = 0
    total_edges = 0
    total_labels = {0: 0, 1: 0}

    t0 = time.perf_counter()
    for i, chunk in enumerate(chunk_iter(csv_path, chunk_size)):
        n = len(chunk)
        if n <= 1:
            continue

        # Ensure label column exists in this chunk
        if label_col not in chunk.columns:
            raise KeyError(f"Label column '{label_col}' not found in CSV chunk. "
                           f"Available: {list(chunk.columns)}")

        # Features 
        x_chunk = build_features(chunk, label_col=label_col)  # -> torch.Tensor [n, F]

        # Map labels to {0,1} with chosen match mode
        y_np = chunk[label_col].apply(lambda v: 1 if _is_attack_label(v) else 0).astype("int64").values
        y_chunk = torch.from_numpy(y_np).long()  # -> torch.LongTensor [n]

        zeros = int((y_np == 0).sum())
        ones  = int((y_np == 1).sum())
        print(f"[CHUNK {i:04d}] rows={n} | labels -> 0:{zeros}  1:{ones}")

        # Chain edges within the chunk; shift by node_offset to keep global indexing
        if n > 1:
            e0 = torch.arange(0, n - 1, dtype=torch.long) + node_offset
            e1 = torch.arange(1, n,     dtype=torch.long) + node_offset
            ei_chunk = torch.stack([e0, e1], dim=0)  # [2, n-1]
        else:
            ei_chunk = torch.empty((2, 0), dtype=torch.long)

        x_list.append(x_chunk)
        y_list.append(y_chunk)
        ei_list.append(ei_chunk)

        node_offset += n
        total_rows  += n
        total_edges += ei_chunk.size(1)
        total_labels[0] += zeros
        total_labels[1] += ones

    if not x_list:
        raise RuntimeError("No data found / all chunks empty? Check CSV path and filters.")

    X  = torch.cat(x_list, dim=0)           # [N, F]
    Y  = torch.cat(y_list, dim=0)           # [N]
    EI = torch.cat(ei_list, dim=1)          # [2, E]

    data = Data(x=X, edge_index=EI, y=Y)

    # Sanity checks performed
    if EI.numel() > 0:
        ei_max = int(data.edge_index.max())
        assert ei_max < data.num_nodes, f"edge_index max {ei_max} >= num_nodes {data.num_nodes}"
    assert data.y.numel() == data.num_nodes, \
        f"y length {data.y.numel()} != num_nodes {data.num_nodes}"

    t1 = time.perf_counter()
    print(f"[SUMMARY] nodes={int(data.num_nodes)}  edges={int(data.edge_index.size(1))}  "
          f"labels -> 0:{total_labels[0]}  1:{total_labels[1]}")
    print(f"[TIME] graph build took {t1 - t0:.2f}s")

    if total_labels[1] == 0:
        print("[WARN] No attack labels detected in full graph. Check label column/value mapping.")

    return data

def get_default_paths(dataset: str) -> Tuple[str, str, str]:
    """
    Returns (csv_path, out_dir, out_file_path) defaults per dataset.
    """
    dataset = dataset.lower()
    if dataset == "cicids2017":
        csv_path = "../data/flows/cicids2017_combined_cleaned.csv"
        out_dir  = "../data/graphs_cicids2017"
        out_file = "cicids2017_getrans_pp_graph.pt"
    elif dataset == "ctu13":
        csv_path = "../data/flows/ctu13_combined_cleaned.csv"
        out_dir  = "../data/graphs_ctu13"
        out_file = "ctu13_getrans_pp_graph.pt"
    else:
        raise ValueError("Unknown dataset; choose from {cicids2017, ctu13}")
    return csv_path, out_dir, os.path.join(out_dir, out_file)

def main():
    parser = argparse.ArgumentParser(description="Generate GETrans++ graph from flow CSV")
    parser.add_argument("--dataset", choices=["cicids2017", "ctu13"], required=True)
    parser.add_argument("--csv", default=None, help="Override path to combined CSV")
    parser.add_argument("--out", default=None, help="Override output .pt file path")
    parser.add_argument("--chunk-size", type=int, default=100_000)
    parser.add_argument("--label-col", default="Label", help="Column with labels in CSV")
    parser.add_argument("--attack-values", default="attack,ddos,botnet",
                        help="Comma-separated values considered as ATTACK (case-insensitive)")
    parser.add_argument("--match", choices=["exact", "substring"], default="substring",
                    help="How to match attack-values against labels (default: substring).")

    args = parser.parse_args()

    csv_path, out_dir, out_file = get_default_paths(args.dataset)
    if args.csv:
        csv_path = args.csv
    if args.out:
        out_file = args.out

    os.makedirs(out_dir, exist_ok=True)

    attack_values = [v.strip() for v in args.attack_values.split(",") if v.strip()]
    print(f"[GraphGen - GETrans++] dataset={args.dataset} | csv={csv_path} | out={out_file} | chunk={args.chunk_size}")
    print(f"[LabelMap] '{args.label_col}': attack values = {attack_values}")

    data = build_graph(csv_path,
                    label_col=args.label_col,
                    attack_values=attack_values,
                    chunk_size=args.chunk_size,
                    match_mode=args.match)   


    torch.save(data, out_file)
    print(f"[SAVED] GETrans++ graph -> {out_file}")

if __name__ == "__main__":
    main()
