import os, time, pickle, argparse, csv
from typing import Optional

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

try:
    import seaborn as sns
    _HAS_SEABORN = True
except Exception:
    _HAS_SEABORN = False

from torch_geometric.data import Data
import torch_geometric.utils as pyg_utils
from torch_geometric.loader import NeighborLoader
import networkx as nx

from pcra_pp_model import PCRAGCN  


def predict_from_logits(logits: torch.Tensor, threshold: Optional[float]):
    """
    Convert model logits to predicted labels (0/1).
    If threshold is None, fall back to argmax (multiclass decision).
    If threshold is given, compute P(class=1) and compare to it.
    """
    if threshold is None:
        return logits.argmax(dim=1)

    # Binary decision on probability of class=1
    if logits.ndim == 2 and logits.size(1) == 1:
        # single-logit (BCE-with-logits) head
        p1 = torch.sigmoid(logits.view(-1))
    else:
        # 2+ logits (CrossEntropy) head: take probability of class index 1
        p1 = torch.softmax(logits, dim=1)[:, 1]
    return (p1 >= threshold).long()


def probs_class1_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Return P(y=1) for either BCE-with-logits ([B] or [B,1]) or CE ([B,2..])."""
    if logits.ndim == 2 and logits.size(1) == 1:
        return torch.sigmoid(logits.view(-1))
    if logits.ndim == 1:
        return torch.sigmoid(logits)
    return torch.softmax(logits, dim=1)[:, 1]


def save_confusion_matrix(cm, out_path, title):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.figure(figsize=(8, 6))
    if _HAS_SEABORN:
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    else:
        plt.imshow(cm, interpolation='nearest', cmap='Blues'); plt.colorbar()
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, str(cm[i, j]), ha='center', va='center')
        plt.xticks(range(cm.shape[1])); plt.yticks(range(cm.shape[0]))
    plt.title(title); plt.xlabel('Predicted'); plt.ylabel('Actual')
    plt.savefig(out_path, bbox_inches='tight'); plt.close()


def infer_dataset_name(graph_path: str) -> str:
    p = graph_path.lower()
    if "ctu13" in p or "ctu-13" in p or "ctu" in p:
        return "CTU-13"
    if "cicids2017" in p or "cicids" in p:
        return "CICIDS2017"
    return os.path.splitext(os.path.basename(graph_path))[0]


def infer_metrics_dir(graph_path: str) -> str:
    """Default metrics dir from graph path (Phase-3 folder layout)."""
    ds = infer_dataset_name(graph_path)
    if ds == "CICIDS2017":
        return os.path.normpath(os.path.join("..", "data", "graphs_cicids2017", "metrics"))
    elif ds == "CTU-13":
        return os.path.normpath(os.path.join("..", "data", "graphs_ctu13", "metrics"))
    else:
        return "."


def load_graph_as_pyg_data(path: str):
    ext = os.path.splitext(path)[1].lower()
    if ext in {".pt", ".pth"}:
        try:
            try:
                obj = torch.load(path, map_location="cpu", weights_only=False)
            except TypeError:
                obj = torch.load(path, map_location="cpu")
        except Exception as e:
            print(f"[ERROR] torch.load failed for {path}: {e}"); return None
        if isinstance(obj, Data): return obj
        if isinstance(obj, dict) and {'x', 'edge_index', 'y'}.issubset(obj.keys()):
            return Data(**obj)
        print(f"[ERROR] {path} via torch.load is not Data or (x,edge_index,y) dict."); return None

    if ext in {".pkl", ".pickle", ".gpickle"}:
        try:
            with open(path, "rb") as f: obj = pickle.load(f)
            if isinstance(obj, Data): return obj
            if isinstance(obj, dict) and {'x', 'edge_index', 'y'}.issubset(obj.keys()):
                return Data(**obj)
            if isinstance(obj, (nx.Graph, nx.DiGraph)):
                G = obj
            else:
                try:
                    G = nx.read_gpickle(path)
                except Exception:
                    G = None
            if G is not None:
                for n in G.nodes():
                    G.nodes[n].setdefault('x', torch.tensor([1.0], dtype=torch.float32))
                    G.nodes[n].setdefault('y', 0)
                data = pyg_utils.from_networkx(G)
                if not hasattr(data, 'x') or data.x is None:
                    data.x = torch.ones((G.number_of_nodes(), 1), dtype=torch.float32)
                if not hasattr(data, 'y') or data.y is None:
                    data.y = torch.zeros(G.number_of_nodes(), dtype=torch.long)
                if isinstance(data.x, list): data.x = torch.stack(data.x)
                if isinstance(data.y, list): data.y = torch.tensor(data.y, dtype=torch.long)
                return data
            print(f"[ERROR] {path} is not Data/dict/NetworkX after pickle load.")
            return None
        except Exception as e:
            print(f"[ERROR] pickle/NetworkX load failed for {path}: {e}")
            return None

    try:
        obj = torch.load(path, map_location="cpu")
        if isinstance(obj, Data): return obj
        if isinstance(obj, dict) and {'x', 'edge_index', 'y'}.issubset(obj.keys()):
            return Data(**obj)
    except Exception as e:
        print(f"[ERROR] Unknown ext; torch.load failed for {path}: {e}")
    print(f"[ERROR] Unsupported graph file format for {path}. Use .pt/.pth/.pickle/.gpickle")
    return None


def _repair_graph_inplace(data: Data) -> Data:
    num_nodes = data.num_nodes
    ei = data.edge_index
    mask = (ei[0] < num_nodes) & (ei[1] < num_nodes)
    kept = int(mask.sum().item())
    if kept < ei.size(1):
        print(f"[REPAIR] Dropping {ei.size(1) - kept} / {ei.size(1)} invalid edges.")
        data.edge_index = ei[:, mask]
    if hasattr(data, "y") and data.y.numel() != num_nodes:
        raise RuntimeError(f"y length {data.y.numel()} != num_nodes {num_nodes}")
    return data


def _sanitize_features_inplace(d: Data, auto_augment: bool = True) -> Data:
    if d.x is None:
        d.x = torch.ones((d.num_nodes, 1), dtype=torch.float32)

    X = d.x.to(torch.float32)
    X = torch.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)

    need_augment = (X.ndim == 1) or (X.size(1) == 1) or (torch.isfinite(X).all() and X.var() < 1e-12)
    if auto_augment and need_augment:
        num_nodes = int(d.num_nodes)
        base = X if X.ndim == 2 else X.view(-1, 1)
        deg_out = pyg_utils.degree(d.edge_index[0], num_nodes=num_nodes).view(-1, 1)
        deg_in  = pyg_utils.degree(d.edge_index[1], num_nodes=num_nodes).view(-1, 1)
        t_idx   = torch.arange(num_nodes, dtype=torch.float32).view(-1, 1)
        t_idx   = (t_idx - t_idx.min()) / (t_idx.max() - t_idx.min() + 1e-9)
        X = torch.cat([base, torch.log1p(deg_in), torch.log1p(deg_out), t_idx], dim=1)
        print(f"[AUG] Auto-augmented features -> x_dim={X.size(1)}")

    n = X.size(0); sample = min(100_000, n)
    if sample < n:
        step = max(1, n // sample)
        idx = torch.arange(0, n, step)[:sample]
        Xs = X[idx]
    else:
        Xs = X
    try:
        q_lo = torch.quantile(Xs, 0.001, dim=0)
        q_hi = torch.quantile(Xs, 0.999, dim=0)
    except Exception:
        q_lo = Xs.min(dim=0).values
        q_hi = Xs.max(dim=0).values

    q_lo = torch.where(torch.isfinite(q_lo), q_lo, torch.zeros_like(q_lo))
    q_hi = torch.where(torch.isfinite(q_hi), q_hi, torch.ones_like(q_hi))

    X = torch.clamp(X, min=q_lo, max=q_hi)
    denom = (q_hi - q_lo).clamp_min(1e-6)
    X = (X - q_lo) / denom

    d.x = X.contiguous()
    print(f"[SANITIZE] x_dim={d.x.size(1)} | clamped @ [0.1%, 99.9%] and scaled to ~[0,1]")
    return d


def load_compatible_state_dict(model, state):
    msd = model.state_dict()
    raw = state.get('model_state_dict', state)
    filtered = {k: v for k, v in raw.items() if k in msd and v.shape == msd[k].shape}
    skipped = [k for k in raw.keys() if k not in filtered or raw[k].shape != msd.get(k, None).shape]
    missing = [k for k in msd.keys() if k not in filtered]
    msd.update(filtered)
    model.load_state_dict(msd, strict=False)
    print(f"[LOAD] Loaded {len(filtered)} keys; skipped {len(skipped)}; missing {len(missing)} (random init).")


# ------------------------ evaluate ------------------------

def evaluate(graph_path,
             model_path,
             output_dir=None,
             metrics_csv=None,
             batch_size=16384,
             threshold: Optional[float] = None):
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = load_graph_as_pyg_data(graph_path)
    if data is None:
        print("[ABORTED] Graph could not be loaded."); return
    data = _repair_graph_inplace(data)
    data = _sanitize_features_inplace(data, auto_augment=True)

    num_nodes = int(data.num_nodes)
    input_dim = int(data.x.size(1))
    num_classes = int(data.y.max().item()) + 1

    if not os.path.exists(model_path):
        print(f"[ERROR] Model file not found: {model_path}"); return

    model = PCRAGCN(input_dim=input_dim, hidden_dim=128, output_dim=num_classes).to(device)
    try:
        state = torch.load(model_path, map_location=device)
        load_compatible_state_dict(model, state)
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}"); return

    # Batched inference (exact neighborhoods)
    inf_loader = NeighborLoader(
        data,
        input_nodes=None,                # all nodes
        num_neighbors=[-1, -1],         # exact 2-hop receptive field for 2-layer GCN
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        persistent_workers=False
    )

    if threshold is not None:
        if not (0.0 <= float(threshold) <= 1.0):
            raise ValueError(f"--threshold must be in [0,1], got {threshold}")
        print(f"[THRESH] Using decision threshold = {threshold:.4f}")
    else:
        print("[THRESH] Using argmax (no threshold override)")

    model.eval()
    y_true = np.empty(num_nodes, dtype=np.int64)
    y_pred = np.empty(num_nodes, dtype=np.int64)

    # τ-sweep collectors
    prob_list = []
    true_list = []

    idx_offset = 0
    with torch.no_grad():
        for batch in inf_loader:
            batch = batch.to(device)
            bsz = int(batch.batch_size)
            target_idx = torch.arange(bsz, device=device)

            logits = model(batch.x, batch.edge_index)
            logits = logits[target_idx]

            # predictions (with/without threshold)
            pred = predict_from_logits(logits, threshold).detach().cpu().numpy()
            true = batch.y[target_idx].detach().cpu().numpy()

            # class-1 probability for τ-sweep
            p1 = probs_class1_from_logits(logits).detach().cpu().numpy()
            prob_list.append(p1)
            true_list.append(true)

            y_pred[idx_offset:idx_offset + bsz] = pred
            y_true[idx_offset:idx_offset + bsz] = true
            idx_offset += bsz

    assert idx_offset == num_nodes, f"Collected {idx_offset} preds for {num_nodes} nodes."

    t_eval = time.perf_counter() - t0
    acc = float((y_pred == y_true).mean())
    correct = int((y_pred == y_true).sum())
    print(f"[EVAL] Accuracy: {acc*100:.2f}% ({correct}/{num_nodes}) | time={t_eval:.2f}s | batch={batch_size}")

    # Classification report
    report_txt = classification_report(y_true, y_pred, zero_division=0)
    print("\n[Classification Report]\n", report_txt)

    # Positive-class metrics (for CSV)
    rep = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    p1_prec = rep.get('1', {}).get('precision', 0.0)
    p1_recl = rep.get('1', {}).get('recall',    0.0)
    p1_f1   = rep.get('1', {}).get('f1-score',  0.0)

    # Output dirs / filenames
    ds_name = infer_dataset_name(graph_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        rep_name = "pcra_classification_report.txt" if threshold is None else f"pcra_classification_report_thr{int(100*threshold):02d}.txt"
        with open(os.path.join(output_dir, rep_name), "w", encoding="utf-8") as f:
            f.write(report_txt)
        cm = confusion_matrix(y_true, y_pred)
        cm_name = "pcra_confusion_matrix.png" if threshold is None else f"pcra_confusion_matrix_thr{int(100*threshold):02d}.png"
        save_confusion_matrix(cm, os.path.join(output_dir, cm_name), f"Confusion Matrix – PCRA++ ({ds_name})")

    # -------- Consistent metrics CSV (single schema) --------
    if metrics_csv is None or metrics_csv.strip() == "":
        # choose default based on dataset + threshold
        mdir = infer_metrics_dir(graph_path)
        os.makedirs(mdir, exist_ok=True)
        base = "pcra_eval_times.csv" if threshold is None else f"pcra_eval_times_thr{int(100*threshold):02d}.csv"
        metrics_csv = os.path.join(mdir, base)
    else:
        os.makedirs(os.path.dirname(metrics_csv), exist_ok=True)

    write_header = not os.path.exists(metrics_csv)
    with open(metrics_csv, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow([
                "dataset","num_nodes","num_edges","accuracy",
                "precision_pos","recall_pos","f1_pos",
                "total_eval_time_sec","batch_size","threshold"
            ])
        w.writerow([
            ds_name,
            int(data.num_nodes),
            int(data.edge_index.size(1)),
            float(acc),
            float(p1_prec), float(p1_recl), float(p1_f1),
            float(t_eval),
            int(batch_size),
            "" if threshold is None else float(threshold)
        ])
    print(f"[OK] metrics -> {metrics_csv}")

    # -------- Per-sample probabilities CSV for τ-sweep --------
    import pandas as pd
    probs_dir = infer_metrics_dir(graph_path)
    os.makedirs(probs_dir, exist_ok=True)
    tag = "cicids" if ds_name == "CICIDS2017" else ("ctu13" if ds_name == "CTU-13" else ds_name.lower())
    probs_csv = os.path.join(probs_dir, f"{tag}_pcra_probs.csv")

    y_all = np.concatenate(true_list).astype(int)
    p_all = np.concatenate(prob_list).astype(float)
    pd.DataFrame({"y_true": y_all, "p1": p_all}).to_csv(probs_csv, index=False)
    print(f"[OK] wrote probs -> {probs_csv}")


# ------------------------ CLI ------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate PCRA++ (batched, sanitized features)")
    parser.add_argument('--graph', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', default=None)
    parser.add_argument('--metrics_csv', default=None,
                        help="If omitted, auto-saves under dataset metrics dir with a consistent schema.")
    parser.add_argument('--batch_size', type=int, default=16384)
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional decision threshold for class-1 probability (0–1). If omitted, uses argmax."
    )
    args = parser.parse_args()

    evaluate(
        args.graph,
        args.model,
        output_dir=args.output,
        metrics_csv=args.metrics_csv,
        batch_size=args.batch_size,
        threshold=args.threshold
    )
