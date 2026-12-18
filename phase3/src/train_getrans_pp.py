import os, time, pickle, argparse, csv, random
import torch, torch.nn as nn
from torch_geometric.data import Data
import torch_geometric.utils as pyg_utils
from torch_geometric.loader import NeighborLoader
import networkx as nx

from getrans_pp_model import GETRANSPP  


def set_seed(seed: int = 42):
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

def load_graph_as_pyg_data(path: str):
    ext = os.path.splitext(path)[1].lower()
    if ext in {".pt", ".pth"}:
        try:
            try:
                obj = torch.load(path, map_location="cpu", weights_only=False)
            except TypeError:
                obj = torch.load(path, map_location="cpu")
        except Exception as e:
            print(f"[ERROR] torch.load failed for {path}: {e}")
            return None
        if isinstance(obj, Data): return obj
        if isinstance(obj, dict) and {'x','edge_index','y'}.issubset(obj.keys()):
            return Data(**obj)
        print(f"[ERROR] {path} via torch.load is not Data or (x,edge_index,y) dict.")
        return None

    if ext in {".pkl", ".pickle", ".gpickle"}:
        try:
            with open(path, "rb") as f: obj = pickle.load(f)
            if isinstance(obj, Data): return obj
            if isinstance(obj, dict) and {'x','edge_index','y'}.issubset(obj.keys()):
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
                if not hasattr(data,'x') or data.x is None:
                    data.x = torch.ones((G.number_of_nodes(),1),dtype=torch.float32)
                if not hasattr(data,'y') or data.y is None:
                    data.y = torch.zeros(G.number_of_nodes(),dtype=torch.long)
                if isinstance(data.x,list): data.x = torch.stack(data.x)
                if isinstance(data.y,list): data.y = torch.tensor(data.y,dtype=torch.long)
                return data
            print(f"[ERROR] {path} is not Data/dict/NetworkX after pickle load.")
            return None
        except Exception as e:
            print(f"[ERROR] pickle/NetworkX load failed for {path}: {e}")
            return None

    try:
        obj = torch.load(path, map_location="cpu")
        if isinstance(obj, Data): return obj
        if isinstance(obj, dict) and {'x','edge_index','y'}.issubset(obj.keys()):
            return Data(**obj)
    except Exception as e:
        print(f"[ERROR] Unknown ext; torch.load failed for {path}: {e}")

    print(f"[ERROR] Unsupported graph file format for {path}. Use .pt/.pth/.pickle/.gpickle")
    return None

def _repair_graph_inplace(data: Data) -> Data:
    num_nodes = data.num_nodes
    ei = data.edge_index
    mask = (ei[0] < num_nodes) & (ei[1] < num_nodes)
    if mask.sum().item() < ei.size(1):
        drop = int(ei.size(1) - mask.sum().item())
        print(f"[REPAIR] Dropping {drop} / {ei.size(1)} invalid edges.")
        data.edge_index = ei[:, mask]
    if hasattr(data,"y") and data.y.numel() != num_nodes:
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
        base = X if X.ndim == 2 else X.view(-1,1)
        deg_out = pyg_utils.degree(d.edge_index[0], num_nodes=num_nodes).view(-1, 1)
        deg_in  = pyg_utils.degree(d.edge_index[1], num_nodes=num_nodes).view(-1, 1)
        t_idx   = torch.arange(num_nodes, dtype=torch.float32).view(-1, 1)
        t_idx   = (t_idx - t_idx.min()) / (t_idx.max() - t_idx.min() + 1e-9)
        X = torch.cat([base, torch.log1p(deg_in), torch.log1p(deg_out), t_idx], dim=1)
        print(f"[AUG] Auto-augmented features -> x_dim={X.size(1)}")

    # Robust clamp & scale (sample-based quantiles)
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

def _make_class_weights(y: torch.Tensor, num_classes: int, device) -> torch.Tensor:
    counts = torch.bincount(y.to(torch.long), minlength=num_classes).float()
    weights = counts.sum() / (counts.clamp_min(1) * num_classes)
    return weights.to(device)

def save_ckpt(path, epoch, model, opt, scaler=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': opt.state_dict()
    }
    if scaler is not None:
        state['scaler_state_dict'] = scaler.state_dict()
    torch.save(state, path)

def load_ckpt_if_any(path, model, opt=None, scaler=None, device='cpu'):
    if not os.path.exists(path): return 0
    try:
        state = torch.load(path, map_location=device)
        msd = model.state_dict()
        raw = state.get('model_state_dict', state)
        filtered = {k:v for k,v in raw.items() if k in msd and v.shape == msd[k].shape}
        msd.update(filtered)
        model.load_state_dict(msd, strict=False)
        if opt and 'optimizer_state_dict' in state:
            try: opt.load_state_dict(state['optimizer_state_dict'])
            except Exception: pass
        if scaler and 'scaler_state_dict' in state:
            try: scaler.load_state_dict(state['scaler_state_dict'])
            except Exception: pass
        start_epoch = int(state.get('epoch', -1)) + 1
        print(f"[RESUME] Loaded {len(filtered)} keys; next epoch {start_epoch}")
        return max(0, start_epoch)
    except Exception as e:
        print(f"[WARN] Could not load checkpoint: {e}")
        return 0

def train(graph_path=None, model_output_path=None,
          epochs=50, lr=1e-2,
          batch_size=4096, num_neighbors="10,5",
          hidden_dim=128, loss_type="ce",
          metrics_csv=os.path.normpath(os.path.join("..","data","graphs_cicids2017","metrics","getrans_train_times.csv")),
          seed=42):

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = load_graph_as_pyg_data(graph_path)
    if data is None:
    	raise RuntimeError(f"Graph could not be loaded: {graph_path}")
    data = _repair_graph_inplace(data)
    data = _sanitize_features_inplace(data, auto_augment=True)

    input_dim = int(data.x.size(1))
    num_classes = int(data.y.max().item()) + 1
    class_weights = _make_class_weights(data.y, num_classes, device)

    model = GETRANSPP(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=num_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    if loss_type.lower() == "ce":
        loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    else:
        loss_fn = nn.NLLLoss(weight=class_weights)  # if GETRANSPP returns log-probs

    scaler = torch.amp.GradScaler('cuda', enabled=torch.cuda.is_available())

    try:
        nbs = [int(x) if x.strip() != "-1" else -1 for x in num_neighbors.split(",")]
    except Exception:
        nbs = [10, 5]

    train_loader = NeighborLoader(
        data,
        input_nodes=None,
        num_neighbors=nbs,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        persistent_workers=False
    )

    start_epoch = load_ckpt_if_any(CHECKPOINT_PATH, model, opt, scaler, device)

    os.makedirs(os.path.dirname(metrics_csv), exist_ok=True)
    write_header = not os.path.exists(metrics_csv)

    print(f"[INFO] Training on device={device} | nodes={data.num_nodes} edges={data.edge_index.size(1)} "
          f"| x_dim={input_dim} classes={num_classes} | batch={batch_size} neighbors={nbs} "
          f"| loss={loss_type} hidden_dim={hidden_dim}")

    for epoch in range(start_epoch, epochs):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        total_targets = 0

        for batch in train_loader:
            batch = batch.to(device)
            bsz = int(batch.batch_size)
            target_idx = torch.arange(bsz, device=device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=torch.cuda.is_available()):
                out = model(batch.x, batch.edge_index)
                out_t = out[target_idx]
                y_t = batch.y[target_idx]
                loss = loss_fn(out_t, y_t)

            if not torch.isfinite(loss):
                print("[WARN] Non-finite loss encountered; skipping this batch.")
                continue

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            running_loss += float(loss.item()) * bsz
            total_targets += bsz

        epoch_loss = running_loss / max(1, total_targets)
        t1 = time.perf_counter()
        print(f"[Epoch {epoch}] Loss: {epoch_loss:.6f} | Time: {t1 - t0:.3f}s")

        save_ckpt(CHECKPOINT_PATH, epoch, model, opt, scaler)

        with open(metrics_csv, "a", newline="") as f:
            w = csv.writer(f)
            if write_header:
                w.writerow(["epoch", "loss", "epoch_time_sec", "batch_size", "neighbors", "hidden_dim"])
                write_header = False
            w.writerow([epoch, float(epoch_loss), float(t1 - t0), int(batch_size), str(nbs), int(hidden_dim)])

    if model_output_path:
        torch.save(model.state_dict(), model_output_path)
        print(f"[SAVED] GETrans++ model -> {model_output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train GETrans++ (mini-batch, sanitized features)")
    parser.add_argument("--graph", required=True)
    parser.add_argument("--save", required=False)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--num-neighbors", default="10,5")
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--loss-type", choices=["nll","ce"], default="ce")
    parser.add_argument("--metrics_csv", default=os.path.normpath(os.path.join("..","data","graphs_cicids2017","metrics","getrans_train_times.csv")))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train(graph_path=args.graph,
          model_output_path=args.save,
          epochs=args.epochs,
          lr=args.lr,
          batch_size=args.batch_size,
          num_neighbors=args.num_neighbors,
          hidden_dim=args.hidden_dim,
          loss_type=args.loss_type,
          metrics_csv=args.metrics_csv,
          seed=args.seed)
