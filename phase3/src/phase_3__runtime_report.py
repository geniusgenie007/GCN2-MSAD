import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def _read_eval_times(csv_path: str) -> pd.DataFrame | None:
    if not csv_path or not os.path.exists(csv_path):
        return None

    def _harmonize(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.columns = [str(c).strip().lower() for c in df.columns]
        # Remove unnecessary columns
        df = df.loc[:, ~df.columns.str.match(r"unnamed(:\s*\d+)?", na=False)]

        # remove rows that exactly repeat header values
        hdr = list(df.columns)
        mask_hdr_rows = df.apply(lambda r: all(str(r[c]).strip().lower() == c for c in hdr), axis=1)
        df = df[~mask_hdr_rows]

        # alias map
        aliases = {
            "dataset": ["dataset", "ds", "name"],
            "num_nodes": ["num_nodes", "nodes", "n_nodes"],
            "num_edges": ["num_edges", "edges", "n_edges"],
            "accuracy": ["accuracy", "acc", "accu"],
            "total_eval_time_sec": ["total_eval_time_sec", "eval_time_sec", "eval_seconds", "total_eval_time", "eval_time", "time_sec", "seconds"],
            "batch_size": ["batch_size", "bs", "batch"],
        }

        def pick(target: str) -> str | None:
            for a in aliases[target]:
                if a in df.columns:
                    return a
            # loose contains (e.g., "total eval time (sec)")
            for c in df.columns:
                if any(a in c for a in aliases[target]):
                    return c
            return None

        out = pd.DataFrame()

        # dataset
        ds_col = pick("dataset")
        if ds_col:
            out["dataset"] = df[ds_col].astype(str)
        else:
            # fallback: infer from parent folder
            out["dataset"] = os.path.basename(os.path.dirname(csv_path)).lower()

        # numeric extras
        for key in ["num_nodes", "num_edges", "accuracy", "total_eval_time_sec", "batch_size"]:
            col = pick(key)
            if col:
                out[key] = pd.to_numeric(df[col], errors="coerce")
            else:
                out[key] = np.nan

        # keep rows that have either timing or accuracy
        good = out[out["total_eval_time_sec"].notna() | out["accuracy"].notna()]
        return good.reset_index(drop=True)

    # try multiple parsers
    for kwargs in (
        {"sep": None, "engine": "python", "encoding": "utf-8-sig", "on_bad_lines": "skip"},
        {"sep": ",",  "engine": "python", "encoding": "utf-8-sig", "on_bad_lines": "skip"},
        {"sep": ";",  "engine": "python", "encoding": "utf-8-sig", "on_bad_lines": "skip"},
    ):
        try:
            df = pd.read_csv(csv_path, **kwargs)
            if df is not None and not df.empty:
                # if extremely wide, trim trailing columns (where the useful bits usually are)
                if df.shape[1] > 20:
                    df = df.iloc[:, -12:]
                out = _harmonize(df)
                if not out.empty:
                    return out
        except Exception:
            continue

    # last resort: empty frame with expected columns
    return pd.DataFrame(columns=["dataset", "num_nodes", "num_edges", "accuracy", "total_eval_time_sec", "batch_size"])


def _read_train_times(csv_path: str) -> pd.DataFrame | None:
    if not csv_path or not os.path.exists(csv_path):
        return None

    def _clean(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.columns = [str(c).strip() for c in df.columns]
        # drop unnamed
        df = df.loc[:, ~df.columns.str.match(r"unnamed", case=False, na=False)]
        # drop header-repeated rows
        cols_lc = [c.lower() for c in df.columns]
        mask_hdr_rows = df.apply(
            lambda r: all(str(r[c]).strip().lower() == cn for c, cn in zip(df.columns, cols_lc)),
            axis=1
        )
        df = df[~mask_hdr_rows]
        return df.reset_index(drop=True)

    for kwargs in (
        {"sep": None, "engine": "python", "encoding": "utf-8-sig", "on_bad_lines": "skip"},
        {"sep": ",",  "engine": "python", "encoding": "utf-8-sig", "on_bad_lines": "skip"},
        {"sep": ";",  "engine": "python", "encoding": "utf-8-sig", "on_bad_lines": "skip"},
    ):
        try:
            df = pd.read_csv(csv_path, **kwargs)
            if df is not None and not df.empty:
                df = _clean(df)
                if not df.empty:
                    return df
        except Exception:
            continue

    return pd.DataFrame()


def _summarize_train_df(df: pd.DataFrame | None) -> dict:
    if df is None or df.empty:
        return {"total_train_time_sec": np.nan, "epochs": np.nan, "avg_epoch_time_sec": np.nan}

    cols = [str(c).strip().lower() for c in df.columns]
    colmap = {str(c).strip().lower(): c for c in df.columns}

    def pick(cands: list[str]) -> str | None:
        for c in cands:
            if c in colmap:
                return colmap[c]
        # loose contains
        for k, v in colmap.items():
            if any(c in k for c in cands):
                return v
        return None

    total_col = pick(["total_train_time_sec", "total_time_sec", "train_total_sec", "total"])
    per_epoch_col = pick(["epoch_time_sec", "epoch_seconds", "epoch_time", "duration", "duration_sec"])
    epoch_idx_col = pick(["epoch"])

    total_sec = np.nan
    if total_col:
        s = pd.to_numeric(df[total_col], errors="coerce").dropna()
        if not s.empty:
            total_sec = float(s.iloc[-1])

    if (not np.isfinite(total_sec)) and per_epoch_col:
        s = pd.to_numeric(df[per_epoch_col], errors="coerce").dropna().sum()
        if np.isfinite(s):
            total_sec = float(s)

    epochs = np.nan
    if epoch_idx_col:
        try:
            epochs = int(pd.to_numeric(df[epoch_idx_col], errors="coerce").dropna().nunique())
        except Exception:
            epochs = np.nan
    elif per_epoch_col:
        try:
            epochs = int(pd.to_numeric(df[per_epoch_col], errors="coerce").dropna().shape[0])
        except Exception:
            epochs = np.nan

    avg_epoch = np.nan
    if np.isfinite(total_sec) and isinstance(epochs, int) and epochs > 0:
        avg_epoch = float(total_sec / epochs)

    return {
        "total_train_time_sec": total_sec if np.isfinite(total_sec) else np.nan,
        "epochs": epochs if isinstance(epochs, int) else np.nan,
        "avg_epoch_time_sec": avg_epoch if np.isfinite(avg_epoch) else np.nan,
    }

def _pick(path: str, candidates: list[str]) -> str | None:
    for name in candidates:
        p = os.path.join(path, name)
        if os.path.exists(p):
            return p
    return None


def _safe_float(v) -> float:
    try:
        f = float(v)
        return f if np.isfinite(f) else np.nan
    except Exception:
        return np.nan

def main():
    ap = argparse.ArgumentParser(description="Phase-3 runtime & throughput report")
    ap.add_argument("--cicids_dir", required=True)
    ap.add_argument("--ctu13_dir",  required=True)
    ap.add_argument("--outdir",     default=".\\outputs")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    rows = []
    for ds_name, mdir in [("CICIDS2017", args.cicids_dir), ("CTU-13", args.ctu13_dir)]:
        pcra_eval  = _pick(mdir, ["pcra_eval_times_thr095.csv", "pcra_eval_times.csv"])
        getr_eval  = _pick(mdir, ["getrans_eval_times_thr095.csv", "getrans_eval_times.csv"])
        pcra_train = _pick(mdir, ["pcra_train_times.csv"])
        getr_train = _pick(mdir, ["getrans_train_times.csv"])

        for model, eval_csv, train_csv in [
            ("PCRA++",    pcra_eval,  pcra_train),
            ("GETrans++", getr_eval,  getr_train),
        ]:
            ev_df = _read_eval_times(eval_csv) if eval_csv else None
            tr_df = _read_train_times(train_csv) if train_csv else None
            tr = _summarize_train_df(tr_df)

            if isinstance(ev_df, pd.DataFrame) and not ev_df.empty:
                last = ev_df.iloc[-1]
                num_nodes = _safe_float(last.get("num_nodes"))
                eval_sec  = _safe_float(last.get("total_eval_time_sec"))
                batch_sz  = _safe_float(last.get("batch_size"))
                acc_val   = _safe_float(last.get("accuracy"))

                throughput = np.nan
                if np.isfinite(num_nodes) and np.isfinite(eval_sec) and eval_sec > 0:
                    throughput = num_nodes / eval_sec

                rows.append({
                    "dataset": ds_name,
                    "model": model,
                    "num_nodes": num_nodes,
                    "eval_time_sec": eval_sec,
                    "throughput_nodes_per_sec": throughput,
                    "batch_size": batch_sz,
                    "accuracy": acc_val,
                    "train_total_sec": tr.get("total_train_time_sec", np.nan),
                    "train_epochs": tr.get("epochs", np.nan),
                    "train_avg_epoch_sec": tr.get("avg_epoch_time_sec", np.nan),
                })
            else:
                rows.append({
                    "dataset": ds_name,
                    "model": model,
                    "num_nodes": np.nan,
                    "eval_time_sec": np.nan,
                    "throughput_nodes_per_sec": np.nan,
                    "batch_size": np.nan,
                    "accuracy": np.nan,
                    "train_total_sec": tr.get("total_train_time_sec", np.nan),
                    "train_epochs": tr.get("epochs", np.nan),
                    "train_avg_epoch_sec": tr.get("avg_epoch_time_sec", np.nan),
                })

    df = pd.DataFrame(rows)
    outcsv = os.path.join(args.outdir, "runtime_summary.csv")
    df.to_csv(outcsv, index=False)
    print("[OK] runtime summary ->", outcsv)

    # --------------------------- plots ---------------------------

    def _bar(ax, sub: pd.DataFrame, ycol: str, title: str, ylabel: str):
        datasets = sub["dataset"].unique().tolist()
        models   = ["PCRA++", "GETrans++"]
        xpos = np.arange(len(datasets))
        w = 0.35

        for i, m in enumerate(models):
            ys = []
            for d in datasets:
                mask = (sub["dataset"] == d) & (sub["model"] == m)
                if mask.any():
                    val = sub.loc[mask, ycol].iloc[0]
                    ys.append(_safe_float(val))
                else:
                    ys.append(np.nan)

            ax.bar(xpos + (i - 0.5) * w, ys, width=w, label=m)

            # value labels
            for x, v in zip(xpos + (i - 0.5) * w, ys):
                if np.isfinite(v):
                    ax.text(x, v + (0.02 * abs(v) if v != 0 else 0.02),
                            f"{v:.2f}", ha="center", va="bottom", fontsize=9)

        ax.set_xticks(xpos, datasets)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.legend(loc="best")
        ax.grid(axis="y", alpha=0.3)

    # Eval time (seconds, lower is better)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    _bar(ax, df, "eval_time_sec", "Evaluation Time (lower is better)", "seconds")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "fig_phase3_eval_time_by_model.png"), dpi=200)
    plt.close(fig)

    # Throughput (nodes per second, higher is better)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    _bar(ax, df, "throughput_nodes_per_sec", "Evaluation Throughput (higher is better)", "nodes / second")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "fig_phase3_throughput_by_model.png"), dpi=200)
    plt.close(fig)

    # Training totals (seconds)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    _bar(ax, df, "train_total_sec", "Training Time (total)", "seconds")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "fig_phase3_train_time_totals.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
