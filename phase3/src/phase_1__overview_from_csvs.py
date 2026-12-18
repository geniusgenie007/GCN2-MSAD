# ============================================================
# Phase-1 | Overview from CSVs
# - Reads:
#     phase1_dir/apt_classification_metrics.csv
#     phase1_dir/phase1_dataset_baselines.csv
# - Writes to outdir:
#     phase1_summary_table.csv
#     fig_phase1_overview.png
# ============================================================

import os, argparse, math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def _find_col(cols, *keys):
    cols_lower = [c.lower().strip() for c in cols]
    for k in keys:
        for i, c in enumerate(cols_lower):
            if k in c:
                return i
    return None

def load_apt_overall(p1_dir):
    """Return dict with accuracy, precision, recall, f1 (or None)."""
    path = os.path.join(p1_dir, "apt_classification_metrics.csv")
    out = {"accuracy": None, "precision": None, "recall": None, "f1": None}
    if not os.path.exists(path):
        print(f"[WARN] missing: {path}")
        return out

    df = pd.read_csv(path)
    # try to pick columns flexibly
    ci_acc  = _find_col(df.columns, "acc")
    ci_prec = _find_col(df.columns, "prec")
    ci_rec  = _find_col(df.columns, "recall")
    ci_f1   = _find_col(df.columns, "f1")

    # take first row if present
    if len(df) > 0:
        r0 = df.iloc[0]
        out["accuracy"]  = float(r0.iloc[ci_acc])  if ci_acc  is not None else None
        out["precision"] = float(r0.iloc[ci_prec]) if ci_prec is not None else None
        out["recall"]    = float(r0.iloc[ci_rec])  if ci_rec  is not None else None
        out["f1"]        = float(r0.iloc[ci_f1])   if ci_f1   is not None else None
    return out

def load_dataset_baselines(p1_dir):
    """
    Return DataFrame with columns: dataset, accuracy, macro_f1
    Missing file -> empty DF.
    """
    path = os.path.join(p1_dir, "phase1_dataset_baselines.csv")
    if not os.path.exists(path):
        print(f"[WARN] missing: {path}")
        return pd.DataFrame(columns=["dataset","accuracy","macro_f1"])

    df = pd.read_csv(path)
    # map columns flexibly
    ds_i  = _find_col(df.columns, "dataset")
    acc_i = _find_col(df.columns, "acc")
    f1_i  = _find_col(df.columns, "macro_f1", "macro f1", "macro-f1", "f1")

    if ds_i is None or acc_i is None or f1_i is None:
        print(f"[WARN] columns not recognized in {path}; found: {list(df.columns)}")
        return pd.DataFrame(columns=["dataset","accuracy","macro_f1"])

    out = pd.DataFrame({
        "dataset":  df.iloc[:, ds_i].astype(str),
        "accuracy": pd.to_numeric(df.iloc[:, acc_i], errors="coerce"),
        "macro_f1": pd.to_numeric(df.iloc[:, f1_i], errors="coerce"),
    })
    return out

def safe(v): 
    return 0.0 if (v is None or (isinstance(v,float) and (math.isnan(v)))) else float(v)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase1_dir", required=True)
    ap.add_argument("--outdir", default="./final_paper_assets")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # --- load
    apt = load_apt_overall(args.phase1_dir)
    ds  = load_dataset_baselines(args.phase1_dir)

    # --- summary CSV
    # one “APT overall” row + every dataset baseline row
    rows = []
    rows.append(["APT_overall","accuracy",safe(apt["accuracy"])])
    rows.append(["APT_overall","precision",safe(apt["precision"])])
    rows.append(["APT_overall","recall",safe(apt["recall"])])
    rows.append(["APT_overall","f1",safe(apt["f1"])])
    for _, r in ds.iterrows():
        rows.append([r["dataset"], "accuracy", safe(r["accuracy"])])
        rows.append([r["dataset"], "macro_f1", safe(r["macro_f1"])])

    csv_out = os.path.join(args.outdir, "phase1_summary_table.csv")
    pd.DataFrame(rows, columns=["section_or_dataset","metric","value"]).to_csv(csv_out, index=False)
    print(f"[OK] {csv_out}")

    # --- figure (two panels)
    fig, axes = plt.subplots(1, 2, figsize=(16,6))
    ax1, ax2 = axes

    # panel 1: APT overall
    m_names = ["Accuracy","Precision","Recall","F1"]
    m_vals  = [safe(apt["accuracy"]), safe(apt["precision"]), safe(apt["recall"]), safe(apt["f1"])]
    b = ax1.bar(m_names, m_vals)
    for r, v in zip(b, m_vals):
        ax1.text(r.get_x()+r.get_width()/2, v+0.015, f"{v:.2f}", ha="center", va="bottom")
    ax1.set_ylim(0,1.05)
    ax1.set_title("Phase-1 APT Detection (overall)")

    # panel 2: dataset baselines
    if len(ds) == 0:
        ax2.text(0.5, 0.5, "No dataset baselines in CSV", ha="center", va="center", fontsize=11, transform=ax2.transAxes)
        ax2.set_axis_off()
    else:
        labels = list(ds["dataset"])
        accs   = [safe(v) for v in ds["accuracy"]]
        f1s    = [safe(v) for v in ds["macro_f1"]]
        x = np.arange(len(labels)); w=0.35
        b1 = ax2.bar(x - w/2, accs, width=w, label="Accuracy")
        b2 = ax2.bar(x + w/2, f1s,  width=w, label="Macro-F1")
        for r, v in zip(b1, accs):
            ax2.text(r.get_x()+r.get_width()/2, v+0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=10)
        for r, v in zip(b2, f1s):
            ax2.text(r.get_x()+r.get_width()/2, v+0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=10)
        ax2.set_xticks(x, labels)
        ax2.set_ylim(0,1.05)
        ax2.legend(loc="upper right")
        ax2.set_title("Phase-1 Dataset Baseline(s)")

    fig.suptitle("Phase-1 Baseline – APT & Dataset(s)", fontsize=22, y=0.98)
    fig.tight_layout(rect=[0,0,1,0.95])
    fig_out = os.path.join(args.outdir, "fig_phase1_overview.png")
    fig.savefig(fig_out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {fig_out}")

if __name__ == "__main__":
    main()
