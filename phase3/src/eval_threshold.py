
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

def compute_metrics(df, tau):
    # Predictions
    y_true = df["label"].astype(int).values
    scores = df["score"].astype(float).values
    y_pred = (scores >= tau).astype(int)

    TP = int(((y_pred == 1) & (y_true == 1)).sum())
    FP = int(((y_pred == 1) & (y_true == 0)).sum())
    TN = int(((y_pred == 0) & (y_true == 0)).sum())
    FN = int(((y_pred == 0) & (y_true == 1)).sum())

    prec = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    rec  = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f1   = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    # FP10k defined over number of evaluated instances (or events if provided)
    denom = len(df)
    fp10k = (FP / denom) * 10000.0 if denom > 0 else 0.0

    # Optional stats
    delay = np.nan
    if "delay_ms" in df.columns:
        # Only delays for positive detections if available
        if np.any(y_pred == 1):
            delay = float(np.nanmedian(df.loc[y_pred == 1, "delay_ms"].values))
    expansions = np.nan
    if "expansions" in df.columns:
        if np.any(y_pred == 1):
            expansions = float(np.nanmean(df.loc[y_pred == 1, "expansions"].values))

    return TP, FP, TN, FN, prec, rec, f1, fp10k, delay, expansions

def main():
    ap = argparse.ArgumentParser(description="Tau sensitivity sweep evaluator")
    ap.add_argument("--probs", required=True, help="CSV with columns: score,label[,delay_ms,expansions]")
    ap.add_argument("--dataset", required=True, help="Dataset name for the outputs")
    ap.add_argument("--tau-start", type=float, default=0.0)
    ap.add_argument("--tau-stop", type=float, default=1.0)
    ap.add_argument("--tau-step", type=float, default=0.01)
    ap.add_argument("--outdir", default=".", help="Output directory")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.probs)
    # Normalise column names
    df.columns = [c.strip().lower() for c in df.columns]
    if "score" not in df.columns or "label" not in df.columns:
        raise ValueError("Input CSV must contain at least 'score' and 'label' columns.")

    rows = []
    taus = np.arange(args.tau_start, args.tau_stop + 1e-9, args.tau_step)
    for tau in taus:
        TP, FP, TN, FN, prec, rec, f1, fp10k, delay, expansions = compute_metrics(df, tau)
        rows.append({
            "dataset": args.dataset,
            "tau": round(float(tau), 6),
            "TP": TP, "FP": FP, "TN": TN, "FN": FN,
            "precision": prec, "recall": rec, "f1": f1,
            "FP10k": fp10k, "median_delay_ms": delay, "mean_expansions": expansions
        })
    sweep = pd.DataFrame(rows)

    # Operating points
    # HP: smallest tau with precision >= 0.98
    hp = sweep[sweep["precision"] >= 0.98]
    if not hp.empty:
        hp_row = hp.sort_values("tau", ascending=True).iloc[0]
    else:
        hp_row = sweep.sort_values("precision", ascending=False).iloc[0]

    # BAL: argmax F1; if ties, pick middle tau of plateau
    f1max = sweep["f1"].max()
    bal_plateau = sweep[np.isclose(sweep["f1"], f1max)]
    bal_row = bal_plateau.iloc[len(bal_plateau)//2]

    # HR: largest tau with recall >= 0.98
    hr = sweep[sweep["recall"] >= 0.98]
    if not hr.empty:
        hr_row = hr.sort_values("tau", ascending=True).iloc[-1]
    else:
        hr_row = sweep.sort_values("recall", ascending=False).iloc[0]

    # Save sweep CSV
    sweep_path = outdir / f"{args.dataset}_tau_sweep.csv"
    sweep.to_csv(sweep_path, index=False)

    # Save operating points CSV
    ops = pd.DataFrame([
        {"dataset": args.dataset, "regime": "HP",  **hp_row.to_dict()},
        {"dataset": args.dataset, "regime": "BAL", **bal_row.to_dict()},
        {"dataset": args.dataset, "regime": "HR",  **hr_row.to_dict()},
    ])
    ops_path = outdir / f"{args.dataset}_tau_ops.csv"
    ops.to_csv(ops_path, index=False)

    # Write LaTeX table snippet
    def fmt(x, pct=False):
        if pd.isna(x):
            return ""
        if pct:
            return f"{x*100:.2f}\\%"
        if isinstance(x, (int, np.integer)):
            return f"{x}"
        if isinstance(x, (float, np.floating)):
            return f"{x:.4f}"
        return str(x)

    def row_tex(r):
        return " & ".join([
            str(args.dataset),
            r["regime"],
            f"{r['tau']:.2f}",
            fmt(r["precision"]),
            fmt(r["recall"]),
            fmt(r["f1"]),
            f"{r['FP10k']:.2f}",
            fmt(r["median_delay_ms"]) if not pd.isna(r["median_delay_ms"]) else ""
        ]) + r" \\"

    lines = []
    lines.append(r"\begin{ltablex}{\textwidth}{@{}l c c c c c c c@{}}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Dataset} & \textbf{Regime} & $\boldsymbol{\tau}$ & \textbf{Prec} & \textbf{Rec} & \textbf{F1} & \textbf{FP10k} & \textbf{Delay (ms)} \\")
    lines.append(r"\midrule")
    for _, r in ops.iterrows():
        lines.append(row_tex(r))
    lines.append(r"\bottomrule")
    lines.append(r"\end{ltablex}")
    tex_path = outdir / f"{args.dataset}_tau_ops_table.tex"
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"[OK] Wrote: {sweep_path}")
    print(f"[OK] Wrote: {ops_path}")
    print(f"[OK] Wrote: {tex_path}")
if __name__ == "__main__":
    main()
