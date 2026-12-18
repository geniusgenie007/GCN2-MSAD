import os
import re
import csv
import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple, List

import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Small helpers: filesystem I/O
# -----------------------------

def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def read_text(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return path.read_text(encoding="utf-8", errors="ignore")

# -----------------------------------
# Parsing: eval.log classification report
# -----------------------------------

ACC_RE = re.compile(r"\[EVAL\]\s*Accuracy:\s*([0-9.]+)%\s*\((\d+)/(\d+)\)")
# Lines starting with class id (0 or 1), then precision recall f1 support
ROW_RE = re.compile(
    r"^\s*([01])\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+(\d+)\s*$"
)

def parse_eval_log(log_text: str) -> Dict[str, float]:
    """
    Extract accuracy and per-class precision/recall/f1/support
    from report inside the Phase-3 eval logs.

    Returns a dict with keys:
      acc, correct, total,
      p0, r0, f10, s0,   p1, r1, f11, s1
      macro_p, macro_r, macro_f1  (if we can infer; else NaN)
    """
    out = {
        "acc": np.nan, "correct": np.nan, "total": np.nan,
        "p0": np.nan, "r0": np.nan, "f10": np.nan, "s0": np.nan,
        "p1": np.nan, "r1": np.nan, "f11": np.nan, "s1": np.nan,
        "macro_p": np.nan, "macro_r": np.nan, "macro_f1": np.nan,
    }

    # 1) Accuracy line
    m = ACC_RE.search(log_text)
    if m:
        out["acc"]     = float(m.group(1)) / 100.0
        out["correct"] = float(m.group(2))
        out["total"]   = float(m.group(3))

    got0 = got1 = False
    for line in log_text.splitlines():
        mr = ROW_RE.match(line)
        if mr:
            cls = int(mr.group(1))
            p   = float(mr.group(2))
            r   = float(mr.group(3))
            f1  = float(mr.group(4))
            sup = float(mr.group(5))
            if cls == 0:
                out["p0"], out["r0"], out["f10"], out["s0"] = p, r, f1, sup
                got0 = True
            else:
                out["p1"], out["r1"], out["f11"], out["s1"] = p, r, f1, sup
                got1 = True

    # 3) Macro average
    if got0 and got1:
        out["macro_p"]  = (out["p0"]  + out["p1"])  / 2.0
        out["macro_r"]  = (out["r0"]  + out["r1"])  / 2.0
        out["macro_f1"] = (out["f10"] + out["f11"]) / 2.0

    return out

# -----------------------------------
# Phase-1 ingestion
# -----------------------------------

def try_read_phase1_metrics(phase1_dir: Path) -> Dict[str, float]:
    out = dict(phase="Phase-1 (GC-PTransE baseline)",
               acc=np.nan, macro_p=np.nan, macro_r=np.nan, macro_f1=np.nan)

    csv_a = phase1_dir / "apt_classification_metrics.csv"
    csv_b = phase1_dir / "apt_detection_summary_phase1.csv"

    if csv_a.exists():
        # Expecting a small table with columns like:
        #   class,precision,recall,f1,support  OR summary rows with 'macro avg'
        import pandas as pd
        df = pd.read_csv(csv_a)
        # Try common patterns
        row = None
        # Case 1: there is a 'macro avg' row
        for col in df.columns:
            if str(col).lower() == "class":
                m = df[df[col].astype(str).str.lower().str.contains("macro")]
                if len(m) > 0:
                    row = m.iloc[0]
                break
        # Case 2: columns named directly 'macro_p' etc.
        if row is None:
            # Try to find columns named like 'macro_precision'
            cand_p = [c for c in df.columns if "macro" in c.lower() and "prec" in c.lower()]
            cand_r = [c for c in df.columns if "macro" in c.lower() and "rec"  in c.lower()]
            cand_f = [c for c in df.columns if "macro" in c.lower() and "f1"   in c.lower()]
            if cand_p and cand_r and cand_f:
                out["macro_p"]  = float(df[cand_p[0]].iloc[0])
                out["macro_r"]  = float(df[cand_r[0]].iloc[0])
                out["macro_f1"] = float(df[cand_f[0]].iloc[0])
        else:
            # macro row likely has columns named 'precision','recall','f1-score'
            for ksrc, kdst in [("precision","macro_p"), ("recall","macro_r"), ("f1","macro_f1"), ("f1-score","macro_f1")]:
                if ksrc in row.index:
                    out[kdst] = float(row[ksrc])

        # Accuracy if available
        for c in df.columns:
            if "accuracy" in c.lower():
                try:
                    out["acc"] = float(df[c].iloc[0])
                except Exception:
                    pass

    elif csv_b.exists():
        import pandas as pd
        df = pd.read_csv(csv_b)
        for name, key in [("macro_precision","macro_p"), ("macro_recall","macro_r"), ("macro_f1","macro_f1"), ("accuracy","acc")]:
            candidates = [c for c in df.columns if name in c.lower()]
            if candidates:
                try:
                    out[key] = float(df[candidates[0]].iloc[0])
                except Exception:
                    pass
    else:
        print(f"[WARN] Phase-1 CSVs not found in {phase1_dir}. Skipping baseline merge.")

    return out

# -----------------------------
# Plotting utilities
# -----------------------------

def _bars(ax, labels: List[str], groups: Dict[str, List[float]], title: str, ylim: Tuple[float,float]=(0,1)):
    x = np.arange(len(labels))
    n = len(groups)
    width = 0.8 / max(n,1)

    for i, (name, vals) in enumerate(groups.items()):
        ax.bar(x + i*width, vals, width=width, label=name)
        for xi, v in zip(x + i*width, vals):
            ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=8, rotation=0)
    ax.set_xticks(x + (n-1)*width/2)
    ax.set_xticklabels(labels, rotation=0)
    ax.set_ylim(*ylim)
    ax.set_title(title)
    ax.legend(loc="best")
    ax.grid(axis="y", alpha=0.2)

# -----------------------------
# Main aggregation
# -----------------------------

def collect_phase3_metrics(cicids_metrics_dir: Path,
                           ctu13_metrics_dir: Path) -> List[Dict[str, object]]:
    """
    PCRA++ and GETrans++ eval metrics for CICIDS2017 + CTU-13.
    """
    rows = []

    # Helper to process one combo
    def _one(dataset_name: str, model_name: str, log_name: str):
        p = (cicids_metrics_dir if dataset_name == "CICIDS2017" else ctu13_metrics_dir) / log_name
        try:
            txt = read_text(p)
        except FileNotFoundError:
            print(f"[WARN] Missing eval log for {dataset_name}/{model_name}: {p}")
            return
        met = parse_eval_log(txt)
        rows.append({
            "phase": "Phase-3 (ours)",
            "dataset": dataset_name,
            "model": model_name,
            "accuracy": met["acc"],
            "macro_precision": met["macro_p"],
            "macro_recall": met["macro_r"],
            "macro_f1": met["macro_f1"],
            "class1_precision": met["p1"],
            "class1_recall": met["r1"],
            "class1_f1": met["f11"],
            "support1": met["s1"],
            "support0": met["s0"],
            "correct": met["correct"],
            "total": met["total"],
        })

    # CICIDS2017
    _one("CICIDS2017", "PCRA++",    "pcra_eval.log")
    _one("CICIDS2017", "GETrans++", "getrans_eval.log")

    # CTU-13
    _one("CTU-13", "PCRA++",    "pcra_eval.log")
    _one("CTU-13", "GETrans++", "getrans_eval.log")

    return rows

def main():
    ap = argparse.ArgumentParser(
        description="Phase-3: build result tables & figures; compare with Phase-1 baseline."
    )
    ap.add_argument("--phase3_cicids_dir", default=r"..\data\graphs_cicids2017\metrics")
    ap.add_argument("--phase3_ctu13_dir",  default=r"..\data\graphs_ctu13\metrics")
    ap.add_argument("--phase1_dir",        default=None)
    ap.add_argument("--outdir",            default=r".\outputs")
    args = ap.parse_args()

    cicids_dir = Path(args.phase3_cicids_dir)
    ctu13_dir  = Path(args.phase3_ctu13_dir)
    outdir     = Path(args.outdir)
    ensure_dir(outdir)

    # 1) Collect Phase-3 metrics (CICIDS + CTU-13; PCRA++ + GETrans++)
    phase3_rows = collect_phase3_metrics(cicids_dir, ctu13_dir)

    # 2) Emit a clean Phase-3 summary CSV
    phase3_csv = outdir / "phase3_summary_table.csv"
    with phase3_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "phase","dataset","model","accuracy",
            "macro_precision","macro_recall","macro_f1",
            "class1_precision","class1_recall","class1_f1",
            "support1","support0","correct","total"
        ])
        for r in phase3_rows:
            w.writerow([
                r["phase"], r["dataset"], r["model"], f"{r['accuracy']:.6f}" if not np.isnan(r["accuracy"]) else "",
                f"{r['macro_precision']:.6f}" if not np.isnan(r["macro_precision"]) else "",
                f"{r['macro_recall']:.6f}" if not np.isnan(r["macro_recall"]) else "",
                f"{r['macro_f1']:.6f}" if not np.isnan(r["macro_f1"]) else "",
                f"{r['class1_precision']:.6f}" if not np.isnan(r["class1_precision"]) else "",
                f"{r['class1_recall']:.6f}" if not np.isnan(r["class1_recall"]) else "",
                f"{r['class1_f1']:.6f}" if not np.isnan(r["class1_f1"]) else "",
                int(r["support1"]) if not np.isnan(r["support1"]) else "",
                int(r["support0"]) if not np.isnan(r["support0"]) else "",
                int(r["correct"])  if not np.isnan(r["correct"])  else "",
                int(r["total"])    if not np.isnan(r["total"])    else "",
            ])
    print(f"[OK] Phase-3 summary -> {phase3_csv}")

    # 3) Optional: bring in Phase-1 baseline
    merged_rows = list(phase3_rows)  # start with phase-3
    if args.phase1_dir:
        phase1_dir = Path(args.phase1_dir)
        base = try_read_phase1_metrics(phase1_dir)
        # Attach the baseline as two dataset rows so it appears in plots;
        # If Phase-1 is dataset-agnostic, reuse the same baseline for both.
        for ds in ["CICIDS2017", "CTU-13"]:
            merged_rows.append({
                "phase": base["phase"],
                "dataset": ds,
                "model": "GC-PTransE (baseline)",
                "accuracy": base["acc"],
                "macro_precision": base["macro_p"],
                "macro_recall": base["macro_r"],
                "macro_f1": base["macro_f1"],
                "class1_precision": np.nan,
                "class1_recall": np.nan,
                "class1_f1": np.nan,
                "support1": np.nan, "support0": np.nan,
                "correct": np.nan, "total": np.nan,
            })

    # 4) Emit merged Phase-1 vs Phase-3 CSV
    merged_csv = outdir / "phase3_vs_phase1_summary.csv"
    with merged_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "phase","dataset","model","accuracy","macro_precision","macro_recall","macro_f1",
            "class1_precision","class1_recall","class1_f1"
        ])
        for r in merged_rows:
            w.writerow([
                r["phase"], r["dataset"], r["model"],
                f"{r['accuracy']:.6f}" if not np.isnan(r["accuracy"]) else "",
                f"{r['macro_precision']:.6f}" if not np.isnan(r["macro_precision"]) else "",
                f"{r['macro_recall']:.6f}" if not np.isnan(r["macro_recall"]) else "",
                f"{r['macro_f1']:.6f}" if not np.isnan(r["macro_f1"]) else "",
                f"{r['class1_precision']:.6f}" if not np.isnan(r["class1_precision"]) else "",
                f"{r['class1_recall']:.6f}" if not np.isnan(r["class1_recall"]) else "",
                f"{r['class1_f1']:.6f}" if not np.isnan(r["class1_f1"]) else "",
            ])
    print(f"[OK] Phase-1 vs Phase-3 merged -> {merged_csv}")

    # 5) Figures: Phase-3 per dataset (PCRA++ vs GETrans++)
    def fig_for_dataset(ds_name: str, fname: str):
        subset = [r for r in phase3_rows if r["dataset"] == ds_name]
        if not subset:
            print(f"[WARN] no Phase-3 rows for {ds_name}; skip figure.")
            return
        # metrics
        labels = ["Accuracy", "Macro-F1", "Cls1-Prec", "Cls1-Recall"]
        groups = {}
        for r in subset:
            groups[r["model"]] = [
                float(r["accuracy"]) if not np.isnan(r["accuracy"]) else 0.0,
                float(r["macro_f1"]) if not np.isnan(r["macro_f1"]) else 0.0,
                float(r["class1_precision"]) if not np.isnan(r["class1_precision"]) else 0.0,
                float(r["class1_recall"]) if not np.isnan(r["class1_recall"]) else 0.0,
            ]
        fig, ax = plt.subplots(figsize=(8,4))
        _bars(ax, labels, groups, title=f"{ds_name} – Phase-3 Models", ylim=(0,1))
        fig.tight_layout()
        figpath = outdir / fname
        fig.savefig(figpath, dpi=160)
        plt.close(fig)
        print(f"[OK] Figure -> {figpath}")

    fig_for_dataset("CICIDS2017", "fig_cicids2017_phase3_bars.png")
    fig_for_dataset("CTU-13",     "fig_ctu13_phase3_bars.png")

    # 6) Figure: Phase-1 vs Phase-3 (per dataset, grouped)
    for ds_name in ["CICIDS2017", "CTU-13"]:
        sub = [r for r in merged_rows if r["dataset"] == ds_name]
        labels = ["Accuracy", "Macro-F1"]
        groups = {}
        for r in sub:
            name = f"{r['phase']} – {r['model']}"
            groups[name] = [
                float(r["accuracy"]) if not np.isnan(r["accuracy"]) else 0.0,
                float(r["macro_f1"]) if not np.isnan(r["macro_f1"]) else 0.0,
            ]
        if groups:
            fig, ax = plt.subplots(figsize=(10,4))
            _bars(ax, labels, groups, title=f"{ds_name}: Phase-1 vs Phase-3", ylim=(0,1))
            fig.tight_layout()
            figpath = outdir / f"fig_{ds_name.lower().replace('-','-').replace(' ','_')}_phase1_vs_phase3.png"
            fig.savefig(figpath, dpi=160)
            plt.close(fig)
            print(f"[OK] Figure -> {figpath}")

    print("\nAll done.")
    print(f"  - {phase3_csv}")
    print(f"  - {merged_csv}")
    print(f"  - see PNGs in: {outdir}")

if __name__ == "__main__":
    main()
