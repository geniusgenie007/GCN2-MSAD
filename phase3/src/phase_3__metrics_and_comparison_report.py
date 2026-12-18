import os
import re
import csv
import argparse
import math
from typing import Dict, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt


# --------------------------- helpers ---------------------------

def _read_text(path: str) -> Optional[str]:
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except Exception:
        return None


def _safe_float(x: Optional[str]) -> Optional[float]:
    try:
        return float(x)
    except Exception:
        return None


def parse_classification_report_text(txt: str) -> Dict[str, Optional[float]]:
    """
    Robust parser for scikit-learn's classification_report text.
    Returns a dict with keys:
      accuracy, macro_f1, cls1_precision, cls1_recall
    Missing values are returned as None (never 0.0).
    """
    out = {
        "accuracy": None,
        "macro_f1": None,
        "cls1_precision": None,
        "cls1_recall": None,
    }
    if not txt:
        return out

    # Normalize whitespace for easier regex
    lines = [ln.rstrip("\n") for ln in txt.splitlines()]

    # 1) Accuracy row looks like:
    #    'accuracy                           0.98   2829385'
    for ln in lines:
        if ln.strip().lower().startswith("accuracy"):
            # grab the first float on that line
            m = re.search(r"([0-9]*\.?[0-9]+)", ln)
            if m:
                out["accuracy"] = _safe_float(m.group(1))
            break

    # 2) Macro avg row looks like:
    #    'macro avg       0.97      0.98      0.97   2829385'
    for ln in lines:
        if ln.strip().lower().startswith("macro avg"):
            # capture precision recall f1 support as floats
            # flexible split by whitespace
            parts = ln.split()
            # last 4 numeric tokens expected are: precision, recall, f1, support
            nums = [p for p in parts if re.fullmatch(r"[0-9]*\.?[0-9]+", p)]
            if len(nums) >= 3:
                out["macro_f1"] = _safe_float(nums[2])
            break

    # 3) Class "1" row looks like:
    #    '1       0.94      0.98      0.96    554517'
    for ln in lines:
        # line that starts with '1' as a class label
        if re.match(r"^\s*1\s+", ln):
            parts = ln.split()
            nums = [p for p in parts if re.fullmatch(r"[0-9]*\.?[0-9]+", p)]
            # precision, recall, f1, support 
            if len(nums) >= 2:
                out["cls1_precision"] = _safe_float(nums[0])
                out["cls1_recall"]    = _safe_float(nums[1])
            break

    return out


def parse_metrics_from_eval_log(txt: str) -> Dict[str, Optional[float]]:
    """
    Fallback parser for the eval log.
    """
    out = {"accuracy": None, "macro_f1": None, "cls1_precision": None, "cls1_recall": None}
    if not txt:
        return out

    accs = re.findall(r"Accuracy:\s*([0-9.]+)\s*%", txt)
    if accs:
        out["accuracy"] = float(accs[-1]) / 100.0
    return out



def load_phase3_one_model(metric_dir: str,
                          model_prefix: str) -> Dict[str, Optional[float]]:
    """
    Reads metrics for one Phase-3 model (PCRA++ or GETrans++) from metric_dir.
    - Looks for '{prefix}_classification_report.txt'
    - Falls back to '{prefix}_eval.log'
    """
    # expected report/log file names used in evaluation scripts
    report = os.path.join(metric_dir, f"{model_prefix}_classification_report.txt")
    elog   = os.path.join(metric_dir, f"{model_prefix}_eval.log")

    # Accept the alternative names used when tee'ing output:
    if not os.path.exists(report):
        # e.g., "pcra_classification_report.txt" / "getrans_classification_report.txt"
        pass  
    if not os.path.exists(elog):
        alt = os.path.join(metric_dir, f"{model_prefix}_eval.log")
        if os.path.exists(alt):
            elog = alt

    rep_txt = _read_text(report)
    rep = parse_classification_report_text(rep_txt) if rep_txt else {}

    # Fallback to eval log for accuracy
    if not rep or rep.get("accuracy") is None:
        log_txt = _read_text(elog)
        if log_txt:
            rep_fb = parse_metrics_from_eval_log(log_txt)
            # only fills missing fields
            for k, v in rep_fb.items():
                if rep.get(k) is None:
                    rep[k] = v

    # Ensure all keys exist
    for k in ("accuracy", "macro_f1", "cls1_precision", "cls1_recall"):
        rep.setdefault(k, None)

    # Warn if nothing was found
    if all(v is None for v in rep.values()):
        print(f"[WARN] Could not parse metrics for {model_prefix} in {metric_dir}")

    return rep


def load_phase1_baseline(phase1_dir: str, dataset_name: str):
    """
    Returns {'accuracy': float|None, 'macro_f1': float|None}.
    If the dataset is not present or CSV cannot be parsed, both fields are None.
    """
    import pandas as pd
    csv_path = os.path.join(phase1_dir, "apt_detection_summary_phase1.csv")
    out = {"accuracy": None, "macro_f1": None}

    if not os.path.exists(csv_path):
        print(f"[WARN] Phase-1 CSV not found: {csv_path}")
        return out

    try:
        df = pd.read_csv(csv_path)
        df.columns = [c.strip().lower() for c in df.columns]

        # locate columns flexibly
        ds_col  = next((c for c in df.columns if "dataset" in c), None)
        acc_col = next((c for c in df.columns if "acc" in c), None)
        f1_col  = next((c for c in df.columns if ("macro" in c and "f1" in c) or c == "macro_f1"), None)

        if not all([ds_col, acc_col, f1_col]):
            print(f"[WARN] Phase-1 CSV missing required columns. Found: {df.columns.tolist()}")
            return out

        # robust dataset-name matching
        df[ds_col] = df[ds_col].astype(str).str.lower().str.replace(r"\s+|-|_", "", regex=True)
        wanted = dataset_name.lower().replace("-", "").replace("_", "").replace(" ", "")
        sub = df[df[ds_col].str.contains(wanted, na=False)]

        if len(sub) == 0:
            print(f"[INFO] No Phase-1 baseline rows for dataset '{dataset_name}'. Green bar suppressed.")
            return out

        out["accuracy"] = float(sub.iloc[0][acc_col])
        out["macro_f1"] = float(sub.iloc[0][f1_col])
        return out

    except Exception as e:
        print(f"[WARN] Phase-1 parsing failed: {e}")
        return out



def _nan_to_zero(x: Optional[float]) -> float:
    return float(x) if isinstance(x, (int, float)) and not math.isnan(float(x)) else np.nan


def write_csv(path: str, rows: list, header: list):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

def _to_plot_vals(vals):
    """
    Convert [float|None] -> ([float], any_missing_flag)
    None/NaN become 0.0 for plotting; returns a flag for annotation 'N/A'.
    """
    any_missing = False
    out = []
    for v in vals:
        if v is None:
            any_missing = True
            out.append(0.0)
        else:
            try:
                fv = float(v)
                if math.isnan(fv):
                    any_missing = True
                    out.append(0.0)
                else:
                    out.append(fv)
            except Exception:
                any_missing = True
                out.append(0.0)
    return out, any_missing

def _plot_bar_series(ax, x, vals, width, label):
    """Draw a bar series and annotate values. None/NaN are treated as 0."""
    import numpy as np
    vals = [0.0 if (v is None or (isinstance(v, float) and np.isnan(v))) else float(v) for v in vals]
    bars = ax.bar(x, vals, width=width, label=label)
    for r, v in zip(bars, vals):
        ax.text(r.get_x() + r.get_width()/2.0, v + 0.015, f"{v:.2f}",
                ha="center", va="bottom", fontsize=9)
    return bars


def plot_phase3_bars(out_path, title, pcra, getr):
    import numpy as np
    fig, ax = plt.subplots(figsize=(12, 4.4))

    metrics = ["Accuracy", "Macro-F1", "Cls1-Prec", "Cls1-Recall"]
    x = np.arange(len(metrics))
    w = 0.35

    _plot_bar_series(ax, x - w/2, [
        pcra.get("accuracy"), pcra.get("macro_f1"),
        pcra.get("cls1_precision"), pcra.get("cls1_recall")
    ], w, "PCRA++")

    _plot_bar_series(ax, x + w/2, [
        getr.get("accuracy"), getr.get("macro_f1"),
        getr.get("cls1_precision"), getr.get("cls1_recall")
    ], w, "GETrans++")

    ax.set_ylim(0, 1.08)                       # headroom for value labels near 1.00
    ax.set_xticks(x, metrics)
    ax.set_title(title, fontsize=16, pad=16)   # fix overlap
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)



def plot_phase1_vs_phase3(out_path, title, p1, p3_pcra, p3_getr):
    import numpy as np
    fig, ax = plt.subplots(figsize=(14, 4.4))

    metrics = ["Accuracy", "Macro-F1"]
    x = np.arange(len(metrics))
    w = 0.25

    _plot_bar_series(ax, x - w, [p3_pcra.get("accuracy"),  p3_pcra.get("macro_f1")], w, "Phase-3 – PCRA++")
    _plot_bar_series(ax, x,     [p3_getr.get("accuracy"),  p3_getr.get("macro_f1")], w, "Phase-3 – GETrans++")

    has_p1 = (p1.get("accuracy") is not None) and (p1.get("macro_f1") is not None)
    if has_p1:
        _plot_bar_series(ax, x + w, [p1["accuracy"], p1["macro_f1"]], w, "Phase-1 – GC-PTransE (baseline)")
    else:
        ax.text(0.5, 0.98, "No Phase-1 baseline for this dataset",
                transform=ax.transAxes, ha="center", va="top", fontsize=10)

    ax.set_ylim(0, 1.08)                       # headroom so labels/titles don’t collide
    ax.set_xticks(x, metrics)
    ax.set_title(title, fontsize=16, pad=16)   # extra padding under the title
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

def _ensure_p1_dict(d):
    return d if isinstance(d, dict) else {"accuracy": None, "macro_f1": None}

def main():
    ap = argparse.ArgumentParser(description="Phase-3: parse metrics and compare with Phase-1")
    ap.add_argument("--phase3_cicids_dir", required=True, help="..\\data\\graphs_cicids2017\\metrics")
    ap.add_argument("--phase3_ctu13_dir",  required=True, help="..\\data\\graphs_ctu13\\metrics")
    ap.add_argument("--phase1_dir",        required=True, help="..\\..\\phase_1__baseline_replication\\src")
    ap.add_argument("--outdir",            default=".\\outputs")
    args = ap.parse_args()

    # ---- Phase-3 metrics (CICIDS2017)
    cic_pcra = load_phase3_one_model(args.phase3_cicids_dir, "pcra")
    cic_getr = load_phase3_one_model(args.phase3_cicids_dir, "getrans")

    # ---- Phase-3 metrics (CTU-13)
    ctu_pcra = load_phase3_one_model(args.phase3_ctu13_dir, "pcra")
    ctu_getr = load_phase3_one_model(args.phase3_ctu13_dir, "getrans")

    # ---- Phase-1 baseline
    p1_cic = _ensure_p1_dict(load_phase1_baseline(args.phase1_dir, "CICIDS2017"))
    p1_ctu = _ensure_p1_dict(load_phase1_baseline(args.phase1_dir, "CTU-13"))


    # Write Phase-3 summary CSV
    p3_rows = [
        ["CICIDS2017", "PCRA++",    cic_pcra.get("accuracy"),  cic_pcra.get("macro_f1"),
                                   cic_pcra.get("cls1_precision"), cic_pcra.get("cls1_recall")],
        ["CICIDS2017", "GETrans++", cic_getr.get("accuracy"),  cic_getr.get("macro_f1"),
                                   cic_getr.get("cls1_precision"), cic_getr.get("cls1_recall")],
        ["CTU-13",     "PCRA++",    ctu_pcra.get("accuracy"),  ctu_pcra.get("macro_f1"),
                                   ctu_pcra.get("cls1_precision"), ctu_pcra.get("cls1_recall")],
        ["CTU-13",     "GETrans++", ctu_getr.get("accuracy"),  ctu_getr.get("macro_f1"),
                                   ctu_getr.get("cls1_precision"), ctu_getr.get("cls1_recall")],
    ]
    write_csv(
        os.path.join(args.outdir, "phase3_summary_table.csv"),
        p3_rows,
        ["dataset","model","accuracy","macro_f1","cls1_precision","cls1_recall"]
    )

    # Write Phase-1 vs Phase-3 CSV
    p13_rows = [
        ["CICIDS2017", "Phase-3 PCRA++",    cic_pcra.get("accuracy"),  cic_pcra.get("macro_f1")],
        ["CICIDS2017", "Phase-3 GETrans++", cic_getr.get("accuracy"),  cic_getr.get("macro_f1")],
        ["CICIDS2017", "Phase-1 baseline",  p1_cic.get("accuracy"),    p1_cic.get("macro_f1")],
        ["CTU-13",     "Phase-3 PCRA++",    ctu_pcra.get("accuracy"),  ctu_pcra.get("macro_f1")],
        ["CTU-13",     "Phase-3 GETrans++", ctu_getr.get("accuracy"),  ctu_getr.get("macro_f1")],
    ]

    if (p1_ctu.get("accuracy") is not None) or (p1_ctu.get("macro_f1") is not None):
        p13_rows.append(["CTU-13", "Phase-1 baseline", p1_ctu.get("accuracy"), p1_ctu.get("macro_f1")])

    write_csv(
        os.path.join(args.outdir, "phase3_vs_phase1_summary.csv"),
        p13_rows,
        ["dataset","series","accuracy","macro_f1"]
    )

    # Plots: Phase-3 only
    plot_phase3_bars(
        os.path.join(args.outdir, "fig_cicids2017_phase3_bars.png"),
        "CICIDS2017 – Phase-3 Models",
        cic_pcra, cic_getr
    )
    plot_phase3_bars(
        os.path.join(args.outdir, "fig_ctu13_phase3_bars.png"),
        "CTU-13 – Phase-3 Models",
        ctu_pcra, ctu_getr
    )

    # Plots: Phase-1 vs Phase-3
    plot_phase1_vs_phase3(
        os.path.join(args.outdir, "fig_cicids2017_phase1_vs_phase3.png"),
        "CICIDS2017: Phase-1 vs Phase-3",
        p1_cic, cic_pcra, cic_getr
    )
    plot_phase1_vs_phase3(
        os.path.join(args.outdir, "fig_ctu13_phase1_vs_phase3.png"),
        "CTU-13: Phase-1 vs Phase-3",
        p1_ctu, ctu_pcra, ctu_getr   # <- None baseline; plotting fn should hide it
    )

    print("\n[OK] Phase-3 summary  ->", os.path.join(args.outdir, "phase3_summary_table.csv"))
    print("[OK] Phase-1 vs P-3   ->", os.path.join(args.outdir, "phase3_vs_phase1_summary.csv"))
    print("[OK] Figures written in:", args.outdir)


if __name__ == "__main__":
    main()
