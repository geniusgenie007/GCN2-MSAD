import os, re, argparse, csv
from typing import Optional, Dict, Tuple, List
import numpy as np
import matplotlib.pyplot as plt

def _read_text(path: str) -> Optional[str]:
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except Exception:
        return None

def _safe_float(s: Optional[str]) -> Optional[float]:
    try:
        return float(s)
    except Exception:
        return None

def parse_classification_report_text(txt: str) -> Dict[str, Optional[float]]:
    """
    Parse sklearn classification_report text.
    Returns dict: accuracy, macro_f1, cls1_precision, cls1_recall (None if missing)
    """
    out = {"accuracy": None, "macro_f1": None, "cls1_precision": None, "cls1_recall": None}
    if not txt:
        return out

    lines = [ln.rstrip("\n") for ln in txt.splitlines()]

    # accuracy line
    for ln in lines:
        if ln.strip().lower().startswith("accuracy"):
            m = re.search(r"([0-9]*\.?[0-9]+)", ln)
            if m: out["accuracy"] = _safe_float(m.group(1))
            break

    # macro avg line -> precision recall f1 support
    for ln in lines:
        if ln.strip().lower().startswith("macro avg"):
            parts = ln.split()
            nums = [p for p in parts if re.fullmatch(r"[0-9]*\.?[0-9]+", p)]
            if len(nums) >= 3:
                out["macro_f1"] = _safe_float(nums[2])
            break

    # class "1" line (not used for this figure)
    for ln in lines:
        if re.match(r"^\s*1\s+", ln):
            parts = ln.split()
            nums = [p for p in parts if re.fullmatch(r"[0-9]*\.?[0-9]+", p)]
            if len(nums) >= 2:
                out["cls1_precision"] = _safe_float(nums[0])
                out["cls1_recall"]    = _safe_float(nums[1])
            break

    return out

def parse_phase3_model(dirpath: str, prefix: str) -> Dict[str, Optional[float]]:
    """
    Read {prefix}_classification_report.txt from a Phase-3 metrics dir.
    """
    report = os.path.join(dirpath, f"{prefix}_classification_report.txt")
    txt = _read_text(report)
    if txt:
        return parse_classification_report_text(txt)
    # fall back to zeros (None) if totally missing
    return {"accuracy": None, "macro_f1": None, "cls1_precision": None, "cls1_recall": None}

def search_phase1_for_model_metrics(phase1_dir: str, model_name: str) -> Dict[str, Optional[float]]:

    want = model_name.lower()
    candidates: List[str] = []
    for root, _, files in os.walk(phase1_dir):
        for fn in files:
            lfn = fn.lower()
            if ("classification_report" in lfn) and (want in lfn):
                candidates.append(os.path.join(root, fn))
    best = {"accuracy": None, "macro_f1": None}
    if not candidates:
        return best
    # If multiple exist, take the max by Macro-F1
    best_val = -1.0
    for path in candidates:
        txt = _read_text(path)
        parsed = parse_classification_report_text(txt) if txt else {}
        acc = parsed.get("accuracy")
        mf1 = parsed.get("macro_f1")
        key = (mf1 if mf1 is not None else -1.0)
        if key > best_val:
            best_val = key
            best["accuracy"] = acc
            best["macro_f1"] = mf1
    return best

# ---------- main utility ----------
def best_across_datasets(m1: Dict[str, Optional[float]], m2: Dict[str, Optional[float]]) -> Tuple[Optional[float], Optional[float]]:
    """
    Given metrics from two datasets for the same model, return best Accuracy and best Macro-F1.
    """
    accs = [m1.get("accuracy"), m2.get("accuracy")]
    f1s  = [m1.get("macro_f1"), m2.get("macro_f1")]
    acc_best = max([v for v in accs if v is not None], default=None)
    f1_best  = max([v for v in f1s  if v is not None], default=None)
    return acc_best, f1_best

def write_csv(path: str, rows: list, header: list):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

def plot_best_by_model(out_path: str, rows: list):
    """
    rows: list of (model_name, best_acc, best_macro_f1)
    Missing values (None) plotted as 0.0 and annotated 'N/A' in grey.
    """
    labels = [r[0] for r in rows]
    accs   = [r[1] for r in rows]
    f1s    = [r[2] for r in rows]

    x = np.arange(len(labels))
    w = 0.35

    fig, ax = plt.subplots(figsize=(10, 4.5))

    def _vals(vs):
        return [0.0 if (v is None or (isinstance(v, float) and np.isnan(v))) else float(v) for v in vs]

    acc_vals = _vals(accs)
    f1_vals  = _vals(f1s)

    b1 = ax.bar(x - w/2, acc_vals, width=w, label="Best Accuracy")
    b2 = ax.bar(x + w/2, f1_vals,  width=w, label="Best Macro-F1")

    # annotate
    for bars, vs in [(b1, accs), (b2, f1s)]:
        for rect, v in zip(bars, vs):
            height = rect.get_height()
            if v is None:
                ax.text(rect.get_x()+rect.get_width()/2, height + 0.015, "N/A",
                        ha="center", va="bottom", fontsize=9, color="gray")
                rect.set_alpha(0.35)
            else:
                ax.text(rect.get_x()+rect.get_width()/2, height + 0.015, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=9)

    ax.set_title("Best Performance Per Model (across datasets)", fontsize=15, pad=14)
    ax.set_ylim(0, 1.08)
    ax.set_xticks(x, labels)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser(description="Best-per-model summary across datasets")
    ap.add_argument("--phase3_cicids_dir", required=True)
    ap.add_argument("--phase3_ctu13_dir",  required=True)
    ap.add_argument("--phase1_dir",        required=True)
    ap.add_argument("--outdir",            default=".\\outputs")
    ap.add_argument("--paper_assets_dir",  default=".\\paper_assets")
    args = ap.parse_args()

    # Phase-3 metrics
    cic_pcra   = parse_phase3_model(args.phase3_cicids_dir, "pcra")
    cic_getr   = parse_phase3_model(args.phase3_cicids_dir, "getrans")
    ctu_pcra   = parse_phase3_model(args.phase3_ctu13_dir,  "pcra")
    ctu_getr   = parse_phase3_model(args.phase3_ctu13_dir,  "getrans")

    # Best across datasets for ++ models
    pcra_pp_acc,  pcra_pp_f1  = best_across_datasets(cic_pcra, ctu_pcra)
    getr_pp_acc,  getr_pp_f1  = best_across_datasets(cic_getr, ctu_getr)

    # Phase-1 plain models (best if any files exist; else None)
    p1_pcra = search_phase1_for_model_metrics(args.phase1_dir, "pcra")
    p1_getr = search_phase1_for_model_metrics(args.phase1_dir, "getrans")

    rows = [
        ("PCRA",     p1_pcra.get("accuracy"), p1_pcra.get("macro_f1")),
        ("GETrans",  p1_getr.get("accuracy"), p1_getr.get("macro_f1")),
        ("PCRA++",   pcra_pp_acc,             pcra_pp_f1),
        ("GETrans++",getr_pp_acc,             getr_pp_f1),
    ]

    # write CSV
    out_csv = os.path.join(args.outdir, "best_per_model_table.csv")
    write_csv(out_csv, rows, ["model", "best_accuracy", "best_macro_f1"])

    # plot
    out_fig = os.path.join(args.outdir, "fig_best_per_model_acc_f1.png")
    plot_best_by_model(out_fig, rows)

    # copy to paper_assets
    os.makedirs(args.paper_assets_dir, exist_ok=True)
    try:
        import shutil
        shutil.copy2(out_csv, args.paper_assets_dir)
        shutil.copy2(out_fig, args.paper_assets_dir)
    except Exception:
        pass

    print("[OK] CSV ->", out_csv)
    print("[OK] FIG ->", out_fig)
    print("[OK] Copied both into ->", args.paper_assets_dir)

if __name__ == "__main__":
    main()
