import os, argparse, textwrap, pandas as pd
from PIL import Image

def is_png_ok(p):
    try:
        with Image.open(p) as im:
            w,h = im.size
            dpi = im.info.get("dpi", (0,0))
        warn = []
        if w < 1600 or h < 900:
            warn.append(f"LOW_RES {w}x{h}")
        if isinstance(dpi, tuple) and len(dpi) == 2 and (dpi[0] < 250 or dpi[1] < 250):
            warn.append(f"LOW_DPI {dpi}")
        return warn
    except Exception as e:
        return [f"READ_FAIL {e}"]

def scan_csv_for_na_zero(p):
    try:
        df = pd.read_csv(p)
    except Exception as e:
        return [f"CSV_READ_FAIL: {e}"]

    warns = []
    num = df.select_dtypes(include="number")
    if not num.empty and (num.sum(axis=1) == 0).any():
        idxs = list(df.index[(num.sum(axis=1) == 0)])
        warns.append(f"ROWS_ALL_ZERO at indices: {idxs[:10]}{'...' if len(idxs)>10 else ''}")

    # flag typical placeholder text
    s = df.astype(str).apply(lambda c: c.str.lower()).astype(str)
    if s.apply(lambda col: col.str.contains("n/a|na|missing", regex=True)).any().any():
        warns.append("HAS_NA_PLACEHOLDERS (n/a|na|missing)")
    return warns

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    args = ap.parse_args()

    root = args.root
    fig_dir  = os.path.join(root, "figures")
    tab_dir  = os.path.join(root, "tables")
    rep_path = os.path.join(root, "asset_qc_report.txt")

    lines = []
    lines.append("ASSET QUALITY CHECK\n")

    # --- figures
    lines.append("\n[FIGURES]")
    if os.path.isdir(fig_dir):
        for f in sorted(os.listdir(fig_dir)):
            if f.lower().endswith(".png"):
                p = os.path.join(fig_dir, f)
                warns = is_png_ok(p)
                tag = "OK" if not warns else "WARN: " + "; ".join(warns)
                lines.append(f"- {f} -> {tag}")
    else:
        lines.append("! figures folder missing")

    # --- tables
    lines.append("\n[TABLES]")
    if os.path.isdir(tab_dir):
        for f in sorted(os.listdir(tab_dir)):
            if f.lower().endswith(".csv"):
                p = os.path.join(tab_dir, f)
                warns = scan_csv_for_na_zero(p)
                tag = "OK" if not warns else "WARN: " + "; ".join(warns)
                lines.append(f"- {f} -> {tag}")
    else:
        lines.append("! tables folder missing")

    with open(rep_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[OK] Wrote QC report -> {rep_path}")

if __name__ == "__main__":
    main()
