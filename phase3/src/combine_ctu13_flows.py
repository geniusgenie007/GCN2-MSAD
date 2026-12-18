# -------------------------------------------------------------------
# File:    combine_ctu13_flows.py
# Purpose:
#    • Recursively scan the CTU-13 raw folder for all CSVs
#    • Concatenate them into one master CSV
# -------------------------------------------------------------------

import os
import glob
import pandas as pd

 # -------------- Configuration --------------
DATA_DIR     = os.path.join('..', 'data', 'ctu13', 'raw')
OUTPUT_CSV   = os.path.join('..', 'data', 'flows', 'ctu13_combined_cleaned.csv')
FILE_PATTERN = '*.csv'

# -------------- Main Function --------------
def main():
    # 1) Find all CSVs under the CTU-13 raw folder
    search_pattern = os.path.join(DATA_DIR, FILE_PATTERN)
    files = glob.glob(search_pattern, recursive=True)
    print(f"[INFO] Found {len(files)} CTU-13 CSV files to combine…")

    if not files:
        print(f"[ERROR] No files matched pattern: {search_pattern}")
        return

    # 2) Read and concat
    dfs = []
    for fpath in files:
        try:
            df = pd.read_csv(fpath, low_memory=False)
            dfs.append(df)
        except Exception as e:
            print(f"[WARN] Skipping {os.path.basename(fpath)}: {e}")
    if not dfs:
        print("[ERROR] No valid dataframes were read.")
        return

    full = pd.concat(dfs, ignore_index=True)
    print(f"[INFO] Combined shape: {full.shape[0]:,} rows x {full.shape[1]} cols")

    # 3) Write combined CSV
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    full.to_csv(OUTPUT_CSV, index=False)
    print(f"[INFO] Wrote combined flows -> {OUTPUT_CSV}")

if __name__ == '__main__':
    main()
