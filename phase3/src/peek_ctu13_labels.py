import pandas as pd

p = r"..\data\flows\ctu13_combined_cleaned.csv"
print(f"[INFO] Reading sample from: {p}")
df = pd.read_csv(p, nrows=500000)  # sample first 500k rows for speed

print("Columns:", list(df.columns))
candidates = [c for c in df.columns if "label" in c.lower()]
if not candidates:
    print("[WARN] No column containing 'label' in its name was found.")
else:
    for c in candidates:
        s = df[c].astype(str).str.strip()
        print(f"\n[Label column candidate] {c}")
        print("Top (raw):")
        print(s.value_counts(dropna=False).head(30).to_string())
        print("\nTop (lowercased):")
        print(s.str.lower().value_counts(dropna=False).head(30).to_string())
