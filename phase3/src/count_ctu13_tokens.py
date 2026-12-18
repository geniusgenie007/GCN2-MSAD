import pandas as pd

path = r"..\data\flows\ctu13_combined_cleaned.csv"
tokens = ["botnet","neris","rbot","virut","menti","murlo","sogou","nsis"]
tokens = [t.lower() for t in tokens]

counts = {t:0 for t in tokens}
total = 0

for i, chunk in enumerate(pd.read_csv(path, chunksize=250_000)):
    s = chunk["Label"].astype(str).str.lower().values
    total += len(s)
    for t in tokens:
        counts[t] += sum(t in x for x in s)
    if (i+1) % 20 == 0:
        print(f"[CHUNK {i:04d}] scanned={total:,} | partial counts={counts}")

print(f"\n[FINAL] scanned={total:,}")
for t,c in counts.items():
    print(f"{t:>8}: {c:,}")
