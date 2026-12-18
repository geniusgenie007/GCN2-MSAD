import os
import pandas as pd

# Input and output paths
input_dir = "../data/cicids2017/raw"
output_path = "../data/flows/cicids2017_combined_cleaned.csv"

# Collect all CSV files
csv_files = [f for f in os.listdir(input_dir) if f.endswith(".csv")]
print(f"[INFO] Found {len(csv_files)} CSV files to combine.")

# Read and concatenate all files
dataframes = []
for fname in csv_files:
    full_path = os.path.join(input_dir, fname)
    print(f"[INFO] Reading: {fname}")
    try:
        df = pd.read_csv(full_path, skipinitialspace=True, low_memory=False)
        dataframes.append(df)
    except Exception as e:
        print(f"[WARN] Could not read {fname}: {e}")

# Combine all into one DataFrame
combined_df = pd.concat(dataframes, ignore_index=True)
print(f"[INFO] Combined shape before cleaning: {combined_df.shape}")

# Drop rows with no Label or missing values
if 'Label' in combined_df.columns:
    combined_df = combined_df[combined_df['Label'].notna()]
    combined_df = combined_df.dropna()
else:
    print("[ERROR] 'Label' column missing. Please check input files.")
    exit(1)

print(f"[INFO] Combined shape after cleaning: {combined_df.shape}")

# Create output directory if needed
os.makedirs(os.path.dirname(output_path), exist_ok=True)

# Save
combined_df.to_csv(output_path, index=False)
print(f"[SUCCESS] Combined file saved to {output_path}")
