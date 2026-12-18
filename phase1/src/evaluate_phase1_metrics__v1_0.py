# ------------------------------------------------
# PURPOSE: Evaluate APT detection results using classification and ranking metrics
# ------------------------------------------------

import pandas as pd
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

# ------------------------------------------------
# CONFIGURATION
# ------------------------------------------------
PREDICTIONS_FILE = "predictions_gcptranse_with_transe.csv"
OUTPUT_FILE = "apt_classification_metrics_reproduced.csv"
TOP_K = 10  # For Hits@10 threshold

# List of CWE codes relevant to APTs
APT_RELEVANT_CWES = {
    'CWE-22', 'CWE-78', 'CWE-89', 'CWE-119', 'CWE-120', 'CWE-125', 'CWE-134',
    'CWE-190', 'CWE-200', 'CWE-264', 'CWE-269', 'CWE-276', 'CWE-287', 'CWE-306',
    'CWE-311', 'CWE-319', 'CWE-352', 'CWE-362', 'CWE-384', 'CWE-416', 'CWE-434',
    'CWE-502', 'CWE-611', 'CWE-732', 'CWE-787', 'CWE-798', 'CWE-822', 'CWE-862',
    'CWE-863', 'CWE-918'
}

# ------------------------------------------------
# STEP 1: Load Predictions
# ------------------------------------------------
print("[INFO] Loading predictions from file:", PREDICTIONS_FILE)
df = pd.read_csv(PREDICTIONS_FILE)

# Normalize column names
df.columns = [col.strip().lower() for col in df.columns]

# ------------------------------------------------
# STEP 2: Mark APT-relevant CWEs
# ------------------------------------------------
print("[INFO] Identifying APT-relevant CWE matches...")
df['is_apt_cwe'] = df['tail'].apply(lambda cwe: 1 if cwe in APT_RELEVANT_CWES else 0)

# ------------------------------------------------
# STEP 3: Classification Metrics (Binary Labels)
# ------------------------------------------------
# Use top 10% scoring triples as predicted positives
print("[INFO] Computing classification metrics...")
scores = df['transescore'].values  # Higher scores indicate stronger predictions
threshold = np.percentile(scores, 90)  # top 10% cutoff
predicted_labels = (scores >= threshold).astype(int)
true_labels = df['is_apt_cwe'].values

# Compute metrics
accuracy = accuracy_score(true_labels, predicted_labels)
precision = precision_score(true_labels, predicted_labels, zero_division=0)
recall = recall_score(true_labels, predicted_labels, zero_division=0)
f1 = f1_score(true_labels, predicted_labels, zero_division=0)

# ------------------------------------------------
# STEP 4: Ranking Metrics (Mean Rank and Hits@10)
# ------------------------------------------------
print("[INFO] Computing ranking metrics (Mean Rank and Hits@10)...")
hits = []
ranks = []

for cve_id, group in df.groupby('head'):
    group_sorted = group.sort_values('transescore', ascending=False).reset_index(drop=True)
    apt_indices = group_sorted[group_sorted['tail'].isin(APT_RELEVANT_CWES)].index.tolist()

    if apt_indices:
        ranks.extend([i + 1 for i in apt_indices])  # 1-based rank
        hits.append(1 if min(apt_indices) < TOP_K else 0)
    else:
        hits.append(0)

mean_rank = np.mean(ranks) if ranks else -1
hits_at_10 = np.mean(hits)

# ------------------------------------------------
# STEP 5: Output Summary
# ------------------------------------------------
print("\n[RESULTS] APT Detection Evaluation Summary")
print("-------------------------------------------")
print(f"Accuracy    : {accuracy:.4f}")
print(f"Precision   : {precision:.4f}")
print(f"Recall      : {recall:.4f}")
print(f"F1 Score    : {f1:.4f}")
print(f"Mean Rank   : {mean_rank:.2f}")
print(f"Hits@{TOP_K}     : {hits_at_10:.2%}")
print("-------------------------------------------")

# Save to CSV
results_df = pd.DataFrame([{
    'Accuracy': accuracy,
    'Precision': precision,
    'Recall': recall,
    'F1 Score': f1,
    'Mean Rank': mean_rank,
    f'Hits@{TOP_K}': hits_at_10
}])
results_df.to_csv(OUTPUT_FILE, index=False)
print(f"[DONE] Results saved to {OUTPUT_FILE}")
