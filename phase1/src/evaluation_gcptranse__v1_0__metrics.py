# ==============================================================================
# Purpose       : Evaluate GC-PTransE + PCRA predictions (Precision@K)
# Created On    : 2025-06-27
# ==============================================================================

import csv

def load_predictions(filepath):
    predictions = []
    with open(filepath, 'r', encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            h = row["Head"].strip()
            t = row["Tail"].strip()
            score = float(row["PCRA Confidence"])
            predictions.append((h, t, score))
    return predictions

def load_ground_truth(filepath):
    truth = set()
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip() and not line.startswith("Head"):
                h, r, t = line.strip().split(',')
                truth.add((h, t))
    return truth

def precision_at_k(predictions, ground_truth, k):
    top_k = predictions[:k]
    correct = sum(1 for h, t, _ in top_k if (h, t) in ground_truth)
    return round(correct / k, 4)

if __name__ == "__main__":
    pred_file = "predictions_gcptranse_with_pcra.csv"
    gt_file = "triples.csv"

    predictions = load_predictions(pred_file)
    ground_truth = load_ground_truth(gt_file)

    k_values = [5, 10, 20]
    for k in k_values:
        p_at_k = precision_at_k(predictions, ground_truth, k)
        print(f"[METRIC] Precision@{k}: {p_at_k}")
