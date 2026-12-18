# ==============================================================================
# Purpose       : Evaluate predictions against held-out test triples (full triple match)
# ==============================================================================

import csv

def load_predictions(filepath):
    preds = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip() and not line.startswith("Head"):
                h, t, r, score = line.strip().split(',')[:4]
                preds.append((h, r, t))
    return preds

def load_testset(filepath):
    testset = set()
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip() and not line.startswith("Head"):
                h, r, t = line.strip().split(',')[:3]
                testset.add((h, r, t))
    return testset

def precision_at_k(predictions, ground_truth, k):
    top_k = predictions[:k]
    correct = sum(1 for h, r, t in top_k if (h, r, t) in ground_truth)
    return round(correct / k, 4)

if __name__ == "__main__":
    pred_file = "predictions_gcptranse_with_transe.csv"
    test_file = "triples_test.csv"

    predictions = load_predictions(pred_file)
    testset = load_testset(test_file)

    print(f"[INFO] Evaluating against {len(testset)} hidden test triples.\n")

    
    print("[DEBUG] Top 5 predictions (head, rel, tail):")
    for i, pred in enumerate(predictions[:5]):
        print(f"#{i+1} {pred}")

    print("\n[DEBUG] First 5 test triples:")
    for i, test in enumerate(list(testset)[:5]):
        print(f"#{i+1} {test}")

  
    match_count = 0
    for pred in predictions[:20]:
        if pred in testset:
            match_count += 1
    print(f"\n[DEBUG] Matching predictions in top 20: {match_count}\n")

    for k in [5, 10, 20]:
        score = precision_at_k(predictions, testset, k)
        print(f"[METRIC] Precision@{k}: {score}")
