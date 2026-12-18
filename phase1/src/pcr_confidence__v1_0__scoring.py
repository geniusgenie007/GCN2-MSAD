# ==============================================================================
# Purpose       : Apply PCRA to GC-PTransE predictions (path confidence scoring)
# ==============================================================================

import networkx as nx
import csv
import math
from collections import defaultdict

# Parameters
MAX_PATH_LEN = 3

def load_triples(filepath):
    triples = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip() and not line.startswith("Head"):
                h, r, t = line.strip().split(',')
                triples.append((h, r, t))
    return triples

def load_predictions(filepath):
    predictions = []
    with open(filepath, 'r', encoding='utf-8', newline='') as f:
        reader = csv.reader(f)
        header = next(reader, None)

        # If there is a header, try to locate columns by name; otherwise use positions.
        if header and any("head" in h.lower() for h in header):
            cols = {name.strip().lower(): i for i, name in enumerate(header)}
            # common possibilities
            h_idx = cols.get("head", 0)
            t_idx = cols.get("tail", 1)
            # score column name varies, so try a few
            s_idx = cols.get("score", cols.get("gc-ptranse score", cols.get("gcptranse score", len(header)-1)))
        else:
            # no header: assume first two are head/tail and last is score
            h_idx, t_idx, s_idx = 0, 1, -1

        for row in reader:
            if not row:
                continue
            try:
                h = row[h_idx].strip()
                t = row[t_idx].strip()
                score = float(row[s_idx])
                predictions.append((h, t, score))
            except Exception:
                # skip malformed rows safely
                continue

    return predictions
def extract_paths(G, h, t):
    try:
        return list(nx.all_simple_paths(G, source=h, target=t, cutoff=MAX_PATH_LEN))
    except:
        return []

def path_diversity(paths):
    unique_nodes = set()
    for p in paths:
        unique_nodes.update(p)
    return len(unique_nodes)

def average_path_length(paths):
    if not paths:
        return 0
    total = sum(len(p) for p in paths)
    return total / len(paths)

def compute_pcra_score(paths):
    if not paths:
        return 0.0
    diversity = path_diversity(paths)
    avg_len = average_path_length(paths)
    count = len(paths)
    score = (count * diversity) / (avg_len + 1e-5)
    return round(score, 4)

def apply_pcra(G, predictions):
    results = []
    for h, t, g_score in predictions:
        paths = extract_paths(G, h, t)
        p_score = compute_pcra_score(paths)
        results.append((h, t, g_score, p_score))
    return results

if __name__ == "__main__":
    G = nx.Graph()
    triples = load_triples("triples.csv")
    for h, r, t in triples:
        G.add_edge(h, t, relation=r)

    predictions = load_predictions("predictions_gcptranse.csv")
    results = apply_pcra(G, predictions)

    with open("predictions_gcptranse_with_pcra.csv", "w", encoding="utf-8", newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Head", "Tail", "GC-PTransE Score", "PCRA Confidence"])
        for row in results:
            writer.writerow(row)

    print(f"[INFO] PCRA scores written to predictions_gcptranse_with_pcra.csv")
