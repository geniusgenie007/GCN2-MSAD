import networkx as nx
import csv
import random
import math
from collections import defaultdict

# Parameters
PATH_LENGTH = 3
NUM_PATHS = 10
TOP_K = 10

def load_triples(path):
    triples = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            h, r, t = line.strip().split(',')
            triples.append((h, r, t))
    return triples

def build_graph(triples):
    G = nx.DiGraph()
    for h, r, t in triples:
        G.add_edge(h, t, relation=r)
    return G

def extract_paths(G, head, tail, length=PATH_LENGTH, num_paths=NUM_PATHS):
    paths = []
    try:
        all_paths = nx.all_simple_paths(G, source=head, target=tail, cutoff=length)
        for i, path in enumerate(all_paths):
            if i >= num_paths:
                break
            paths.append(path)
    except:
        pass
    return paths

def score_path(path):
    if len(path) < 2:
        return 0
    return 1 / (len(path) - 1)  # Shorter paths preferred

def gcptranse_score(G, h, t):
    paths = extract_paths(G, h, t)
    if not paths:
        return 0.0
    total = sum(score_path(p) for p in paths)
    return round(total / len(paths), 4)

def run_inference(graph, test_pairs):
    scored = []
    for (h, t) in test_pairs:
        score = gcptranse_score(graph, h, t)
        scored.append((h, t, score))
    scored.sort(key=lambda x: x[2], reverse=True)
    return scored[:TOP_K]

def generate_test_pairs(G, num=100):
    nodes = list(G.nodes())
    pairs = set()
    while len(pairs) < num:
        h, t = random.sample(nodes, 2)
        if not G.has_edge(h, t):
            pairs.add((h, t))
    return list(pairs)

if __name__ == "__main__":
    # Load KG
    triple_path = "triples_train.csv"
    triples = load_triples(triple_path)
    G = build_graph(triples)
    print(f"[INFO] Graph loaded: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    # Generate test pairs
    test_pairs = generate_test_pairs(G, num=200)

    # Inference
    predictions = run_inference(G, test_pairs)

    # Output
    with open("predictions_gcptranse.csv", "w", encoding="utf-8", newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Head", "Tail", "GC-PTransE Score"])
        for row in predictions:
            writer.writerow(row)

    print(f"[INFO] Top {len(predictions)} predictions written to predictions_gcptranse.csv")
