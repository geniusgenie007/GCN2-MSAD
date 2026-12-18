import torch
import torch.nn as nn
import csv
import os

EMBEDDING_DIM = 100
EMBEDDING_DIR = "embeddings"
INPUT_HEADS_FILE = "cve_heads.csv"  
OUTPUT_SCORED = "predictions_gcptranse_with_transe.csv"
RELATION_NAME = "has_weakness"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Using device: {device}")

# ------------------------------------------------------------------------------
# Load entity/relation mappings and model
# ------------------------------------------------------------------------------
print("[INFO] Loading entity and relation mappings...")
entity2id_path = os.path.join(EMBEDDING_DIR, "entity2id.pt")
relation2id_path = os.path.join(EMBEDDING_DIR, "relation2id.pt")
model_path = os.path.join(EMBEDDING_DIR, "transe_model.pt")

if not os.path.exists(entity2id_path) or not os.path.exists(relation2id_path) or not os.path.exists(model_path):
    raise FileNotFoundError("Missing entity2id.pt, relation2id.pt, or transe_model.pt")

entity2id = torch.load(entity2id_path, map_location='cpu')
relation2id = torch.load(relation2id_path, map_location='cpu')

class TransE(nn.Module):
    def __init__(self, n_entities, n_relations, embedding_dim):
        super(TransE, self).__init__()
        self.ent_embed = nn.Embedding(n_entities, embedding_dim)
        self.rel_embed = nn.Embedding(n_relations, embedding_dim)

    def forward(self, h, r, t):
        h_e = self.ent_embed(h)
        r_e = self.rel_embed(r)
        t_e = self.ent_embed(t)
        return torch.norm(h_e + r_e - t_e, p=1, dim=1)

print("[INFO] Loading trained TransE model...")
model = TransE(len(entity2id), len(relation2id), EMBEDDING_DIM)
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()
print("[INFO] Model loaded successfully.")

# ------------------------------------------------------------------------------
# Collect all CWE tails
# ------------------------------------------------------------------------------
cwe_tails = [ent for ent in entity2id if str(ent).startswith("CWE-")]
if not cwe_tails:
    raise ValueError("No CWE- entities found in entity2id")

print(f"[INFO] Loaded {len(cwe_tails)} CWE candidate tails.")

# ------------------------------------------------------------------------------
# Load CVE head entities
# ------------------------------------------------------------------------------
print(f"[INFO] Reading CVE heads from {INPUT_HEADS_FILE}...")
cve_heads = []
with open(INPUT_HEADS_FILE, 'r', encoding='utf-8') as f:
    for line in f:
        head = line.strip()
        if head and head in entity2id:
            cve_heads.append(head)
        else:
            print(f"[WARN] Skipped head not found in entities: {head}")

print(f"[INFO] Total valid CVE heads: {len(cve_heads)}")

# ------------------------------------------------------------------------------
# Score all (CVE, has_weakness, CWE) pairs
# ------------------------------------------------------------------------------
print("[INFO] Scoring CVE-CWE combinations...")

r_id = torch.tensor([relation2id[RELATION_NAME]], dtype=torch.long, device=device)
scored_results = []
total = 0

for h in cve_heads:
    h_id = torch.tensor([entity2id[h]] * len(cwe_tails), dtype=torch.long, device=device)
    t_ids = torch.tensor([entity2id[t] for t in cwe_tails], dtype=torch.long, device=device)
    r_ids = r_id.expand(len(t_ids))

    with torch.no_grad():
        scores = -model(h_id, r_ids, t_ids).cpu().numpy()  # negative for ranking

    for t, score in zip(cwe_tails, scores):
        scored_results.append((h, t, RELATION_NAME, score))

    total += len(cwe_tails)
    if total % 1000 == 0:
        print(f"[INFO] Scored {total} triples...")

print(f"[INFO] Total scored triples: {total}")

# ------------------------------------------------------------------------------
# Sort and Save
# ------------------------------------------------------------------------------
print(f"[INFO] Sorting and saving top predictions...")
scored_results.sort(key=lambda x: x[3], reverse=True)

with open(OUTPUT_SCORED, 'w', encoding='utf-8', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(["Head", "Tail", "Relation", "TransEScore"])
    writer.writerows(scored_results)

print("[DONE] Final predictions written to file.")
