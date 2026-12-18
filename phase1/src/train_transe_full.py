# ==============================================================================
# File: train_transe_full.py
# Purpose: Train TransE model using all triples in the dataset
# ==============================================================================

import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import os
from tqdm import tqdm

# Paths
INPUT_FILE = "triples.csv"
EMBEDDING_DIR = "embeddings"
os.makedirs(EMBEDDING_DIR, exist_ok=True)

EMBEDDING_DIM = 100
EPOCHS = 100
LEARNING_RATE = 0.01
BATCH_SIZE = 128

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Using device: {device}")

# Load triples
print(f"[INFO] Loading triples from {INPUT_FILE}")
df = pd.read_csv(INPUT_FILE)
triples = [tuple(x) for x in df.values]

# Map entities and relations to IDs
entities = set()
relations = set()
for h, r, t in triples:
    entities.update([h, t])
    relations.add(r)

entity2id = {ent: idx for idx, ent in enumerate(sorted(entities))}
relation2id = {rel: idx for idx, rel in enumerate(sorted(relations))}

# Save mappings
torch.save(entity2id, os.path.join(EMBEDDING_DIR, "entity2id.pt"))
torch.save(relation2id, os.path.join(EMBEDDING_DIR, "relation2id.pt"))

# Convert triples to ID form
triple_ids = [(entity2id[h], relation2id[r], entity2id[t]) for h, r, t in triples]
torch.save(triple_ids, os.path.join(EMBEDDING_DIR, "all_triples.pt"))

print(f"[INFO] Total entities: {len(entity2id)}, relations: {len(relation2id)}, triples: {len(triples)}")

# TransE Model
class TransE(nn.Module):
    def __init__(self, n_entities, n_relations, embedding_dim):
        super().__init__()
        self.ent_embed = nn.Embedding(n_entities, embedding_dim)
        self.rel_embed = nn.Embedding(n_relations, embedding_dim)
        nn.init.xavier_uniform_(self.ent_embed.weight.data)
        nn.init.xavier_uniform_(self.rel_embed.weight.data)

    def forward(self, h, r, t):
        h_e = self.ent_embed(h)
        r_e = self.rel_embed(r)
        t_e = self.ent_embed(t)
        return torch.norm(h_e + r_e - t_e, p=1, dim=1)

# Initialize model
model = TransE(len(entity2id), len(relation2id), EMBEDDING_DIM).to(device)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# Prepare training data
def get_batch(triples, size):
    for i in range(0, len(triples), size):
        yield triples[i:i+size]

print("[INFO] Starting training...")
for epoch in range(EPOCHS):
    total_loss = 0
    model.train()
    for batch in get_batch(triple_ids, BATCH_SIZE):
        h, r, t = zip(*batch)
        h = torch.tensor(h, dtype=torch.long, device=device)
        r = torch.tensor(r, dtype=torch.long, device=device)
        t = torch.tensor(t, dtype=torch.long, device=device)

        optimizer.zero_grad()
        pos_score = model(h, r, t)
        loss = torch.mean(pos_score)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"[EPOCH {epoch+1}/{EPOCHS}] Loss: {total_loss:.4f}")

# Save model
torch.save(model.state_dict(), os.path.join(EMBEDDING_DIR, "transe_model.pt"))
print("[DONE] TransE training complete and model saved.")
