# ==============================================================================
# Purpose       : Learn TransE embeddings for KG triples
# ==============================================================================

import torch
import torch.nn as nn
import torch.optim as optim
import random
import csv

EPOCHS = 50
EMBEDDING_DIM = 100
MARGIN = 1.0
LEARNING_RATE = 0.01

INPUT_FILE = "triples_train.csv"
SAVE_DIR = "embeddings"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------------------------------------------
# Step 1: Load triples and create mappings
# ----------------------------------------------------
triples = []
entities = set()
relations = set()

with open(INPUT_FILE, 'r', encoding='utf-8') as f:
    for line in f:
        h, r, t = line.strip().split(',')
        triples.append((h, r, t))
        entities.update([h, t])
        relations.add(r)

entity2id = {e: idx for idx, e in enumerate(sorted(entities))}
relation2id = {r: idx for idx, r in enumerate(sorted(relations))}

id2entity = {v: k for k, v in entity2id.items()}
id2relation = {v: k for k, v in relation2id.items()}

n_entities = len(entity2id)
n_relations = len(relation2id)

# ----------------------------------------------------
# Step 2: Define TransE model
# ----------------------------------------------------
class TransE(nn.Module):
    def __init__(self, n_entities, n_relations, embedding_dim):
        super(TransE, self).__init__()
        self.ent_embed = nn.Embedding(n_entities, embedding_dim)
        self.rel_embed = nn.Embedding(n_relations, embedding_dim)
        nn.init.xavier_uniform_(self.ent_embed.weight.data)
        nn.init.xavier_uniform_(self.rel_embed.weight.data)

    def forward(self, h, r, t):
        h_e = self.ent_embed(h)
        r_e = self.rel_embed(r)
        t_e = self.ent_embed(t)
        return torch.norm(h_e + r_e - t_e, p=1, dim=1)

model = TransE(n_entities, n_relations, EMBEDDING_DIM).to(device)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# ----------------------------------------------------
# Step 3: Training Loop
# ----------------------------------------------------
for epoch in range(EPOCHS):
    random.shuffle(triples)
    total_loss = 0

    for h, r, t in triples:
        h_id = torch.tensor([entity2id[h]], dtype=torch.long, device=device)
        r_id = torch.tensor([relation2id[r]], dtype=torch.long, device=device)
        t_id = torch.tensor([entity2id[t]], dtype=torch.long, device=device)

        # Negative sampling
        corrupt_tail = random.choice(list(entities - {t}))
        t_neg_id = torch.tensor([entity2id[corrupt_tail]], dtype=torch.long, device=device)

        pos_dist = model(h_id, r_id, t_id)
        neg_dist = model(h_id, r_id, t_neg_id)

        loss = torch.relu(pos_dist - neg_dist + MARGIN).mean()
        total_loss += loss.item()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"[Epoch {epoch+1}/{EPOCHS}] Loss: {total_loss:.4f}")

# ----------------------------------------------------
# Step 4: Save embeddings
# ----------------------------------------------------
torch.save(model.state_dict(), f"{SAVE_DIR}/transe_model.pt")
torch.save(entity2id, f"{SAVE_DIR}/entity2id.pt")
torch.save(relation2id, f"{SAVE_DIR}/relation2id.pt")

print("[INFO] TransE embeddings saved.")
