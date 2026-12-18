import numpy as np
from pcra__v1_0__confidence import pcra_score

def embed_entity(entity, embeddings):
    return embeddings.get(entity, np.zeros(embeddings['dim']))

def embed_relation(relation, embeddings):
    return embeddings.get(relation, np.zeros(embeddings['dim']))

def path_embedding(relations, embeddings):
    return sum(embed_relation(r, embeddings) for r in relations)

def energy_score(h, path_vec, t):
    return np.linalg.norm(h + path_vec - t)

def infer_paths(triple, graph, embeddings, dfs_all_paths_fn, max_hops=3):
    h, r, t = triple
    results = []

    paths = dfs_all_paths_fn(graph, h, t, max_hops)

    for path_nodes, path_rels in paths:
        h_vec = embed_entity(h, embeddings)
        t_vec = embed_entity(t, embeddings)
        path_vec = path_embedding(path_rels, embeddings)
        energy = energy_score(h_vec, path_vec, t_vec)

        # Convert the node path to layered format
        layered_path = convert_path_to_layers(path_nodes)
        confidence = pcra_score(layered_path, graph)
        score = -energy * confidence

        results.append((path_nodes, path_rels, score))

    # Rank paths by descending score
    results.sort(key=lambda x: x[2], reverse=True)
    return results

def convert_path_to_layers(node_path):
    """
    Convert a linear list of nodes to layered format: [[S0], [S1], ..., [Sl]]
    """
    return [[node] for node in node_path]
