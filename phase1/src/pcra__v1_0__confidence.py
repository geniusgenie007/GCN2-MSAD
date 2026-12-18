# ==============================================================================
# Purpose       : Implements PCRA (Path Confidence Resource Allocation) algorithm
# ==============================================================================

def pcra_score(path_layers, graph):
    """
    Compute confidence score for a multi-hop path using PCRA.

    Args:
        path_layers (List[List[str]]): A layered path: [[S0], [S1], ..., [Sl]]
        graph (networkx.DiGraph): Directed knowledge graph

    Returns:
        float: Confidence score for the final layer Sl
    """
    Rp = {}  # Confidence dictionary

    # Initialise starting node(s)
    for node in path_layers[0]:
        Rp[node] = 1.0

    # Propagate confidence across layers
    for i in range(1, len(path_layers)):
        current_layer = path_layers[i]
        previous_layer = path_layers[i - 1]
        for m in current_layer:
            Rp[m] = 0.0
            for n in previous_layer:
                if graph.has_edge(n, m):
                    out_deg = graph.out_degree(n)
                    if out_deg > 0:
                        Rp[m] += Rp[n] / out_deg

    # Final confidence score
    final_layer = path_layers[-1]
    return sum([Rp.get(node, 0.0) for node in final_layer])
