

import numpy as np
import networkx as nx
from sklearn.preprocessing import StandardScaler


def fast_features(G):
    """Compute structural features (avoids slow betweenness/eigenvector)."""
    deg = dict(G.degree())
    clust = nx.clustering(G)
    core = nx.core_number(G)
    pr = nx.pagerank(G, max_iter=100, alpha=0.85)
    sq = nx.square_clustering(G)

    def avg_nb(n, fn):
        nbs = list(G.neighbors(n))
        return float(np.mean([fn[nb] for nb in nbs])) if nbs else 0.0

    nodes = sorted(G.nodes())
    return {
        "nodes": nodes,
        "deg": deg,
        "clust": clust,
        "core": core,
        "pr": pr,
        "sq": sq,
        "avg_nb": avg_nb,
    }


def build_feature_matrix(G_clean, G_injected):
    
    fb = fast_features(G_clean)
    fa = fast_features(G_injected)
    N = G_injected.number_of_nodes()

    feat_matrix = np.array(
        [
            [
                
                fa["deg"][n],
                fa["clust"][n],
                fa["core"][n],
                fa["pr"][n],
                fa["sq"][n],
                fa["avg_nb"](n, fa["deg"]),
                fa["avg_nb"](n, fa["clust"]),
                fa["clust"][n] - fa["avg_nb"](n, fa["clust"]),
                fa["deg"][n] - fa["avg_nb"](n, fa["deg"]),
                fa["deg"][n] / max(fa["avg_nb"](n, fa["deg"]), 1e-9),
                
                abs(fa["deg"][n] - fb["deg"][n]),
                abs(fa["clust"][n] - fb["clust"][n]),
                abs(fa["core"][n] - fb["core"][n]),
                abs(fa["pr"][n] - fb["pr"][n]),
                fa["deg"][n] - fb["deg"][n],
                fa["clust"][n] - fb["clust"][n],
            ]
            for n in range(N)
        ],
        dtype=np.float32,
    )

    scaler = StandardScaler()
    feat_norm = scaler.fit_transform(feat_matrix).astype(np.float32)
    return feat_norm, scaler
