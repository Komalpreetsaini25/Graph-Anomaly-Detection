import numpy as np


ANOMALY_RATE = 0.05
SEED = 42


def inject_anomalies(G, ratio=ANOMALY_RATE, seed=SEED):
   
    G = G.copy()
    rng = np.random.default_rng(seed)
    N = G.number_of_nodes()

    # Type A — Hub bots (40% of anomalies)
    hub = rng.choice(N, int(N * ratio * 0.4), replace=False).tolist()
    for nd in hub:
        others = [n for n in range(N) if n != nd and not G.has_edge(nd, n)]
        for t in rng.choice(others, min(15, len(others)), replace=False):
            G.add_edge(nd, t)

    # Type B — Isolators (35% of anomalies)
    remaining = [n for n in range(N) if n not in hub]
    bridge = rng.choice(remaining, int(N * ratio * 0.35), replace=False).tolist()
    for nd in bridge:
        nbrs = list(G.neighbors(nd))
        if nbrs:
            rm = max(1, int(len(nbrs) * 0.85))
            for nb in rng.choice(nbrs, rm, replace=False):
                if G.has_edge(nd, nb):
                    G.remove_edge(nd, nb)

    # Type C — Community bridges (25% of anomalies)
    remaining2 = [n for n in remaining if n not in bridge]
    comm = rng.choice(remaining2, int(N * ratio * 0.25), replace=False).tolist()

    all_anom = set(hub + bridge + comm)
    labels = np.array([1 if i in all_anom else 0 for i in range(N)], dtype=np.int64)
    return G, labels, all_anom
