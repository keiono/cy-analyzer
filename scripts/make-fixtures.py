"""Regenerate test/fixtures/pagerank.json with NetworkX as the reference.

    pip install networkx scipy
    python scripts/make-fixtures.py
"""

import json
import random
from pathlib import Path

import networkx as nx


def case(name, graph, directed, damping=0.85):
    # Multigraphs, so that parallel edges count separately as they do here.
    # NetworkX stops at n * tol.
    n = graph.number_of_nodes()
    ranks = nx.pagerank(graph, alpha=damping, tol=1e-14 / n, max_iter=10_000)
    return {
        "name": name,
        "directed": directed,
        "damping": damping,
        "nodeCount": n,
        "edges": [[s, t] for s, t in graph.edges()],
        "ranks": [ranks[i] for i in range(n)],
    }


def random_graph(kind, n, m, seed):
    rng = random.Random(seed)
    graph = kind()
    graph.add_nodes_from(range(n))
    graph.add_edges_from((rng.randrange(n), rng.randrange(n)) for _ in range(m))
    return graph


karate = nx.MultiGraph()
karate.add_nodes_from(range(34))
karate.add_edges_from(nx.karate_club_graph().edges())

special = nx.MultiDiGraph()
special.add_nodes_from(range(6))  # node 5 is isolated
special.add_edges_from([(0, 1), (0, 1), (1, 2), (2, 2), (2, 0), (3, 4)])

cases = [
    case("karate club", karate, False),
    case("parallel edges, self-loop, dangling and isolated", special, True),
    case("random undirected", random_graph(nx.MultiGraph, 200, 500, 1), False),
    case("random directed", random_graph(nx.MultiDiGraph, 200, 500, 2), True, 0.5),
]

out = Path(__file__).parent.parent / "test" / "fixtures" / "pagerank.json"
out.write_text(json.dumps(cases) + "\n")
