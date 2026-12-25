"""Regenerate test/fixtures/betweenness.json with igraph as the reference.

    pip install igraph
    python scripts/make-betweenness-fixtures.py
"""

import json
import random
from pathlib import Path

import igraph as ig


def case(name, graph):
    return {
        "name": name,
        "directed": graph.is_directed(),
        "nodeCount": graph.vcount(),
        "edges": [list(edge) for edge in graph.get_edgelist()],
        "scores": graph.betweenness(),
    }


def random_graph(n, m, directed, seed):
    """With parallel edges, self-loops and, being sparse, isolated nodes."""
    rng = random.Random(seed)
    edges = [(rng.randrange(n), rng.randrange(n)) for _ in range(m)]
    return ig.Graph(n=n, edges=edges, directed=directed)


# Two shortest paths from 0 to 3, one of them doubled by a parallel edge.
parallel = ig.Graph(n=5, edges=[(0, 1), (0, 1), (1, 3), (0, 2), (2, 3), (3, 3)])

cases = [
    case("karate club", ig.Graph.Famous("Zachary")),
    case("parallel edges, self-loop and isolated", parallel),
    case("path", ig.Graph.Ring(60, circular=False)),
    case("grid", ig.Graph.Lattice([12, 12], circular=False)),
    case("random undirected", random_graph(200, 300, False, 1)),
    case("random directed", random_graph(200, 500, True, 2)),
]

out = Path(__file__).parent.parent / "test" / "fixtures" / "betweenness.json"
out.write_text(json.dumps(cases) + "\n")
