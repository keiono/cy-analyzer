"""Regenerate test/fixtures/leiden.json with igraph as the reference.

    pip install igraph
    python scripts/make-leiden-fixtures.py

Leiden is randomized and implementations differ in their random numbers, so
there is no single right partition. A fixture has the modularity igraph reaches
over many seeds, and one partition to check the modularity itself.
"""

import json
import random
from pathlib import Path

import igraph as ig

RUNS = 50
# Of the implementation under test, and also igraph's default.
ITERATIONS = 2


def case(name, graph, resolution=1.0):
    random.seed(1)
    found = [
        graph.community_leiden(
            objective_function="modularity",
            resolution=resolution,
            n_iterations=ITERATIONS,
        )
        for _ in range(RUNS)
    ]
    scores = sorted(
        graph.modularity(p.membership, resolution=resolution) for p in found
    )
    return {
        "name": name,
        "resolution": resolution,
        "nodeCount": graph.vcount(),
        "edges": [list(edge) for edge in graph.get_edgelist()],
        "membership": found[0].membership,
        "membershipModularity": graph.modularity(
            found[0].membership, resolution=resolution
        ),
        "lowest": scores[0],
        "median": scores[RUNS // 2],
    }


def planted(sizes, inside, outside, seed):
    """Groups of the given sizes, with this many edges per node."""
    rng = random.Random(seed)
    group = [g for g, size in enumerate(sizes) for _ in range(size)]
    n = len(group)
    members = [[v for v in range(n) if group[v] == g] for g in range(len(sizes))]
    edges = []
    for v in range(n):
        edges += [(v, rng.choice(members[group[v]])) for _ in range(inside)]
        edges += [(v, rng.randrange(n)) for _ in range(outside)]
    return ig.Graph(n=n, edges=edges)


def random_graph(n, m, seed):
    """With parallel edges, self-loops and, being sparse, isolated nodes."""
    rng = random.Random(seed)
    edges = [(rng.randrange(n), rng.randrange(n)) for _ in range(m)]
    return ig.Graph(n=n, edges=edges)


loops = ig.Graph(
    n=7, edges=[(0, 1), (0, 1), (1, 2), (0, 2), (2, 3), (3, 4), (4, 5), (3, 5), (5, 5)]
)

cases = [
    case("karate club", ig.Graph.Famous("Zachary")),
    case("karate club, fine", ig.Graph.Famous("Zachary"), 2.0),
    case("parallel edges, self-loop and isolated", loops),
    case("grid", ig.Graph.Lattice([15, 15], circular=False)),
    case("clear groups", planted([10, 20, 40, 80, 150], 6, 1, 1)),
    case("vague groups", planted([50] * 8, 4, 2, 2)),
    case("random", random_graph(400, 700, 3)),
]

out = Path(__file__).parent.parent / "test" / "fixtures" / "leiden.json"
out.write_text(json.dumps(cases) + "\n")
