"""Regenerate test/fixtures/layout.json with igraph as the reference.

    pip install igraph
    python scripts/make-layout-fixtures.py

igraph's Fruchterman-Reingold without its grid computes what this app does with
an ideal length of 1 and no gravity, as long as the graph is connected. For
others igraph adds a force of its own.
"""

import json
import math
import random
from pathlib import Path

import igraph as ig


def spiral(n):
    """The starting positions of src/analysis/runLayout.ts."""
    angle = math.pi * (3 - math.sqrt(5))
    radii = [math.sqrt((i + 0.5) / math.pi) for i in range(n)]
    return [[r * math.cos(i * angle), r * math.sin(i * angle)]
            for i, r in enumerate(radii)]


def case(name, graph, iterations):
    n = graph.vcount()
    layout = graph.layout_fruchterman_reingold(
        niter=iterations,
        seed=spiral(n),
        start_temp=math.sqrt(n) / 10,
        grid="nogrid",
        # Never reached. Without a bound igraph rotates the finished layout.
        minx=[-1e9] * n,
    )
    return {
        "name": name,
        "nodeCount": n,
        "edges": [list(edge) for edge in graph.get_edgelist()],
        "iterations": iterations,
        "positions": [list(position) for position in layout],
    }


rng = random.Random(1)
karate = ig.Graph.Famous("Zachary")
# Connected by a random tree, with parallel edges and self-loops, and an odd
# number of nodes.
tree = [(i, rng.randrange(i)) for i in range(1, 101)]
extra = [(rng.randrange(20), rng.randrange(20)) for _ in range(60)]
multigraph = ig.Graph(n=101, edges=tree + extra)

# Few iterations, because igraph adds noise of 1e-9 to every step and the layout
# amplifies it: after 100 iterations two igraph runs differ by 0.2 themselves.
cases = [
    case("karate club, one iteration", karate, 1),
    case("karate club", karate, 10),
    case("random multigraph", multigraph, 10),
]

out = Path(__file__).parent.parent / "test" / "fixtures" / "layout.json"
out.write_text(json.dumps(cases) + "\n")
