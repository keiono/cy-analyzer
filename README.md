# CyAnalyzer

Network analysis inside [Cytoscape Web](https://web.cytoscape.org), computed
entirely in the browser. No server is involved beyond the one that serves the
app's static files.

This is a proof of concept. It runs PageRank, betweenness centrality and a
force-directed layout on three interchangeable backends, to find out how each
behaves inside a Cytoscape Web app:

| Backend | Implementation | Precision |
| --- | --- | --- |
| Web Worker | TypeScript | 64-bit |
| WebAssembly | Rust, a module of about 3 KB | 64-bit |
| WebGPU | WGSL compute shaders | 32-bit |

All three run in a Web Worker, so the page stays responsive, and run the same
algorithm on the same CSR arrays.

## Use it

Start a Cytoscape Web on your machine (Node.js 24 or later):

```bash
git clone https://github.com/cytoscape/cytoscape-web
cd cytoscape-web && npm ci && npm run dev
```

Then, in this repository:

```bash
npm install
npm run dev
```

Open the install link this prints, confirm, and open a network. The CyAnalyzer
tab is in the right panel. A run writes its result to a node table column
(`pagerank_js`, `pagerank_wasm` or `pagerank_webgpu`), overwriting the one from
an earlier run, and the column can be used in the Style panel like any other.
"Run all and compare" also shows how far each result is from the TypeScript one.

The CyAnalyzer Betweenness tab works the same way and writes `betweenness_js`,
`betweenness_wasm` and `betweenness_webgpu`.

The CyAnalyzer Layout tab lays the network out. "Run all and compare" shows the
last layout, and the Show button of each result switches between them. "Restore
original positions" brings back the arrangement from before the first run. It
works until the page is reloaded.

Reload the host's page after a change: there is no hot reload inside the host.

## How it works

```
Cytoscape Web (page)                      Web Worker
  PageRankPanel ── host.ts                  analysis.worker.ts
  Betweenness… │   reads nodes and edges,     └ run.ts, runBetweenness.ts,
  LayoutPanel  │                                runLayout.ts
       │       │   writes columns, positions     ├ csr.ts     edges → in-edge CSR
       └─ client.ts ───── postMessage ─────►     ├ js/        TypeScript
             Uint32Array sources, targets        ├ wasm/      Rust, from /wasm
             ◄──────── Float64Array result       └ webgpu/    WGSL
```

- **Starting the worker.** A browser refuses `new Worker(url)` for a script from
  another origin, and a federated app is always on another origin than its host.
  `createWorker.ts` starts it from a blob URL instead. A host whose Content
  Security Policy leaves `blob:` out of `worker-src` would block this.
- **Adding a backend.** Implement `PageRankKernel`, `BetweennessKernel` and
  `LayoutKernel` (`types.ts`) and list them in `run.ts`, `runBetweenness.ts` and
  `runLayout.ts`. The panels pick up everything in `BACKENDS`.
- **Cancelling.** A kernel does not yield while it computes, so Cancel ends the
  worker, and the next run starts a new one.

## What the PageRank numbers mean

- Parallel edges each count. Edge weights are not supported yet.
- An undirected self-loop counts once, as in NetworkX.
- The rank of a node without out-edges is spread evenly over all nodes.
- Tolerance is the L1 norm of the change in one iteration. NetworkX multiplies
  its `tol` by the number of nodes, so the same number is stricter here.
- WebGPU does not read the change back after every iteration. It predicts how
  many are left, so it can run a few more iterations than the others.

## What the betweenness numbers mean

The backends run
[Brandes' algorithm](https://doi.org/10.1080/0022250X.2001.9990249): one
breadth-first search from every node, so the time is proportional to nodes times
edges. The result matches `betweenness()` in igraph:

- Scores are not normalized. In an undirected network each pair of nodes counts
  once. Divide by (n-1)(n-2)/2, or by (n-1)(n-2) if directed, to normalize.
- Parallel edges are separate shortest paths. NetworkX counts them as one, so it
  gives other scores for a network that has them.
- Edge weights are not supported yet.

WebAssembly gives the same result as TypeScript, bit by bit. WebGPU differs:

- It searches from up to 1024 nodes at once, and looks at every node on every
  level of the search. That suits networks where a few steps lead anywhere. On
  long chains and grids it wastes most of its work. [McLaughlin and
  Bader](https://davidbader.net/publication/2014-m-ba/2014-m-ba.pdf) describe
  GPU methods that switch between strategies to avoid this.
- It counts paths in 32 bits, and stops with an error when there are more than
  1e30 between two nodes. The others can count to about 1e308.

## Benchmark

```bash
npm run build:bench
```

writes `pagerank-benchmark.html` and `betweenness-benchmark.html` to
`bench/dist/`. Each is a single file that opens with a double-click and needs
neither a server nor Cytoscape Web. It times the three backends on random graphs,
from 8 thousand to 8 million edges for PageRank and from 2 thousand to 131
thousand for betweenness, and "Copy results" gives the numbers as text. The graphs come from the R-MAT generator with the
[Graph500](https://graph500.org/?page_id=12) probabilities, so they have a few
very large hubs.

Keep DevTools closed while it runs. Chrome [replaces optimized WebAssembly with
baseline code](https://v8.dev/docs/wasm-compilation-pipeline) while it is open,
which made the WASM backend 2 to 3 times slower in a test. This applies to the times in
the panels as well.

Times include copying the graph to the GPU and the result back, but not building
the CSR arrays or compiling the shaders.

## What the layout computes

[Fruchterman-Reingold](https://doi.org/10.1002/spe.4380211102), with the
repulsion between all pairs of nodes. Each iteration therefore takes time
proportional to the square of the number of nodes, all of it independent per
node, which is what a GPU is good at.

- **It compares backends, not layout algorithms.** All of them compute the same
  n² distances. A CPU layout for large graphs would approximate the repulsion
  (Barnes-Hut) and beat both CPU timings here.
- **WebAssembly uses SIMD**, two 64-bit lanes, and needs a browser that has it.
  TypeScript cannot. Its result is identical to the TypeScript one, bit by bit.
- **WebGPU ends in a different layout.** It computes in 32 bits. After 10
  iterations its nodes are close to the others', but the layout amplifies every
  rounding difference, so after 200 they are elsewhere. That is a property of
  the algorithm: igraph differs from itself in the same way when only its noise
  of 1e-9 changes. Compare the mean edge length instead of positions.
- Differences from the paper: no frame around the layout, a weak pull to the
  centre (gravity) that holds disconnected parts together, a fixed spiral as the
  starting positions, and linear cooling. With gravity 0 it matches igraph.
- "Ideal edge length" is where one edge balances the repulsion of its two ends
  alone. The repulsion of all other nodes makes edges longer than that.
- WebGPU splits its work into short submissions, because the same GPU draws the
  screen.

## Develop

```bash
npm run typecheck
npm test                          # TypeScript and WASM against NetworkX and igraph
npm run build && npm run verify   # the federation contract
npm run build:wasm                # only after changing wasm/, needs Rust
```

`npm test` does not cover the WebGPU backend, because Node.js has no WebGPU. Use
"Run all and compare" in the panel for that.

`scripts/make-fixtures.py` regenerates the NetworkX reference values, and
`scripts/make-betweenness-fixtures.py` and `scripts/make-layout-fixtures.py` the
igraph ones.

## License

[MIT](LICENSE)
