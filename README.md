# CyAnalyzer

Network analysis inside [Cytoscape Web](https://web.cytoscape.org), computed
entirely in the browser. No server is involved beyond the one that serves the
app's static files.

This is a proof of concept. It runs one algorithm, PageRank, on three
interchangeable backends, to find out how each behaves inside a Cytoscape Web
app:

| Backend | Implementation | Precision |
| --- | --- | --- |
| Web Worker | TypeScript | 64-bit |
| WebAssembly | Rust, a module of about 1 KB | 64-bit |
| WebGPU | WGSL compute shaders | 32-bit |

All three run in a Web Worker, so the page stays responsive, and use the same
power iteration on the same CSR arrays.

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

Reload the host's page after a change: there is no hot reload inside the host.

## How it works

```
Cytoscape Web (page)                      Web Worker
  PageRankPanel ── host.ts                  analysis.worker.ts
       │   reads nodes and edges,             └ run.ts
       │   writes the result column              ├ csr.ts     edges → in-edge CSR
       └─ client.ts ───── postMessage ─────►     ├ js/        TypeScript
             Uint32Array sources, targets        ├ wasm/      Rust, from /wasm
             ◄──────── Float64Array ranks        └ webgpu/    WGSL
```

- **Starting the worker.** A browser refuses `new Worker(url)` for a script from
  another origin, and a federated app is always on another origin than its host.
  `createWorker.ts` starts it from a blob URL instead. A host whose Content
  Security Policy leaves `blob:` out of `worker-src` would block this.
- **Adding a backend.** Implement `PageRankKernel` (`types.ts`) and list it in
  `run.ts`. The panel picks up everything in `BACKENDS`.
- **Cancelling.** A kernel does not yield while it computes, so Cancel ends the
  worker, and the next run starts a new one.

## What the numbers mean

- Parallel edges each count. Edge weights are not supported yet.
- An undirected self-loop counts once, as in NetworkX.
- The rank of a node without out-edges is spread evenly over all nodes.
- Tolerance is the L1 norm of the change in one iteration. NetworkX multiplies
  its `tol` by the number of nodes, so the same number is stricter here.
- WebGPU does not read the change back after every iteration. It predicts how
  many are left, so it can run a few more iterations than the others.

## Benchmark

```bash
npm run build:bench
```

writes `bench/dist/pagerank-benchmark.html`, a single file that opens with a
double-click and needs neither a server nor Cytoscape Web. It times the three
backends on random graphs from 8 thousand to 8 million edges, and "Copy results"
gives the numbers as text. The graphs come from the R-MAT generator with the
[Graph500](https://graph500.org/?page_id=12) probabilities, so they have a few
very large hubs.

Times include copying the graph to the GPU and the result back, but not building
the CSR arrays or compiling the shaders.

## Develop

```bash
npm run typecheck
npm test                          # TypeScript and WASM against NetworkX
npm run build && npm run verify   # the federation contract
npm run build:wasm                # only after changing wasm/, needs Rust
```

`npm test` does not cover the WebGPU backend, because Node.js has no WebGPU. Use
"Run all and compare" in the panel for that.

`scripts/make-fixtures.py` regenerates the NetworkX reference values.

## License

[MIT](LICENSE)
