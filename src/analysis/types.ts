/** The implementations that can run a kernel. All of them run in the worker. */
export const BACKENDS = ['js', 'wasm', 'webgpu'] as const
export type Backend = (typeof BACKENDS)[number]

/** A graph as it crosses the worker boundary: node ids are already 0..n-1. */
export interface EdgeList {
  nodeCount: number
  sources: Uint32Array
  targets: Uint32Array
}

/**
 * The transposed graph in CSR form, which is what a pull-based PageRank reads.
 * The in-neighbours of node `i` are
 * `sources[offsets[i]] .. sources[offsets[i + 1] - 1]`.
 */
export interface InCsr {
  nodeCount: number
  /** Length nodeCount + 1. */
  offsets: Uint32Array
  sources: Uint32Array
  /** 1 / out-degree, or 0 for a dangling node (one with no out-edges). */
  inverseOutDegree: Float64Array
}

export interface PageRankParams {
  /** Probability of following an edge instead of teleporting. */
  damping: number
  /** Stop once the L1 norm of the change in one iteration is below this. */
  tolerance: number
  maxIterations: number
  /** When false, every edge is followed in both directions. */
  directed: boolean
}

/** What a kernel returns. */
export interface KernelResult {
  /** Sums to 1. */
  ranks: Float64Array
  iterations: number
  /** L1 norm of the change in the last iteration. */
  error: number
  /**
   * Time to get the backend ready: compiling WASM, or acquiring a GPU device
   * and compiling its pipelines. Zero once the backend is warm.
   */
  setupMs: number
  /** Time to compute, including copies to and from WASM or GPU memory. */
  computeMs: number
  /** A backend-specific note, e.g. which GPU adapter ran the kernel. */
  detail?: string
}

export interface PageRankResult extends KernelResult {
  backend: Backend
  converged: boolean
  /** Time to build the CSR arrays, the same work for every backend. */
  csrMs: number
}

export type PageRankKernel = (
  graph: InCsr,
  params: PageRankParams,
) => KernelResult | Promise<KernelResult>

export interface LayoutParams {
  /** Distance at which the attraction of one edge balances the repulsion. */
  idealLength: number
  /**
   * Pull towards the origin, proportional to the distance from it. It keeps
   * disconnected parts from drifting away. 0 is the original algorithm.
   */
  gravity: number
  /** Always run in full: the step limit cools down to 0 over this many. */
  iterations: number
}

/** What a layout kernel gets. Lengths are in units of the ideal length. */
export interface LayoutKernelParams {
  gravity: number
  iterations: number
  /** The longest step a node can take in the first iteration. */
  initialTemperature: number
}

/** What a layout kernel returns. */
export interface LayoutKernelResult {
  /** x0, y0, x1, y1, ... */
  positions: Float64Array
  /** See KernelResult. */
  setupMs: number
  computeMs: number
  detail?: string
}

export interface LayoutResult extends LayoutKernelResult {
  backend: Backend
  csrMs: number
}

/**
 * Lay out a graph from the given starting positions, which it must not change.
 * In `graph` every edge is entered in both directions.
 */
export type LayoutKernel = (
  graph: InCsr,
  start: Float64Array,
  params: LayoutKernelParams,
) => LayoutKernelResult | Promise<LayoutKernelResult>

/** A graph in CSR form, in both directions. */
export interface TwoWayCsr {
  nodeCount: number
  /** As in InCsr. */
  inOffsets: Uint32Array
  inSources: Uint32Array
  /**
   * The out-neighbours of node `i` are
   * `outTargets[outOffsets[i]] .. outTargets[outOffsets[i + 1] - 1]`.
   */
  outOffsets: Uint32Array
  outTargets: Uint32Array
}

export interface BetweennessParams {
  /** When false, every edge can be followed in both directions. */
  directed: boolean
}

/** What a betweenness kernel returns. */
export interface BetweennessKernelResult {
  /**
   * For each node, the shortest paths through it between all ordered pairs of
   * other nodes. A pair with several shortest paths shares 1 among them.
   */
  scores: Float64Array
  /** See KernelResult. */
  setupMs: number
  computeMs: number
  detail?: string
}

/** In an undirected graph, `scores` counts each unordered pair once. */
export interface BetweennessResult extends BetweennessKernelResult {
  backend: Backend
  csrMs: number
}

export type BetweennessKernel = (
  graph: TwoWayCsr,
) => BetweennessKernelResult | Promise<BetweennessKernelResult>

/**
 * An undirected graph for Leiden. Each edge is entered in both directions, but
 * a self-loop is not entered at all: it changes no decision, only `strengths`.
 */
export interface LeidenGraph {
  nodeCount: number
  offsets: Uint32Array
  targets: Uint32Array
  /** Whole numbers of at least 1. */
  weights: Float64Array
  /** The degree of each node. A self-loop counts twice. */
  strengths: Float64Array
}

export interface LeidenParams {
  /** Above 1 finds more and smaller communities, below 1 fewer and larger. */
  resolution: number
  /** Each one starts from the result of the last. Stops when nothing moves. */
  iterations: number
  /** The same seed gives the same result. */
  seed: number
}

/** What a Leiden kernel gets. `resolution` is divided by the total strength. */
export type LeidenKernelParams = LeidenParams

/** What a Leiden kernel returns. */
export interface LeidenKernelResult {
  /** The community of each node, numbered from 0 without gaps. */
  communities: Uint32Array
  iterations: number
  /** See KernelResult. */
  setupMs: number
  computeMs: number
  detail?: string
}

/** Community 1 is the largest one, 2 the next, and so on. */
export interface LeidenResult extends LeidenKernelResult {
  backend: Backend
  communityCount: number
  /** What the algorithm maximizes, with the resolution it ran with. */
  modularity: number
  csrMs: number
}

export type LeidenKernel = (
  graph: LeidenGraph,
  params: LeidenKernelParams,
) => LeidenKernelResult | Promise<LeidenKernelResult>

export interface PageRankRequest {
  algorithm: 'pagerank'
  backend: Backend
  edges: EdgeList
  params: PageRankParams
}

export interface LayoutRequest {
  algorithm: 'layout'
  backend: Backend
  edges: EdgeList
  params: LayoutParams
}

export interface BetweennessRequest {
  algorithm: 'betweenness'
  backend: Backend
  edges: EdgeList
  params: BetweennessParams
}

export interface LeidenRequest {
  algorithm: 'leiden'
  backend: Backend
  edges: EdgeList
  params: LeidenParams
}

export type AnalysisRequest =
  | PageRankRequest
  | LayoutRequest
  | BetweennessRequest
  | LeidenRequest

export type AnalysisResult =
  | PageRankResult
  | LayoutResult
  | BetweennessResult
  | LeidenResult

export type AnalysisResponse =
  | { id: number; ok: true; result: AnalysisResult }
  | { id: number; ok: false; message: string }
