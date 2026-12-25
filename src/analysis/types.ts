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

export interface AnalysisRequest {
  id: number
  algorithm: 'pagerank'
  backend: Backend
  edges: EdgeList
  params: PageRankParams
}

export type AnalysisResponse =
  | { id: number; ok: true; result: PageRankResult }
  | { id: number; ok: false; message: string }
