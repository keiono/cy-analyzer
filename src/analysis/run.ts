import { buildInCsr } from './csr'
import { pageRankJs } from './js/pagerank'
import type {
  AnalysisRequest,
  Backend,
  PageRankKernel,
  PageRankParams,
  PageRankResult,
} from './types'
import { pageRankWasm } from './wasm/pagerank'
import { pageRankWebGpu } from './webgpu/pagerank'

/** Add an implementation here to make it available to the panel. */
export const PAGERANK_KERNELS: Record<Backend, PageRankKernel> = {
  js: pageRankJs,
  wasm: pageRankWasm,
  webgpu: pageRankWebGpu,
}

const validate = ({ damping, tolerance, maxIterations }: PageRankParams) => {
  if (!(damping >= 0 && damping < 1)) {
    throw new Error('Damping must be at least 0 and below 1')
  }
  if (!(tolerance > 0)) throw new Error('Tolerance must be above 0')
  if (!Number.isInteger(maxIterations) || maxIterations < 1) {
    throw new Error('Max iterations must be a whole number of at least 1')
  }
}

/** Run one request. The worker's whole job, kept apart so tests can call it. */
export const runPageRank = async ({
  backend,
  edges,
  params,
}: Omit<AnalysisRequest, 'id' | 'algorithm'>): Promise<PageRankResult> => {
  validate(params)
  if (edges.nodeCount === 0) throw new Error('The network has no nodes')

  const start = performance.now()
  const graph = buildInCsr(edges, params.directed)
  const csrMs = performance.now() - start

  const result = await PAGERANK_KERNELS[backend](graph, params)
  return {
    ...result,
    backend,
    converged: result.error < params.tolerance,
    csrMs,
  }
}
