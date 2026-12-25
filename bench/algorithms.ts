import { buildInCsr } from '../src/analysis/csr'
import { PAGERANK_KERNELS } from '../src/analysis/run'
import {
  BETWEENNESS_KERNELS,
  buildTwoWayCsr,
} from '../src/analysis/runBetweenness'
import type { Backend, EdgeList, PageRankParams } from '../src/analysis/types'
import type { Algorithm } from './types'

export interface Run {
  /** One value per node. */
  values: Float64Array
  computeMs: number
  iterations?: number
  detail?: string
}

/** Builds the graph once, and returns what runs a backend on it. */
type Prepare = (edges: EdgeList) => (backend: Backend) => Promise<Run>

// The panel's defaults, so a time here is the time a user would see.
const PAGERANK_PARAMS: PageRankParams = {
  damping: 0.85,
  tolerance: 1e-6,
  maxIterations: 100,
  directed: false,
}

export const PREPARE: Record<Algorithm, Prepare> = {
  pagerank: (edges) => {
    const graph = buildInCsr(edges, PAGERANK_PARAMS.directed)
    return async (backend) => {
      const result = await PAGERANK_KERNELS[backend](graph, PAGERANK_PARAMS)
      return { ...result, values: result.ranks }
    }
  },
  betweenness: (edges) => {
    const graph = buildTwoWayCsr(edges, false)
    return async (backend) => {
      const result = await BETWEENNESS_KERNELS[backend](graph)
      return { ...result, values: result.scores }
    }
  },
}
