import { buildInCsr } from '../src/analysis/csr'
import { PAGERANK_KERNELS } from '../src/analysis/run'
import {
  BETWEENNESS_KERNELS,
  buildTwoWayCsr,
} from '../src/analysis/runBetweenness'
import { modularity } from '../src/analysis/partition'
import {
  buildLeidenGraph,
  kernelParams,
  LEIDEN_KERNELS,
} from '../src/analysis/runLeiden'
import type {
  Backend,
  EdgeList,
  LeidenParams,
  PageRankParams,
} from '../src/analysis/types'
import { createPlantedGraph } from './planted'
import { createRmatGraph } from './rmat'
import type { Algorithm } from './types'

export interface Run {
  /** One value per node, to compare with the TypeScript result. */
  values?: Float64Array
  /** For communities, which have no value to compare. */
  modularity?: number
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

const LEIDEN_PARAMS: LeidenParams = { resolution: 1, iterations: 2, seed: 0 }

/** The graph with 2^scale nodes that an algorithm is measured on. */
export const CREATE_GRAPH: Record<Algorithm, (scale: number) => EdgeList> = {
  pagerank: createRmatGraph,
  betweenness: createRmatGraph,
  leiden: createPlantedGraph,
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
  leiden: (edges) => {
    const graph = buildLeidenGraph(edges)
    const params = kernelParams(graph, LEIDEN_PARAMS)
    return async (backend) => {
      const result = await LEIDEN_KERNELS[backend](graph, params)
      const { resolution } = LEIDEN_PARAMS
      return {
        ...result,
        modularity: modularity(graph, result.communities, resolution),
      }
    }
  },
}
