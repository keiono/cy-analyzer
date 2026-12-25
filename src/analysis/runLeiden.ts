import { buildInCsr } from './csr'
import { leidenJs } from './js/leiden'
import { modularity, numberBySize } from './partition'
import type {
  Backend,
  EdgeList,
  LeidenGraph,
  LeidenKernel,
  LeidenParams,
  LeidenRequest,
  LeidenResult,
} from './types'
import { leidenWasm } from './wasm/leiden'
import { leidenWebGpu } from './webgpu/leiden'

export const LEIDEN_KERNELS: Record<Backend, LeidenKernel> = {
  js: leidenJs,
  wasm: leidenWasm,
  webgpu: leidenWebGpu,
}

const validate = ({ resolution, iterations, seed }: LeidenParams): void => {
  if (!(resolution > 0 && resolution < Infinity)) {
    throw new Error('Resolution must be above 0')
  }
  if (!Number.isInteger(iterations) || iterations < 1) {
    throw new Error('Iterations must be a whole number of at least 1')
  }
  if (!Number.isInteger(seed) || seed < 0 || seed >= 2 ** 32) {
    throw new Error('Seed must be a whole number from 0 to 4294967295')
  }
}

export const buildLeidenGraph = ({
  nodeCount,
  sources,
  targets,
}: EdgeList): LeidenGraph => {
  // buildInCsr checks the node numbers. Until then, a wrong one only writes
  // outside `strengths`, which does nothing.
  const strengths = new Float64Array(nodeCount)
  const isLoop = (e: number): boolean => sources[e] === targets[e]
  for (let e = 0; e < sources.length; e++) {
    strengths[sources[e]]++
    strengths[targets[e]]++
  }
  const csr = buildInCsr(
    {
      nodeCount,
      sources: sources.filter((_, e) => !isLoop(e)),
      targets: targets.filter((_, e) => !isLoop(e)),
    },
    false,
  )
  return {
    nodeCount,
    offsets: csr.offsets,
    targets: csr.sources,
    weights: new Float64Array(csr.sources.length).fill(1),
    strengths,
  }
}

/** The parameters as a kernel takes them. */
export const kernelParams = (
  { strengths }: LeidenGraph,
  params: LeidenParams,
): LeidenParams => {
  const total = strengths.reduce((sum, strength) => sum + strength, 0)
  // Without edges there is nothing to divide by, and nothing to merge either.
  return { ...params, resolution: params.resolution / Math.max(total, 1) }
}

/** Run one request. Kept apart from the worker so tests can call it. */
export const runLeiden = async ({
  backend,
  edges,
  params,
}: Omit<LeidenRequest, 'algorithm'>): Promise<LeidenResult> => {
  validate(params)
  if (edges.nodeCount === 0) throw new Error('The network has no nodes')

  const start = performance.now()
  const graph = buildLeidenGraph(edges)
  const csrMs = performance.now() - start

  const result = await LEIDEN_KERNELS[backend](
    graph,
    kernelParams(graph, params),
  )
  const { communities } = result
  const quality = modularity(graph, communities, params.resolution)
  const communityCount = numberBySize(communities)
  return { ...result, backend, communityCount, modularity: quality, csrMs }
}
