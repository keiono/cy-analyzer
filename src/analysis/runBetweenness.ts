import { buildInCsr } from './csr'
import { betweennessJs } from './js/betweenness'
import type {
  Backend,
  BetweennessKernel,
  BetweennessRequest,
  BetweennessResult,
  EdgeList,
  TwoWayCsr,
} from './types'
import { betweennessWasm } from './wasm/betweenness'
import { betweennessWebGpu } from './webgpu/betweenness'

export const BETWEENNESS_KERNELS: Record<Backend, BetweennessKernel> = {
  js: betweennessJs,
  wasm: betweennessWasm,
  webgpu: betweennessWebGpu,
}

export const buildTwoWayCsr = (
  edges: EdgeList,
  directed: boolean,
): TwoWayCsr => {
  const incoming = buildInCsr(edges, directed)
  // The in-edges of the reversed graph are the out-edges of this one.
  const outgoing = directed
    ? buildInCsr(
        { ...edges, sources: edges.targets, targets: edges.sources },
        true,
      )
    : incoming
  return {
    nodeCount: edges.nodeCount,
    inOffsets: incoming.offsets,
    inSources: incoming.sources,
    outOffsets: outgoing.offsets,
    outTargets: outgoing.sources,
  }
}

/** Run one request. Kept apart from the worker so tests can call it. */
export const runBetweenness = async ({
  backend,
  edges,
  params: { directed },
}: Omit<BetweennessRequest, 'algorithm'>): Promise<BetweennessResult> => {
  if (edges.nodeCount === 0) throw new Error('The network has no nodes')

  const start = performance.now()
  const graph = buildTwoWayCsr(edges, directed)
  const csrMs = performance.now() - start

  const result = await BETWEENNESS_KERNELS[backend](graph)
  if (!result.scores.every(Number.isFinite)) {
    throw new Error('The network has too many shortest paths to count')
  }
  // An undirected path was found from both of its ends, but counts once.
  const scores = directed
    ? result.scores
    : result.scores.map((score) => score / 2)
  return { ...result, scores, backend, csrMs }
}
