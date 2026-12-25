import type { EdgeList, InCsr } from './types'

/**
 * Build the in-edge CSR for PageRank.
 *
 * Parallel edges are kept, so two edges a→b carry twice the weight of one. In
 * an undirected graph each edge is entered in both directions, except a
 * self-loop, which is entered once.
 */
export const buildInCsr = (
  { nodeCount, sources, targets }: EdgeList,
  directed: boolean,
): InCsr => {
  const edgeCount = sources.length
  if (targets.length !== edgeCount) {
    throw new Error('sources and targets must have the same length')
  }

  const offsets = new Uint32Array(nodeCount + 1)
  const outDegree = new Uint32Array(nodeCount)

  for (let e = 0; e < edgeCount; e++) {
    const s = sources[e]
    const t = targets[e]
    // A typed-array write out of range is silently dropped, which would turn a
    // bad index into a wrong answer.
    if (s >= nodeCount || t >= nodeCount) {
      throw new Error(`edge ${e} refers to a node outside 0..${nodeCount - 1}`)
    }
    outDegree[s]++
    offsets[t + 1]++
    if (!directed && s !== t) {
      outDegree[t]++
      offsets[s + 1]++
    }
  }
  for (let i = 0; i < nodeCount; i++) offsets[i + 1] += offsets[i]

  const inSources = new Uint32Array(offsets[nodeCount])
  const cursor = offsets.slice(0, nodeCount)
  for (let e = 0; e < edgeCount; e++) {
    const s = sources[e]
    const t = targets[e]
    inSources[cursor[t]++] = s
    if (!directed && s !== t) inSources[cursor[s]++] = t
  }

  const inverseOutDegree = new Float64Array(nodeCount)
  for (let i = 0; i < nodeCount; i++) {
    if (outDegree[i] > 0) inverseOutDegree[i] = 1 / outDegree[i]
  }

  return { nodeCount, offsets, sources: inSources, inverseOutDegree }
}
