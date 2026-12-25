import type { EdgeList } from '../src/analysis/types'
import { createRandom, EDGE_FACTOR, shuffledNumbers } from './rmat'

/** Share of the edges that go to any node instead of the own group. */
const MIXING = 0.3
const MIN_GROUP = 16

/**
 * A random graph with 2^scale nodes in groups, for community detection. The
 * graphs of rmat.ts have no groups to find.
 *
 * As in many real networks, there are many small groups and a few large ones,
 * and some nodes of a group have far more edges than others.
 */
export const createPlantedGraph = (scale: number): EdgeList => {
  const random = createRandom(scale)
  const nodeCount = 2 ** scale
  const edgeCount = nodeCount * EDGE_FACTOR

  const groupStart = new Uint32Array(nodeCount)
  const groupSize = new Uint32Array(nodeCount)
  for (let first = 0; first < nodeCount; ) {
    // Pareto with exponent 1, cut off at an eighth of the graph.
    const wanted = Math.min(MIN_GROUP / (1 - random()), nodeCount / 8)
    const last = Math.min(first + Math.floor(wanted), nodeCount)
    groupStart.fill(first, first, last)
    groupSize.fill(last - first, first, last)
    first = last
  }

  const shuffled = shuffledNumbers(nodeCount, random)
  const sources = new Uint32Array(edgeCount)
  const targets = new Uint32Array(edgeCount)
  for (let e = 0; e < edgeCount; e++) {
    const source = Math.floor(random() * nodeCount)
    // Squared, so that the first nodes of a group get the most edges.
    const target =
      random() < MIXING
        ? Math.floor(random() * nodeCount)
        : groupStart[source] + Math.floor(groupSize[source] * random() ** 2)
    sources[e] = shuffled[source]
    targets[e] = shuffled[target]
  }
  return { nodeCount, sources, targets }
}
