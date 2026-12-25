import type { BetweennessKernel } from '../types'

/** Not reached yet, in `distance`. */
const UNREACHED = 0xffffffff

/**
 * Betweenness centrality with Brandes' algorithm, in double precision.
 *
 * For every source node, a breadth-first search counts the shortest paths to
 * each node (`paths`). Going back from the furthest node, each node v then gets
 * its dependency, which is what the source adds to its score:
 *
 *   dependency[v] = paths[v] * sum over successors w of
 *                   (1 + dependency[w]) / paths[w]
 *
 * A successor is an out-neighbour one step further from the source. The term
 * of the sum is the same for all predecessors of w, so it is stored per node,
 * as `share`. This is the reference the other backends are compared with.
 */
export const betweennessJs: BetweennessKernel = (graph) => {
  const start = performance.now()
  const { nodeCount: n, outOffsets: offsets, outTargets: targets } = graph

  const scores = new Float64Array(n)
  const distance = new Uint32Array(n).fill(UNREACHED)
  const paths = new Float64Array(n)
  const share = new Float64Array(n)
  /** The nodes reached, in order of their distance. */
  const queue = new Uint32Array(n)

  for (let source = 0; source < n; source++) {
    distance[source] = 0
    paths[source] = 1
    queue[0] = source
    let reached = 1

    for (let head = 0; head < reached; head++) {
      const v = queue[head]
      const next = distance[v] + 1
      for (let k = offsets[v]; k < offsets[v + 1]; k++) {
        const w = targets[k]
        if (distance[w] === UNREACHED) {
          distance[w] = next
          paths[w] = 0
          queue[reached++] = w
        }
        if (distance[w] === next) paths[w] += paths[v]
      }
    }

    // The source itself, at queue[0], is an end of these paths, not between.
    for (let i = reached - 1; i > 0; i--) {
      const v = queue[i]
      const next = distance[v] + 1
      let sum = 0
      for (let k = offsets[v]; k < offsets[v + 1]; k++) {
        const w = targets[k]
        if (distance[w] === next) sum += share[w]
      }
      share[v] = 1 / paths[v] + sum
      scores[v] += paths[v] * sum
    }

    for (let i = 0; i < reached; i++) distance[queue[i]] = UNREACHED
  }

  return { scores, setupMs: 0, computeMs: performance.now() - start }
}
