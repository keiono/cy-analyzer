import type { PageRankKernel } from '../types'

/**
 * PageRank by power iteration, in double precision.
 *
 *   next[i] = (1 - d) / n + d * (dangling / n + sum over in-neighbours j of
 *             rank[j] / outDegree[j])
 *
 * `dangling` is the rank held by nodes with no out-edges, spread evenly over
 * all nodes. This is the reference the other backends are compared with.
 */
export const pageRankJs: PageRankKernel = (graph, params) => {
  const start = performance.now()
  const { nodeCount: n, offsets, sources, inverseOutDegree } = graph
  const { damping, tolerance, maxIterations } = params

  let rank = new Float64Array(n).fill(1 / n)
  let next = new Float64Array(n)
  const contribution = new Float64Array(n)
  let iterations = 0
  let error = Infinity

  while (iterations < maxIterations && error >= tolerance) {
    let dangling = 0
    for (let i = 0; i < n; i++) {
      const inverse = inverseOutDegree[i]
      contribution[i] = rank[i] * inverse
      if (inverse === 0) dangling += rank[i]
    }

    const base = (1 - damping + damping * dangling) / n
    error = 0
    for (let i = 0; i < n; i++) {
      let sum = 0
      for (let k = offsets[i]; k < offsets[i + 1]; k++) {
        sum += contribution[sources[k]]
      }
      const value = base + damping * sum
      error += Math.abs(value - rank[i])
      next[i] = value
    }

    const previous = rank
    rank = next
    next = previous
    iterations++
  }

  return {
    ranks: rank,
    iterations,
    error,
    setupMs: 0,
    computeMs: performance.now() - start,
  }
}
