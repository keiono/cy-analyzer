import type { LeidenGraph } from './types'

/**
 * Modularity of a partition: the share of edges inside communities, minus
 * `resolution` times the share expected if edges were placed at random.
 * Communities are numbered below the number of nodes.
 */
export const modularity = (
  { nodeCount, offsets, targets, weights, strengths }: LeidenGraph,
  communities: Uint32Array,
  resolution: number,
): number => {
  const total = new Float64Array(nodeCount)
  let sum = 0
  let inside = 0
  for (let v = 0; v < nodeCount; v++) {
    const c = communities[v]
    total[c] += strengths[v]
    sum += strengths[v]
    let degree = 0
    for (let k = offsets[v]; k < offsets[v + 1]; k++) {
      degree += weights[k]
      if (communities[targets[k]] === c) inside += weights[k]
    }
    // What the edges to other nodes leave of the strength is self-loops.
    inside += strengths[v] - degree
  }
  if (sum === 0) return 0
  const expected = total.reduce((acc, s) => acc + (s / sum) ** 2, 0)
  return inside / sum - resolution * expected
}

/** Renumber communities by size, the largest as 1. Returns how many there are. */
export const numberBySize = (communities: Uint32Array): number => {
  const sizes: number[] = []
  for (const c of communities) sizes[c] = (sizes[c] ?? 0) + 1
  const order = sizes.map((_, c) => c).sort((a, b) => sizes[b] - sizes[a])
  const rank = new Uint32Array(order.length)
  order.forEach((c, i) => (rank[c] = i + 1))
  for (let i = 0; i < communities.length; i++) {
    communities[i] = rank[communities[i]]
  }
  return order.length
}

const pairs = (count: number): number => (count * (count - 1)) / 2

const sumOfPairs = (labels: Iterable<number>): number => {
  const counts = new Map<number, number>()
  for (const label of labels) counts.set(label, (counts.get(label) ?? 0) + 1)
  let sum = 0
  for (const count of counts.values()) sum += pairs(count)
  return sum
}

/**
 * Adjusted Rand index: how far two partitions agree on which nodes belong
 * together. 1 when they are the same, about 0 when they are unrelated.
 *
 * Hubert & Arabie (1985), https://doi.org/10.1007/BF01908075
 */
export const adjustedRandIndex = (
  a: ArrayLike<number>,
  b: ArrayLike<number>,
): number => {
  const n = a.length
  const both = sumOfPairs(
    // Below 2^53 for any two labels below 2^26.
    Array.from({ length: n }, (_, i) => a[i] * 2 ** 26 + b[i]),
  )
  const inA = sumOfPairs(Array.from(a))
  const inB = sumOfPairs(Array.from(b))
  const expected = n < 2 ? 0 : (inA * inB) / pairs(n)
  const highest = (inA + inB) / 2
  // Both are one community, or both are all single nodes.
  if (highest === expected) return 1
  return (both - expected) / (highest - expected)
}
