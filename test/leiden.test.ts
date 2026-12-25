import { describe, expect, it } from 'vitest'

import { adjustedRandIndex, modularity } from '../src/analysis/partition'
import { buildLeidenGraph, runLeiden } from '../src/analysis/runLeiden'
import type { EdgeList } from '../src/analysis/types'
import fixtures from './fixtures/leiden.json'

const edgeList = (nodeCount: number, edges: number[][]): EdgeList => ({
  nodeCount,
  sources: Uint32Array.from(edges, ([s]) => s),
  targets: Uint32Array.from(edges, ([, t]) => t),
})

/** The number of connected parts that the communities fall into. */
const countParts = (
  { nodeCount, sources, targets }: EdgeList,
  communities: Uint32Array,
): number => {
  const parent = Array.from({ length: nodeCount }, (_, i) => i)
  const find = (v: number): number => {
    while (parent[v] !== v) v = parent[v]
    return v
  }
  let parts = nodeCount
  sources.forEach((s, e) => {
    const [a, b] = [find(s), find(targets[e])]
    if (communities[s] !== communities[targets[e]] || a === b) return
    parent[a] = b
    parts--
  })
  return parts
}

it.each(fixtures)(
  'computes the modularity igraph does: $name',
  ({ nodeCount, edges, resolution, membership, membershipModularity }) => {
    const graph = buildLeidenGraph(edgeList(nodeCount, edges))
    expect(
      modularity(graph, Uint32Array.from(membership), resolution),
    ).toBeCloseTo(membershipModularity, 10)
  },
)

// WebGPU is missing here: Node has no implementation of it. "Run all and
// compare" in the panel checks it against the TypeScript kernel.
describe.each(['js', 'wasm'] as const)('Leiden on %s', (backend) => {
  const run = (
    nodeCount: number,
    edges: number[][],
    { resolution = 1, iterations = 2, seed = 0 } = {},
  ) =>
    runLeiden({
      backend,
      edges: edgeList(nodeCount, edges),
      params: { resolution, iterations, seed },
    })

  it.each(fixtures)(
    'reaches the modularity of igraph: $name',
    async ({ nodeCount, edges, resolution, lowest, median }) => {
      const scores: number[] = []
      for (let seed = 0; seed < 50; seed++) {
        const result = await run(nodeCount, edges, { resolution, seed })
        scores.push(result.modularity)
      }
      scores.sort((a, b) => a - b)
      // Both sides are samples, so allow for some difference. The highest of
      // 50 varies too much to compare.
      expect(scores[0]).toBeGreaterThan(lowest - 0.01)
      expect(scores[25]).toBeGreaterThan(median - 0.003)
    },
  )

  it.each(fixtures)(
    'finds connected communities: $name',
    async ({ nodeCount, edges, resolution }) => {
      for (let seed = 0; seed < 20; seed++) {
        const { communities, communityCount } = await run(nodeCount, edges, {
          resolution,
          seed,
        })
        expect(countParts(edgeList(nodeCount, edges), communities)).toBe(
          communityCount,
        )
      }
    },
  )

  it('never gets worse with another iteration', async () => {
    // Two nodes that gain only a little from being together, and real graphs.
    const pair = { nodeCount: 2, edges: [[0, 1]], resolution: 1.99 }
    for (const { nodeCount, edges, resolution } of [pair, ...fixtures]) {
      for (let seed = 0; seed < 20; seed++) {
        let previous = -Infinity
        for (let iterations = 1; iterations <= 4; iterations++) {
          const result = await run(nodeCount, edges, {
            resolution,
            iterations,
            seed,
          })
          expect(result.modularity).toBeGreaterThan(previous - 1e-9)
          previous = result.modularity
        }
      }
    }
  })

  it('numbers communities from 1, the largest first', async () => {
    const { nodeCount, edges } = fixtures[4]
    const { communities, communityCount } = await run(nodeCount, edges)
    const sizes = Array.from({ length: communityCount }, () => 0)
    for (const c of communities) sizes[c - 1]++
    expect(sizes).toEqual([...sizes].sort((a, b) => b - a))
    expect(sizes.at(-1)).toBeGreaterThan(0)
  })

  it('leaves the nodes of a graph without edges alone', async () => {
    const { communities, modularity: quality } = await run(3, [[1, 1]])
    expect([...communities]).toEqual([1, 2, 3])
    // The one edge is inside its community, as expected at random.
    expect(quality).toBe(0)
    expect((await run(3, [])).communityCount).toBe(3)
  })

  it('rejects parameters it cannot run with', async () => {
    await expect(run(2, [[0, 1]], { resolution: 0 })).rejects.toThrow(
      'Resolution',
    )
    await expect(run(2, [[0, 1]], { iterations: 0 })).rejects.toThrow(
      'Iterations',
    )
    await expect(run(2, [[0, 1]], { seed: -1 })).rejects.toThrow('Seed')
  })
})

it.each(fixtures)(
  'gives the same result on WASM as in TypeScript: $name',
  async ({ nodeCount, edges, resolution }) => {
    for (let seed = 0; seed < 20; seed++) {
      const params = { resolution, iterations: 5, seed }
      const request = { edges: edgeList(nodeCount, edges), params }
      const js = await runLeiden({ backend: 'js', ...request })
      const wasm = await runLeiden({ backend: 'wasm', ...request })
      expect(wasm.communities).toEqual(js.communities)
    }
  },
)

describe('adjusted Rand index', () => {
  it('ignores how communities are numbered', () => {
    expect(adjustedRandIndex([1, 1, 2, 2], [2, 2, 1, 1])).toBe(1)
    expect(adjustedRandIndex([1, 1, 1], [1, 1, 1])).toBe(1)
    expect(adjustedRandIndex([1, 2, 3], [3, 1, 2])).toBe(1)
  })

  it('matches scikit-learn', () => {
    // adjusted_rand_score([0, 0, 1, 1], [0, 0, 1, 2])
    expect(adjustedRandIndex([1, 1, 2, 2], [1, 1, 2, 3])).toBeCloseTo(
      0.5714285714,
      9,
    )
  })
})
