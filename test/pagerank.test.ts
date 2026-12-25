import { describe, expect, it } from 'vitest'

import { buildInCsr } from '../src/analysis/csr'
import { runPageRank } from '../src/analysis/run'
import type { EdgeList } from '../src/analysis/types'
import fixtures from './fixtures/pagerank.json'

const edgeList = (nodeCount: number, edges: number[][]): EdgeList => ({
  nodeCount,
  sources: Uint32Array.from(edges, ([s]) => s),
  targets: Uint32Array.from(edges, ([, t]) => t),
})

describe('buildInCsr', () => {
  const edges = edgeList(3, [
    [0, 1],
    [0, 1],
    [2, 2],
  ])

  it('lists in-neighbours of a directed graph', () => {
    const csr = buildInCsr(edges, true)
    expect([...csr.offsets]).toEqual([0, 0, 2, 3])
    expect([...csr.sources]).toEqual([0, 0, 2])
    expect([...csr.inverseOutDegree]).toEqual([0.5, 0, 1])
  })

  it('enters undirected edges both ways and a self-loop once', () => {
    const csr = buildInCsr(edges, false)
    expect([...csr.offsets]).toEqual([0, 2, 4, 5])
    expect([...csr.sources]).toEqual([1, 1, 0, 0, 2])
    expect([...csr.inverseOutDegree]).toEqual([0.5, 0.5, 1])
  })

  it('rejects an edge to a node that does not exist', () => {
    expect(() => buildInCsr(edgeList(2, [[0, 2]]), true)).toThrow('edge 0')
  })
})

// WebGPU is missing here: Node has no implementation of it. "Run all and
// compare" in the panel checks it against the TypeScript kernel.
describe.each(['js', 'wasm'] as const)('PageRank on %s', (backend) => {
  it.each(fixtures)(
    'matches NetworkX: $name',
    async ({ nodeCount, edges, directed, damping, ranks }) => {
      const result = await runPageRank({
        backend,
        edges: edgeList(nodeCount, edges),
        params: { damping, tolerance: 1e-13, maxIterations: 1000, directed },
      })
      expect(result.converged).toBe(true)
      ranks.forEach((rank, i) => expect(result.ranks[i]).toBeCloseTo(rank, 12))
    },
  )

  // The WASM ranks alternate between two arrays, so odd and even counts end differently.
  it.each([1, 2])('stops after %i iterations', async (maxIterations) => {
    const { nodeCount, edges, directed } = fixtures[0]
    const run = (name: 'js' | 'wasm') =>
      runPageRank({
        backend: name,
        edges: edgeList(nodeCount, edges),
        params: { damping: 0.85, tolerance: 1e-13, maxIterations, directed },
      })
    const result = await run(backend)
    expect(result.iterations).toBe(maxIterations)
    expect(result.converged).toBe(false)
    expect([...result.ranks]).toEqual([...(await run('js')).ranks])
  })

  it('handles a graph without edges', async () => {
    const result = await runPageRank({
      backend,
      edges: edgeList(4, []),
      params: {
        damping: 0.85,
        tolerance: 1e-9,
        maxIterations: 10,
        directed: false,
      },
    })
    for (const rank of result.ranks) expect(rank).toBeCloseTo(0.25, 12)
  })
})

it('rejects parameters out of range', async () => {
  const run = (damping: number) =>
    runPageRank({
      backend: 'js',
      edges: edgeList(1, []),
      params: { damping, tolerance: 1e-6, maxIterations: 10, directed: true },
    })
  await expect(run(1)).rejects.toThrow('Damping')
  await expect(run(NaN)).rejects.toThrow('Damping')
})
