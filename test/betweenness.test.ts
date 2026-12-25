import { describe, expect, it } from 'vitest'

import { runBetweenness } from '../src/analysis/runBetweenness'
import type { EdgeList } from '../src/analysis/types'
import fixtures from './fixtures/betweenness.json'

const edgeList = (nodeCount: number, edges: number[][]): EdgeList => ({
  nodeCount,
  sources: Uint32Array.from(edges, ([s]) => s),
  targets: Uint32Array.from(edges, ([, t]) => t),
})

// WebGPU is missing here: Node has no implementation of it. "Run all and
// compare" in the panel checks it against the TypeScript kernel.
describe.each(['js', 'wasm'] as const)('betweenness on %s', (backend) => {
  it.each(fixtures)(
    'matches igraph: $name',
    async ({ nodeCount, edges, directed, scores }) => {
      const result = await runBetweenness({
        backend,
        edges: edgeList(nodeCount, edges),
        params: { directed },
      })
      scores.forEach((score, i) =>
        expect(result.scores[i]).toBeCloseTo(score, 8),
      )
    },
  )

  it('handles a graph without edges', async () => {
    const result = await runBetweenness({
      backend,
      edges: edgeList(4, []),
      params: { directed: false },
    })
    expect([...result.scores]).toEqual([0, 0, 0, 0])
  })

  it('reports more shortest paths than a number can hold', async () => {
    // A chain of 1100 diamonds has 2^1100 shortest paths from end to end.
    const edges = Array.from({ length: 1100 }, (_, i) => [
      [3 * i, 3 * i + 1],
      [3 * i, 3 * i + 2],
      [3 * i + 1, 3 * i + 3],
      [3 * i + 2, 3 * i + 3],
    ]).flat()
    const run = runBetweenness({
      backend,
      edges: edgeList(3301, edges),
      params: { directed: true },
    })
    await expect(run).rejects.toThrow('too many shortest paths')
  })
})

it('gives the same result on WASM as in TypeScript, bit by bit', async () => {
  const { nodeCount, edges, directed } = fixtures[4]
  const run = async (backend: 'js' | 'wasm') => {
    const request = {
      backend,
      edges: edgeList(nodeCount, edges),
      params: { directed },
    }
    return [...(await runBetweenness(request)).scores]
  }
  expect(await run('wasm')).toEqual(await run('js'))
})
