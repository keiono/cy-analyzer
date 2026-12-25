import { describe, expect, it } from 'vitest'

import { runLayout } from '../src/analysis/runLayout'
import type { EdgeList, LayoutParams } from '../src/analysis/types'
import fixtures from './fixtures/layout.json'

const edgeList = (nodeCount: number, edges: number[][]): EdgeList => ({
  nodeCount,
  sources: Uint32Array.from(edges, ([s]) => s),
  targets: Uint32Array.from(edges, ([, t]) => t),
})

const original = { idealLength: 1, gravity: 0 }

// WebGPU is missing here for the reason given in pagerank.test.ts.
describe('layout', () => {
  it.each(fixtures)(
    'matches igraph: $name',
    async ({ nodeCount, edges, iterations, positions }) => {
      const result = await runLayout({
        backend: 'js',
        edges: edgeList(nodeCount, edges),
        params: { ...original, iterations },
      })
      positions.flat().forEach((value, i) => {
        expect(result.positions[i]).toBeCloseTo(value, 5)
      })
    },
  )

  // Odd and even counts matter twice in the WASM kernel: it computes nodes in
  // pairs, and alternates between two sets of arrays.
  it.each([
    [fixtures[0], 7],
    [fixtures[0], 8],
    [fixtures[2], 7],
    [fixtures[2], 8],
  ])('is identical on WASM (case %#)', async (fixture, iterations) => {
    const run = (backend: 'js' | 'wasm') =>
      runLayout({
        backend,
        edges: edgeList(fixture.nodeCount, fixture.edges),
        params: { idealLength: 80, gravity: 0.5, iterations },
      })
    expect((await run('wasm')).positions).toEqual((await run('js')).positions)
  })

  it.each(['js', 'wasm'] as const)(
    'puts two linked nodes at the ideal length on %s',
    async (backend) => {
      const { positions } = await runLayout({
        backend,
        edges: edgeList(2, [[0, 1]]),
        params: { ...original, idealLength: 50, iterations: 300 },
      })
      const [x0, y0, x1, y1] = positions
      expect(Math.hypot(x0 - x1, y0 - y1)).toBeCloseTo(50, 1)
    },
  )

  // Repulsion 1 / d balances gravity on each node, g * d / 2.
  it.each(['js', 'wasm'] as const)(
    'holds unconnected nodes together with gravity on %s',
    async (backend) => {
      const { positions } = await runLayout({
        backend,
        edges: edgeList(2, []),
        params: { idealLength: 1, gravity: 0.5, iterations: 300 },
      })
      const [x0, y0, x1, y1] = positions
      expect(Math.hypot(x0 - x1, y0 - y1)).toBeCloseTo(2, 2)
    },
  )

  it.each(['js', 'wasm'] as const)(
    'handles a single node on %s',
    async (backend) => {
      const { positions } = await runLayout({
        backend,
        edges: edgeList(1, [[0, 0]]),
        params: { ...original, iterations: 3 },
      })
      expect([...positions].every(Number.isFinite)).toBe(true)
    },
  )

  it.each([
    [{ idealLength: 0 }, 'Ideal edge length'],
    [{ gravity: NaN }, 'Gravity'],
    [{ iterations: 1.5 }, 'Iterations'],
  ] satisfies Array<[Partial<LayoutParams>, string]>)(
    'rejects %o',
    async (invalid, message) => {
      const params = { ...original, iterations: 1, ...invalid }
      await expect(
        runLayout({ backend: 'js', edges: edgeList(1, []), params }),
      ).rejects.toThrow(message)
    },
  )
})
