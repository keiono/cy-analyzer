import { describe, expect, it } from 'vitest'

import { createRmatGraph, EDGE_FACTOR } from '../bench/rmat'

describe('createRmatGraph', () => {
  const graph = createRmatGraph(10)

  it('has the size asked for', () => {
    expect(graph.nodeCount).toBe(1024)
    expect(graph.sources).toHaveLength(1024 * EDGE_FACTOR)
    expect(Math.max(...graph.sources, ...graph.targets)).toBeLessThan(1024)
  })

  it('is the same on every run', () => {
    expect(createRmatGraph(10)).toEqual(graph)
  })

  it('has hubs', () => {
    const degree = new Uint32Array(graph.nodeCount)
    for (const node of graph.sources) degree[node]++
    expect(Math.max(...degree)).toBeGreaterThan(10 * EDGE_FACTOR)
  })
})
