import type { LayoutKernel } from '../types'
import { createHeap, getKernelModule, type HeapExports } from './module'

interface KernelExports extends HeapExports {
  layout_step(
    n: number,
    offsets: number,
    sources: number,
    x: number,
    y: number,
    nextX: number,
    nextY: number,
    gravity: number,
    temperature: number,
  ): void
}

export const layoutWasm: LayoutKernel = async (graph, startAt, params) => {
  const setupStart = performance.now()
  const module = await getKernelModule()
  const start = performance.now()

  // A fresh instance per run, for the reason given in pagerank.ts.
  const instance = await WebAssembly.instantiate(module)
  const kernels = instance.exports as unknown as KernelExports
  const { nodeCount: n, offsets, sources } = graph

  const { reserve, commit } = createHeap(kernels)
  // Positions alternate between two pairs of arrays.
  const phases = [0, 1].map(() => ({ x: reserve(n * 8), y: reserve(n * 8) }))
  const offsetsAt = reserve((n + 1) * 4)
  const sourcesAt = reserve(sources.length * 4)

  const buffer = commit()
  const views = phases.map(({ x, y }) => ({
    x: new Float64Array(buffer, x, n),
    y: new Float64Array(buffer, y, n),
  }))
  for (let i = 0; i < n; i++) {
    views[0].x[i] = startAt[2 * i]
    views[0].y[i] = startAt[2 * i + 1]
  }
  new Uint32Array(buffer, offsetsAt, n + 1).set(offsets)
  new Uint32Array(buffer, sourcesAt, sources.length).set(sources)

  // One call per iteration: see the comment on layout_step in lib.rs.
  const { gravity, iterations, initialTemperature } = params
  for (let iteration = 0; iteration < iterations; iteration++) {
    const from = phases[iteration % 2]
    const to = phases[1 - (iteration % 2)]
    kernels.layout_step(
      n,
      offsetsAt,
      sourcesAt,
      from.x,
      from.y,
      to.x,
      to.y,
      gravity,
      initialTemperature * (1 - iteration / iterations),
    )
  }

  const { x, y } = views[iterations % 2]
  const positions = new Float64Array(2 * n)
  for (let i = 0; i < n; i++) {
    positions[2 * i] = x[i]
    positions[2 * i + 1] = y[i]
  }
  return {
    positions,
    setupMs: start - setupStart,
    computeMs: performance.now() - start,
  }
}
