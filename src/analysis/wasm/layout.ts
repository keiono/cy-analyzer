import type { LayoutKernel } from '../types'
import { createHeap, getKernelModule, type HeapExports } from './module'

interface KernelExports extends HeapExports {
  layout(
    n: number,
    offsets: number,
    sources: number,
    x: number,
    y: number,
    nextX: number,
    nextY: number,
    gravity: number,
    iterations: number,
    initialTemperature: number,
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
  const xAt = reserve(n * 8)
  const yAt = reserve(n * 8)
  const nextXAt = reserve(n * 8)
  const nextYAt = reserve(n * 8)
  const offsetsAt = reserve((n + 1) * 4)
  const sourcesAt = reserve(sources.length * 4)

  const buffer = commit()
  const x = new Float64Array(buffer, xAt, n)
  const y = new Float64Array(buffer, yAt, n)
  for (let i = 0; i < n; i++) {
    x[i] = startAt[2 * i]
    y[i] = startAt[2 * i + 1]
  }
  new Uint32Array(buffer, offsetsAt, n + 1).set(offsets)
  new Uint32Array(buffer, sourcesAt, sources.length).set(sources)

  kernels.layout(
    n,
    offsetsAt,
    sourcesAt,
    xAt,
    yAt,
    nextXAt,
    nextYAt,
    params.gravity,
    params.iterations,
    params.initialTemperature,
  )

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
