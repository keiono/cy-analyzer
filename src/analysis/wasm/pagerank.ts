import type { InCsr, KernelResult, PageRankParams } from '../types'
import { createHeap, getKernelModule, type HeapExports } from './module'

interface KernelExports extends HeapExports {
  pagerank(
    n: number,
    offsets: number,
    sources: number,
    inverseOutDegree: number,
    rank: number,
    next: number,
    contribution: number,
    damping: number,
    tolerance: number,
    maxIterations: number,
    errorOut: number,
  ): number
}

export const pageRankWasm = async (
  graph: InCsr,
  params: PageRankParams,
): Promise<KernelResult> => {
  const setupStart = performance.now()
  const module = await getKernelModule()
  const start = performance.now()

  // A fresh instance per run: linear memory never shrinks, so reusing one
  // would hold on to the memory of the largest graph seen so far.
  const instance = await WebAssembly.instantiate(module)
  const kernels = instance.exports as unknown as KernelExports
  const { nodeCount: n, offsets, sources, inverseOutDegree } = graph

  const { reserve, commit } = createHeap(kernels)
  const errorAt = reserve(8)
  const inverseAt = reserve(n * 8)
  const rankAt = reserve(n * 8)
  const nextAt = reserve(n * 8)
  const contributionAt = reserve(n * 8)
  const offsetsAt = reserve((n + 1) * 4)
  const sourcesAt = reserve(sources.length * 4)

  const buffer = commit()
  new Float64Array(buffer, inverseAt, n).set(inverseOutDegree)
  new Float64Array(buffer, rankAt, n).fill(1 / n)
  new Uint32Array(buffer, offsetsAt, n + 1).set(offsets)
  new Uint32Array(buffer, sourcesAt, sources.length).set(sources)

  const iterations = kernels.pagerank(
    n,
    offsetsAt,
    sourcesAt,
    inverseAt,
    rankAt,
    nextAt,
    contributionAt,
    params.damping,
    params.tolerance,
    params.maxIterations,
    errorAt,
  )

  return {
    ranks: new Float64Array(buffer, rankAt, n).slice(),
    iterations,
    error: new Float64Array(buffer, errorAt, 1)[0],
    setupMs: start - setupStart,
    computeMs: performance.now() - start,
  }
}
