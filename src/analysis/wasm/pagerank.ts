import type { InCsr, KernelResult, PageRankParams } from '../types'
import { createHeap, getKernelModule, type HeapExports } from './module'

interface KernelExports extends HeapExports {
  pagerank_step(
    n: number,
    offsets: number,
    sources: number,
    inverseOutDegree: number,
    rank: number,
    next: number,
    contribution: number,
    damping: number,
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
  const inverseAt = reserve(n * 8)
  // The ranks alternate between two arrays.
  const ranksAt = [reserve(n * 8), reserve(n * 8)]
  const contributionAt = reserve(n * 8)
  const offsetsAt = reserve((n + 1) * 4)
  const sourcesAt = reserve(sources.length * 4)

  const buffer = commit()
  new Float64Array(buffer, inverseAt, n).set(inverseOutDegree)
  new Float64Array(buffer, ranksAt[0], n).fill(1 / n)
  new Uint32Array(buffer, offsetsAt, n + 1).set(offsets)
  new Uint32Array(buffer, sourcesAt, sources.length).set(sources)

  // One call per iteration: see the comment on pagerank_step in lib.rs.
  const { damping, tolerance, maxIterations } = params
  let iterations = 0
  let error = Infinity
  while (iterations < maxIterations && error >= tolerance) {
    error = kernels.pagerank_step(
      n,
      offsetsAt,
      sourcesAt,
      inverseAt,
      ranksAt[iterations % 2],
      ranksAt[1 - (iterations % 2)],
      contributionAt,
      damping,
    )
    iterations++
  }

  return {
    ranks: new Float64Array(buffer, ranksAt[iterations % 2], n).slice(),
    iterations,
    error,
    setupMs: start - setupStart,
    computeMs: performance.now() - start,
  }
}
