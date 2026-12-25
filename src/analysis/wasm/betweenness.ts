import type { BetweennessKernel } from '../types'
import { createHeap, getKernelModule, type HeapExports } from './module'

interface KernelExports extends HeapExports {
  betweenness_source(
    n: number,
    offsets: number,
    targets: number,
    source: number,
    distance: number,
    paths: number,
    share: number,
    queue: number,
    scores: number,
  ): void
}

export const betweennessWasm: BetweennessKernel = async (graph) => {
  const setupStart = performance.now()
  const module = await getKernelModule()
  const start = performance.now()

  // A fresh instance per run, for the reason given in pagerank.ts.
  const instance = await WebAssembly.instantiate(module)
  const kernels = instance.exports as unknown as KernelExports
  const { nodeCount: n, outOffsets, outTargets } = graph

  const { reserve, commit } = createHeap(kernels)
  const scoresAt = reserve(n * 8)
  const pathsAt = reserve(n * 8)
  const shareAt = reserve(n * 8)
  const distanceAt = reserve(n * 4)
  const queueAt = reserve(n * 4)
  const offsetsAt = reserve((n + 1) * 4)
  const targetsAt = reserve(outTargets.length * 4)

  const buffer = commit()
  // The other arrays start as zeros, like all WebAssembly memory.
  new Uint32Array(buffer, distanceAt, n).fill(0xffffffff)
  new Uint32Array(buffer, offsetsAt, n + 1).set(outOffsets)
  new Uint32Array(buffer, targetsAt, outTargets.length).set(outTargets)

  // One call per source: see the comment on betweenness_source in lib.rs.
  for (let source = 0; source < n; source++) {
    kernels.betweenness_source(
      n,
      offsetsAt,
      targetsAt,
      source,
      distanceAt,
      pathsAt,
      shareAt,
      queueAt,
      scoresAt,
    )
  }

  return {
    scores: new Float64Array(buffer, scoresAt, n).slice(),
    setupMs: start - setupStart,
    computeMs: performance.now() - start,
  }
}
