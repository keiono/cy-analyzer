import type { InCsr, KernelResult, PageRankParams } from '../types'
import { KERNELS_WASM_BASE64 } from './kernels.generated'

interface KernelExports {
  memory: WebAssembly.Memory
  __heap_base: WebAssembly.Global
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

const WASM_PAGE_BYTES = 65536

let compiled: Promise<WebAssembly.Module> | undefined

const compile = (): Promise<WebAssembly.Module> =>
  WebAssembly.compile(
    Uint8Array.from(atob(KERNELS_WASM_BASE64), (c) => c.charCodeAt(0)),
  )

export const pageRankWasm = async (
  graph: InCsr,
  params: PageRankParams,
): Promise<KernelResult> => {
  const setupStart = performance.now()
  compiled ??= compile()
  const module = await compiled
  const start = performance.now()

  // A fresh instance per run: linear memory never shrinks, so reusing one
  // would hold on to the memory of the largest graph seen so far.
  const instance = await WebAssembly.instantiate(module)
  const kernels = instance.exports as unknown as KernelExports
  const { memory } = kernels
  const { nodeCount: n, offsets, sources, inverseOutDegree } = graph

  let end = kernels.__heap_base.value as number
  const reserve = (bytes: number): number => {
    const address = Math.ceil(end / 8) * 8
    end = address + bytes
    return address
  }
  const errorAt = reserve(8)
  const inverseAt = reserve(n * 8)
  const rankAt = reserve(n * 8)
  const nextAt = reserve(n * 8)
  const contributionAt = reserve(n * 8)
  const offsetsAt = reserve((n + 1) * 4)
  const sourcesAt = reserve(sources.length * 4)

  const missing = end - memory.buffer.byteLength
  if (missing > 0) memory.grow(Math.ceil(missing / WASM_PAGE_BYTES))

  // Views are created after grow(), which detaches the previous buffer.
  const { buffer } = memory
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
