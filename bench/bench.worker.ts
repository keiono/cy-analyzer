import { buildInCsr } from '../src/analysis/csr'
import { PAGERANK_KERNELS } from '../src/analysis/run'
import {
  BACKENDS,
  type Backend,
  type InCsr,
  type PageRankParams,
} from '../src/analysis/types'
import { createRmatGraph } from './rmat'
import type { BenchMessage, Measurement, SizeResult } from './types'

// The panel's defaults, so a time here is the time a user would see.
const PARAMS: PageRankParams = {
  damping: 0.85,
  tolerance: 1e-6,
  maxIterations: 100,
  directed: false,
}
const MIN_RUNS = 3
const MAX_RUNS = 15
/** Stop repeating a measurement after this long, once MIN_RUNS are done. */
const TIME_BUDGET_MS = 1000

const post = (message: BenchMessage): void => self.postMessage(message)

const median = (values: number[]): number => {
  const sorted = [...values].sort((a, b) => a - b)
  const middle = sorted.length >> 1
  return sorted.length % 2 === 1
    ? sorted[middle]
    : (sorted[middle - 1] + sorted[middle]) / 2
}

const measure = async (
  backend: Backend,
  graph: InCsr,
  reference: Float64Array,
): Promise<Measurement> => {
  const kernel = PAGERANK_KERNELS[backend]
  // Not timed: it compiles code and wakes the GPU.
  const warmUp = await kernel(graph, PARAMS)

  const times: number[] = []
  const start = performance.now()
  while (
    times.length < MIN_RUNS ||
    (times.length < MAX_RUNS && performance.now() - start < TIME_BUDGET_MS)
  ) {
    times.push((await kernel(graph, PARAMS)).computeMs)
  }

  let maxDifference = 0
  for (let i = 0; i < reference.length; i++) {
    const difference = Math.abs(warmUp.ranks[i] - reference[i])
    if (difference > maxDifference) maxDifference = difference
  }
  return {
    medianMs: median(times),
    runs: times.length,
    iterations: warmUp.iterations,
    maxDifference,
    detail: warmUp.detail,
  }
}

const run = async (scales: number[]): Promise<void> => {
  for (const scale of scales) {
    const size = `${(2 ** scale).toLocaleString('en')} nodes`
    post({ kind: 'progress', text: `${size}: creating the graph` })
    const edges = createRmatGraph(scale)
    const graph = buildInCsr(edges, PARAMS.directed)
    const reference = (await PAGERANK_KERNELS.js(graph, PARAMS)).ranks

    const measurements = {} as SizeResult['measurements']
    for (const backend of BACKENDS) {
      post({ kind: 'progress', text: `${size}: ${backend}` })
      try {
        measurements[backend] = await measure(backend, graph, reference)
      } catch (cause) {
        measurements[backend] = {
          failure: cause instanceof Error ? cause.message : String(cause),
        }
      }
    }
    post({
      kind: 'result',
      result: {
        nodeCount: edges.nodeCount,
        edgeCount: edges.sources.length,
        measurements,
      },
    })
  }
}

self.onmessage = ({ data }: MessageEvent<number[]>) => {
  run(data).then(
    () => post({ kind: 'done' }),
    (cause: unknown) => post({ kind: 'failed', message: String(cause) }),
  )
}
