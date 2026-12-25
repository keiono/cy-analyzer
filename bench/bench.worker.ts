import { BACKENDS, type Backend } from '../src/analysis/types'
import { CREATE_GRAPH, PREPARE, type Run } from './algorithms'
import type {
  BenchMessage,
  BenchRequest,
  Measurement,
  SizeResult,
} from './types'

const MIN_RUNS = 3
const MAX_RUNS = 15
/** Stop repeating a measurement after this long, once MIN_RUNS are done. */
const TIME_BUDGET_MS = 1000
/** A run that takes this long is not repeated: warming up hardly matters. */
const LONG_RUN_MS = 5000

const post = (message: BenchMessage): void => self.postMessage(message)

const median = (values: number[]): number => {
  const sorted = [...values].sort((a, b) => a - b)
  const middle = sorted.length >> 1
  return sorted.length % 2 === 1
    ? sorted[middle]
    : (sorted[middle - 1] + sorted[middle]) / 2
}

const maxDifference = (a: Float64Array, b: Float64Array): number => {
  let max = 0
  for (let i = 0; i < a.length; i++) max = Math.max(max, Math.abs(a[i] - b[i]))
  return max
}

const measure = async (
  run: () => Promise<Run>,
  reference: Float64Array | undefined,
): Promise<{ measurement: Measurement; values?: Float64Array }> => {
  // Not timed, unless it is long: it compiles code and wakes the GPU.
  const warmUp = await run()

  const times: number[] = []
  if (warmUp.computeMs >= LONG_RUN_MS) times.push(warmUp.computeMs)
  const start = performance.now()
  while (
    warmUp.computeMs < LONG_RUN_MS &&
    (times.length < MIN_RUNS ||
      (times.length < MAX_RUNS && performance.now() - start < TIME_BUDGET_MS))
  ) {
    times.push((await run()).computeMs)
  }

  const { values } = warmUp
  const measurement = {
    medianMs: median(times),
    runs: times.length,
    iterations: warmUp.iterations,
    maxDifference: values && maxDifference(values, reference ?? values),
    modularity: warmUp.modularity,
    detail: warmUp.detail,
  }
  return { measurement, values }
}

const run = async ({ algorithm, scales }: BenchRequest): Promise<void> => {
  for (const scale of scales) {
    const size = `${(2 ** scale).toLocaleString('en')} nodes`
    post({ kind: 'progress', text: `${size}: creating the graph` })
    const edges = CREATE_GRAPH[algorithm](scale)
    const runOn = PREPARE[algorithm](edges)
    // TypeScript is measured first, and the others are compared with it.
    let reference: Float64Array | undefined

    const measurements = {} as SizeResult['measurements']
    for (const backend of BACKENDS) {
      post({ kind: 'progress', text: `${size}: ${backend}` })
      try {
        const { measurement, values } = await measure(
          () => runOn(backend),
          reference,
        )
        measurements[backend] = measurement
        reference ??= values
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

self.onmessage = ({ data }: MessageEvent<BenchRequest>) => {
  run(data).then(
    () => post({ kind: 'done' }),
    (cause: unknown) => post({ kind: 'failed', message: String(cause) }),
  )
}
