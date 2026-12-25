import { createAnalysisWorker } from './createWorker'
import type {
  AnalysisRequest,
  AnalysisResponse,
  PageRankResult,
} from './types'

interface Pending {
  resolve: (result: PageRankResult) => void
  reject: (cause: Error) => void
}

/** Thrown by a run that was stopped with `disposeAnalysisClient`. */
export class AnalysisCancelledError extends Error {
  constructor() {
    super('The analysis was cancelled')
    this.name = 'AnalysisCancelledError'
  }
}

// One worker, started on first use and kept, so that the compiled WASM module
// and the GPU device are reused.
let starting: Promise<Worker> | undefined
let nextId = 0
const pending = new Map<number, Pending>()

const stop = (cause: Error): void => {
  void starting?.then(
    (worker) => worker.terminate(),
    () => undefined,
  )
  starting = undefined
  for (const { reject } of pending.values()) reject(cause)
  pending.clear()
}

const start = async (): Promise<Worker> => {
  const worker = await createAnalysisWorker()
  worker.onmessage = ({ data }: MessageEvent<AnalysisResponse>) => {
    const run = pending.get(data.id)
    pending.delete(data.id)
    if (data.ok) run?.resolve(data.result)
    else run?.reject(new Error(data.message))
  }
  worker.onerror = (event) => {
    stop(new Error(event.message || 'The analysis worker could not start'))
  }
  return worker
}

/** Run PageRank in the worker. The page stays responsive whatever the backend. */
export const runInWorker = (
  request: Omit<AnalysisRequest, 'id' | 'algorithm'>,
): Promise<PageRankResult> =>
  new Promise((resolve, reject) => {
    const id = nextId++
    pending.set(id, { resolve, reject })
    starting ??= start()
    starting.then(
      (worker) => {
        // Cancelled while the worker was still starting.
        if (!pending.has(id)) return
        const message: AnalysisRequest = { ...request, id, algorithm: 'pagerank' }
        // Copied, not transferred: a comparison sends the same edges again.
        worker.postMessage(message)
      },
      (cause: unknown) => stop(new Error(`Worker: ${String(cause)}`)),
    )
  })

/**
 * Stop the worker and reject every run in progress. A kernel does not yield
 * while it computes, so ending its thread is the only way to cancel it. The
 * next run starts a new worker.
 */
export const disposeAnalysisClient = (): void => {
  stop(new AnalysisCancelledError())
}
