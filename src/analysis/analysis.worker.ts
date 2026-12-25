import { runBetweenness } from './runBetweenness'
import { runLayout } from './runLayout'
import { runLeiden } from './runLeiden'
import { runPageRank } from './run'
import type {
  AnalysisRequest,
  AnalysisResponse,
  AnalysisResult,
} from './types'

// The project compiles against the DOM library, where `self` is a Window. The
// WebWorker library cannot be added: the two declare the same globals.
interface WorkerScope {
  onmessage: (event: MessageEvent<{ id: number; request: AnalysisRequest }>) => void
  postMessage(message: AnalysisResponse, transfer: Transferable[]): void
}
const run = (request: AnalysisRequest): Promise<AnalysisResult> => {
  switch (request.algorithm) {
    case 'pagerank':
      return runPageRank(request)
    case 'layout':
      return runLayout(request)
    case 'betweenness':
      return runBetweenness(request)
    case 'leiden':
      return runLeiden(request)
  }
}

/** The array in a result, which is handed over instead of copied. */
const valuesOf = (result: AnalysisResult): Float64Array | Uint32Array => {
  if ('ranks' in result) return result.ranks
  if ('communities' in result) return result.communities
  return 'scores' in result ? result.scores : result.positions
}

const scope = self as unknown as WorkerScope

scope.onmessage = async ({ data: { id, request } }) => {
  let response: AnalysisResponse
  try {
    response = { id, ok: true, result: await run(request) }
  } catch (cause) {
    const message = cause instanceof Error ? cause.message : String(cause)
    response = { id, ok: false, message }
  }
  const transfer: Transferable[] = []
  if (response.ok) transfer.push(valuesOf(response.result).buffer)
  scope.postMessage(response, transfer)
}
