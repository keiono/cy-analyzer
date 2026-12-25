import { runPageRank } from './run'
import type { AnalysisRequest, AnalysisResponse } from './types'

// The project compiles against the DOM library, where `self` is a Window. The
// WebWorker library cannot be added: the two declare the same globals.
interface WorkerScope {
  onmessage: (event: MessageEvent<AnalysisRequest>) => void
  postMessage(message: AnalysisResponse, transfer: Transferable[]): void
}
const scope = self as unknown as WorkerScope

scope.onmessage = async ({ data }) => {
  let response: AnalysisResponse
  try {
    response = { id: data.id, ok: true, result: await runPageRank(data) }
  } catch (cause) {
    const message = cause instanceof Error ? cause.message : String(cause)
    response = { id: data.id, ok: false, message }
  }
  scope.postMessage(
    response,
    response.ok ? [response.result.ranks.buffer] : [],
  )
}
