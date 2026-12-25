import { runLayout } from './runLayout'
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
const run = (request: AnalysisRequest): Promise<AnalysisResult> =>
  request.algorithm === 'pagerank' ? runPageRank(request) : runLayout(request)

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
  if (response.ok) {
    const { result } = response
    const values = 'ranks' in result ? result.ranks : result.positions
    transfer.push(values.buffer)
  }
  scope.postMessage(response, transfer)
}
