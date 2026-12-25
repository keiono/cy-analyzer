import type { Backend } from '../src/analysis/types'

export interface Measurement {
  /** Median time to compute, with copies to and from WASM or GPU memory. */
  medianMs: number
  runs: number
  iterations: number
  /** Largest difference of any rank from the TypeScript result. */
  maxDifference: number
  detail?: string
}

export interface SizeResult {
  nodeCount: number
  edgeCount: number
  measurements: Record<Backend, Measurement | { failure: string }>
}

export type BenchMessage =
  | { kind: 'progress'; text: string }
  | { kind: 'result'; result: SizeResult }
  | { kind: 'done' }
  | { kind: 'failed'; message: string }
