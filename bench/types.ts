import type { Backend } from '../src/analysis/types'

export type Algorithm = 'pagerank' | 'betweenness' | 'leiden'

/** What the page asks the worker to measure. */
export interface BenchRequest {
  algorithm: Algorithm
  /** Each graph has 2^scale nodes. */
  scales: number[]
}

export interface Measurement {
  /** Median time to compute, with copies to and from WASM or GPU memory. */
  medianMs: number
  runs: number
  /** Only for an algorithm that iterates until it converges. */
  iterations?: number
  /** Largest difference of any node's value from the TypeScript result. */
  maxDifference?: number
  /** Only for communities: higher is better. */
  modularity?: number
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
