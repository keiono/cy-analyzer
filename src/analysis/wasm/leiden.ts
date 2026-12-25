import {
  fieldLength,
  type LeidenSteps,
  runIterations,
  swapLevels,
  type Workspace,
  WORKSPACE_FIELDS,
} from '../leidenDriver'
import type { LeidenKernel } from '../types'
import { createHeap, getKernelModule, type HeapExports } from './module'

interface KernelExports extends HeapExports {
  leiden_start_moving(workspace: number, nodeCount: number): void
  leiden_move(
    workspace: number,
    nodeCount: number,
    resolution: number,
    limit: number,
  ): number
  leiden_start_refining(workspace: number, nodeCount: number): void
  leiden_weigh_cuts(workspace: number, first: number, last: number): void
  leiden_refine(
    workspace: number,
    first: number,
    last: number,
    resolution: number,
  ): void
  leiden_contract(
    workspace: number,
    nodeCount: number,
    firstLevelNodeCount: number,
  ): number
  leiden_aggregate(workspace: number, first: number, last: number): void
}

const createSteps = (
  kernels: KernelExports,
  nodeCount: number,
  arcCount: number,
): LeidenSteps => {
  const { reserve, commit } = createHeap(kernels)
  // The Workspace struct of leiden.rs: one 4-byte address per array.
  const tableAt = reserve(WORKSPACE_FIELDS.length * 4)
  const placed = WORKSPACE_FIELDS.map(([name, type, lengthName]) => {
    const length = fieldLength(lengthName, nodeCount, arcCount)
    return {
      name,
      type,
      length,
      address: reserve(length * (type === 'f64' ? 8 : 4)),
    }
  })
  const buffer = commit()
  const workspace = Object.fromEntries(
    placed.map(({ name, type, length, address }) => [
      name,
      type === 'f64'
        ? new Float64Array(buffer, address, length)
        : new Uint32Array(buffer, address, length),
    ]),
  ) as Workspace

  const table = new Uint32Array(buffer, tableAt, WORKSPACE_FIELDS.length)
  const writeTable = (): void =>
    WORKSPACE_FIELDS.forEach(([name], i) => {
      table[i] = workspace[name].byteOffset
    })
  writeTable()

  return {
    workspace,
    startMoving: (n) => kernels.leiden_start_moving(tableAt, n),
    move: (n, resolution, limit) =>
      kernels.leiden_move(tableAt, n, resolution, limit),
    startRefining: (n) => kernels.leiden_start_refining(tableAt, n),
    weighCuts: (first, last) => kernels.leiden_weigh_cuts(tableAt, first, last),
    refine: (first, last, resolution) =>
      kernels.leiden_refine(tableAt, first, last, resolution),
    contract: (n, firstLevelNodeCount) =>
      kernels.leiden_contract(tableAt, n, firstLevelNodeCount),
    aggregate: (first, last) => kernels.leiden_aggregate(tableAt, first, last),
    nextLevel() {
      swapLevels(workspace)
      writeTable()
    },
  }
}

export const leidenWasm: LeidenKernel = async (graph, params) => {
  const setupStart = performance.now()
  const module = await getKernelModule()
  const start = performance.now()

  // A fresh instance per run, for the reason given in pagerank.ts.
  const instance = await WebAssembly.instantiate(module)
  const kernels = instance.exports as unknown as KernelExports
  const steps = createSteps(kernels, graph.nodeCount, graph.targets.length)
  const result = runIterations(steps, graph, params)
  return {
    ...result,
    setupMs: start - setupStart,
    computeMs: performance.now() - start,
  }
}
