/**
 * Every read and write of the host's data goes through here, so a change in
 * the App API, which is still in beta, stays in one file.
 */
import type {
  ApiResult,
  ElementApi,
  IdType,
  PositionRecord,
  TableApi,
  ViewportApi,
} from 'cyweb/ApiTypes'

import type { Backend, EdgeList } from './analysis/types'

export interface IndexedNetwork {
  /** nodeIds[i] is the host's id of node i in `edges`. */
  nodeIds: IdType[]
  edges: EdgeList
}

/** The node table column that a run writes. */
export const resultColumn = (
  algorithm: 'pagerank' | 'betweenness' | 'leiden',
  backend: Backend,
): string => `${algorithm}_${backend}`

const unwrap = <T>(result: ApiResult<T>): T => {
  if (!result.success) throw new Error(result.error.message)
  return result.data
}

/** Read a network and renumber its nodes 0..n-1. */
export const readNetwork = (
  elementApi: ElementApi,
  networkId: IdType,
): IndexedNetwork => {
  const { nodeIds } = unwrap(elementApi.getNodeIds(networkId))
  const { edges } = unwrap(elementApi.getEdges(networkId))

  const indexOf = new Map(nodeIds.map((id, index) => [id, index]))
  const toIndex = (id: IdType): number => {
    const index = indexOf.get(id)
    if (index === undefined) throw new Error(`An edge refers to node ${id}`)
    return index
  }

  const sources = new Uint32Array(edges.length)
  const targets = new Uint32Array(edges.length)
  edges.forEach(({ sourceId, targetId }, e) => {
    sources[e] = toIndex(sourceId)
    targets[e] = toIndex(targetId)
  })
  return { nodeIds, edges: { nodeCount: nodeIds.length, sources, targets } }
}

/** Write one value per node, creating the column when it is missing. */
export const writeNodeColumn = (
  tableApi: TableApi,
  networkId: IdType,
  column: string,
  nodeIds: IdType[],
  values: Float64Array | Uint32Array,
): void => {
  const type = values instanceof Uint32Array ? 'integer' : 'double'
  const { columns } = unwrap(tableApi.getColumns(networkId, 'node'))
  if (!columns.some(({ name }) => name === column)) {
    unwrap(tableApi.createColumn(networkId, 'node', column, type, 0))
  }
  unwrap(
    tableApi.setValues(
      networkId,
      'node',
      nodeIds.map((id, i) => ({ id, column, value: values[i] })),
    ),
  )
}

/**
 * Positions from before the first layout, per network. Moving nodes through the
 * App API is not recorded for undo, at least not in the version this app is
 * typed against, so without this a layout would destroy the user's arrangement.
 * Kept outside the panel, which the host unmounts when another tab is opened.
 */
const originalPositions = new Map<IdType, PositionRecord>()

/**
 * Move every node and fit the view. `positions` is x0, y0, x1, y1, ... in the
 * order of `nodeIds`. `restorePositions` takes it back.
 */
export const applyPositions = async (
  viewportApi: ViewportApi,
  networkId: IdType,
  nodeIds: IdType[],
  positions: Float64Array,
): Promise<void> => {
  if (!originalPositions.has(networkId)) {
    const current = unwrap(viewportApi.getNodePositions(networkId))
    originalPositions.set(networkId, current.positions)
  }
  const record: PositionRecord = {}
  nodeIds.forEach((id, i) => {
    record[id] = [positions[2 * i], positions[2 * i + 1]]
  })
  unwrap(viewportApi.updateNodePositions(networkId, record))
  unwrap(await viewportApi.fit(networkId))
}

export const canRestorePositions = (networkId: IdType): boolean =>
  originalPositions.has(networkId)

/** Put the nodes back where they were before the first `applyPositions`. */
export const restorePositions = async (
  viewportApi: ViewportApi,
  networkId: IdType,
): Promise<void> => {
  const original = originalPositions.get(networkId)
  if (original === undefined) return
  // The host rejects the whole update when one node has been deleted since.
  const { positions } = unwrap(viewportApi.getNodePositions(networkId))
  const remaining = Object.entries(original).filter(([id]) => id in positions)
  unwrap(
    viewportApi.updateNodePositions(networkId, Object.fromEntries(remaining)),
  )
  originalPositions.delete(networkId)
  unwrap(await viewportApi.fit(networkId))
}
