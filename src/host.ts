/**
 * Every read and write of the host's data goes through here, so a change in
 * the App API, which is still in beta, stays in one file.
 */
import type { ApiResult, ElementApi, IdType, TableApi } from 'cyweb/ApiTypes'

import type { Backend, EdgeList } from './analysis/types'

export interface IndexedNetwork {
  /** nodeIds[i] is the host's id of node i in `edges`. */
  nodeIds: IdType[]
  edges: EdgeList
}

/** The node table column each backend writes. */
export const RESULT_COLUMN: Record<Backend, string> = {
  js: 'pagerank_js',
  wasm: 'pagerank_wasm',
  webgpu: 'pagerank_webgpu',
}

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
  values: Float64Array,
): void => {
  const { columns } = unwrap(tableApi.getColumns(networkId, 'node'))
  if (!columns.some(({ name }) => name === column)) {
    unwrap(tableApi.createColumn(networkId, 'node', column, 'double', 0))
  }
  unwrap(
    tableApi.setValues(
      networkId,
      'node',
      nodeIds.map((id, i) => ({ id, column, value: values[i] })),
    ),
  )
}
