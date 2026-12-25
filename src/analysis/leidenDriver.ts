/**
 * The part of Leiden that TypeScript and WebAssembly share: which step follows
 * which. The steps themselves, where the time goes, are in js/leiden.ts
 * and in wasm/src/leiden.rs. The WebGPU backend finishes with this, too.
 *
 * Traag, Waltman & van Eck (2019), https://doi.org/10.1038/s41598-019-41695-z
 */
import type { LeidenGraph, LeidenKernelParams } from './types'

/**
 * Every array the steps work on, for a graph of n nodes and `arcs` CSR entries.
 * They are allocated once: no level of the algorithm needs more than the first.
 * The order is that of `Workspace` in leiden.rs.
 */
export const WORKSPACE_FIELDS = [
  // The graph at the current level, and where the next level is built.
  ['weights', 'f64', 'arcs'],
  ['nextWeights', 'f64', 'arcs'],
  ['strengths', 'f64', 'nodes'],
  ['nextStrengths', 'f64', 'nodes'],
  // Per community, per refined community, and scratch per neighbour.
  ['communityStrength', 'f64', 'nodes'],
  ['refinedStrength', 'f64', 'nodes'],
  ['refinedCut', 'f64', 'nodes'],
  ['neighborWeight', 'f64', 'nodes'],
  ['chance', 'f64', 'nodes'],
  ['offsets', 'u32', 'offsets'],
  ['nextOffsets', 'u32', 'offsets'],
  ['targets', 'u32', 'arcs'],
  ['nextTargets', 'u32', 'arcs'],
  ['community', 'u32', 'nodes'],
  ['communitySize', 'u32', 'nodes'],
  ['emptyCommunities', 'u32', 'nodes'],
  ['refined', 'u32', 'nodes'],
  ['refinedSize', 'u32', 'nodes'],
  ['queue', 'u32', 'nodes'],
  ['isQueued', 'u32', 'nodes'],
  ['neighbors', 'u32', 'nodes'],
  ['newIndex', 'u32', 'nodes'],
  ['memberOffsets', 'u32', 'offsets'],
  ['members', 'u32', 'nodes'],
  // Which node of the current level each node of the first one is part of.
  ['membership', 'u32', 'nodes'],
  ['state', 'u32', 'state'],
] as const

type Field = (typeof WORKSPACE_FIELDS)[number]
export type Workspace = {
  -readonly [F in Field as F[0]]: F[1] extends 'f64' ? Float64Array : Uint32Array
}

/** Indices into `state`. The order is that of the constants in leiden.rs. */
export const HEAD = 0
export const QUEUE_LENGTH = 1
export const EMPTY_COUNT = 2
export const RANDOM = 3
export const MOVES = 4
const STATE_LENGTH = 5

export const fieldLength = (
  length: Field[2],
  nodeCount: number,
  arcCount: number,
): number =>
  ({
    nodes: nodeCount,
    offsets: nodeCount + 1,
    arcs: arcCount,
    state: STATE_LENGTH,
  })[length]

/**
 * `resolution` below is that of the parameters divided by the total strength,
 * so that merging two sets with strengths a and b, joined by edges of weight w,
 * gains `w - resolution * a * b`.
 *
 * Steps over a range are called again and again with a small one. A browser
 * starts WebAssembly with slow code, and switches only between calls.
 */
export interface LeidenSteps {
  workspace: Workspace
  /** Sum up the communities and put all nodes in the queue, shuffled. */
  startMoving(nodeCount: number): void
  /** Take up to `limit` nodes from the queue. Returns how many are left. */
  move(nodeCount: number, resolution: number, limit: number): number
  /** Make each node a refined community, and shuffle the queue. */
  startRefining(nodeCount: number): void
  /** Weigh the edges from each node to the rest of its community. */
  weighCuts(first: number, last: number): void
  /** Merge the nodes at these places in the queue, within their community. */
  refine(first: number, last: number, resolution: number): void
  /** Number the refined communities. Returns how many there are. */
  contract(nodeCount: number, firstLevelNodeCount: number): number
  /** Build the CSR rows of these refined communities. */
  aggregate(first: number, last: number): void
  /** The arrays of the next level take the place of the current ones. */
  nextLevel(): void
}

/** Exchange the two sets of arrays that hold a level. */
export const swapLevels = (workspace: Workspace): void => {
  const { offsets, targets, weights, strengths } = workspace
  workspace.offsets = workspace.nextOffsets
  workspace.targets = workspace.nextTargets
  workspace.weights = workspace.nextWeights
  workspace.strengths = workspace.nextStrengths
  workspace.nextOffsets = offsets
  workspace.nextTargets = targets
  workspace.nextWeights = weights
  workspace.nextStrengths = strengths
}

const NODES_PER_CALL = 1024

const inRanges = (
  count: number,
  step: (first: number, last: number) => void,
): void => {
  for (let first = 0; first < count; first += NODES_PER_CALL) {
    step(first, Math.min(first + NODES_PER_CALL, count))
  }
}

export const seedRandom = ({ state }: Workspace, seed: number): void => {
  // The generator must not start at 0, and nearby seeds should differ.
  state[RANDOM] = Math.imul(seed + 1, 0x9e3779b9) || 1
}

/**
 * One iteration of Leiden on the graph and the partition in the workspace.
 * Afterwards `membership` is the new partition, numbered from 0 without gaps.
 *
 * Every community is connected: it is a single node of the last level, and
 * refining only ever merges along edges.
 */
export const runLevels = (
  steps: LeidenSteps,
  firstLevelNodeCount: number,
  resolution: number,
): void => {
  const { workspace } = steps
  const { membership, state } = workspace
  for (let i = 0; i < firstLevelNodeCount; i++) membership[i] = i

  let nodeCount = firstLevelNodeCount
  for (;;) {
    steps.startMoving(nodeCount)
    while (steps.move(nodeCount, resolution, NODES_PER_CALL) > 0);
    // As many communities as nodes: each is one node, and nothing can merge.
    if (state[EMPTY_COUNT] === 0) return

    steps.startRefining(nodeCount)
    inRanges(nodeCount, steps.weighCuts)
    inRanges(nodeCount, (first, last) => steps.refine(first, last, resolution))
    const count = steps.contract(nodeCount, firstLevelNodeCount)
    // No merge gained anything. Since no node gains by leaving its community
    // either, the communities are worth exactly as much as their single nodes.
    if (count === nodeCount) return

    inRanges(count, steps.aggregate)
    steps.nextLevel()
    nodeCount = count
  }
}

/** Run Leiden from single nodes. Returns the partition and the iterations. */
export const runIterations = (
  steps: LeidenSteps,
  graph: LeidenGraph,
  { resolution, iterations, seed }: LeidenKernelParams,
): { communities: Uint32Array; iterations: number } => {
  const { workspace } = steps
  const { nodeCount } = graph
  const { state } = workspace
  seedRandom(workspace, seed)
  for (let i = 0; i < nodeCount; i++) workspace.membership[i] = i

  let done = 0
  while (done < iterations) {
    workspace.offsets.set(graph.offsets)
    workspace.targets.set(graph.targets)
    workspace.weights.set(graph.weights)
    workspace.strengths.set(graph.strengths)
    workspace.community.set(workspace.membership)
    state[MOVES] = 0
    runLevels(steps, nodeCount, resolution)
    done++
    // Nothing moved at any level, so another iteration has little to find.
    if (state[MOVES] === 0) break
  }
  return { communities: workspace.membership.slice(), iterations: done }
}
