import {
  EMPTY_COUNT,
  fieldLength,
  HEAD,
  type LeidenSteps,
  MOVES,
  QUEUE_LENGTH,
  RANDOM,
  runIterations,
  swapLevels,
  type Workspace,
  WORKSPACE_FIELDS,
} from '../leidenDriver'
import type { LeidenKernel } from '../types'

/** The next 32 random bits (xorshift32). */
const random = (state: Uint32Array): number => {
  let x = state[RANDOM]
  x ^= x << 13
  x ^= x >>> 17
  x ^= x << 5
  state[RANDOM] = x
  return x >>> 0
}

const shuffleNodes = (
  queue: Uint32Array,
  state: Uint32Array,
  nodeCount: number,
): void => {
  for (let i = 0; i < nodeCount; i++) queue[i] = i
  for (let i = nodeCount - 1; i > 0; i--) {
    const j = random(state) % (i + 1)
    const swap = queue[i]
    queue[i] = queue[j]
    queue[j] = swap
  }
}

/**
 * A move must gain more than this. Edges weigh at least 1, so it is far below
 * any real gain, and above what rounding can make up, which could otherwise
 * keep nodes going round in circles.
 */
const MIN_GAIN = 1e-9

/**
 * Randomness of the refinement, theta in the paper: a merge is chosen with a
 * probability proportional to exp(gain / theta). 0.01 is also igraph's default.
 */
export const THETA = 0.01

/**
 * exp(x) for x <= 0, as (1 + x / 1024) ^ 1024. Math.exp may round differently
 * from one browser to the next, and Rust has none without its standard library.
 * This is exact enough to weigh a choice, and the same everywhere.
 */
const exp = (x: number): number => {
  let y = Math.max(0, 1 + x / 1024)
  for (let i = 0; i < 10; i++) y *= y
  return y
}

const createWorkspace = (nodeCount: number, arcCount: number): Workspace =>
  Object.fromEntries(
    WORKSPACE_FIELDS.map(([name, type, length]) => {
      const size = fieldLength(length, nodeCount, arcCount)
      return [
        name,
        type === 'f64' ? new Float64Array(size) : new Uint32Array(size),
      ]
    }),
  ) as Workspace

export const createStepsJs = (
  capacity: number,
  arcCount: number,
): LeidenSteps => {
  const workspace = createWorkspace(capacity, arcCount)
  return {
    workspace,

    startMoving(nodeCount) {
      const {
        strengths,
        community,
        communityStrength,
        communitySize,
        emptyCommunities,
        queue,
        isQueued,
        state,
      } = workspace
      communityStrength.fill(0, 0, nodeCount)
      communitySize.fill(0, 0, nodeCount)
      for (let v = 0; v < nodeCount; v++) {
        communityStrength[community[v]] += strengths[v]
        communitySize[community[v]]++
      }
      let empty = 0
      for (let c = 0; c < nodeCount; c++) {
        if (communitySize[c] === 0) emptyCommunities[empty++] = c
      }
      state[EMPTY_COUNT] = empty

      shuffleNodes(queue, state, nodeCount)
      isQueued.fill(1, 0, nodeCount)
      state[HEAD] = 0
      state[QUEUE_LENGTH] = nodeCount
    },

    move(nodeCount, resolution, limit) {
      const {
        offsets,
        targets,
        weights,
        strengths,
        community,
        communityStrength,
        communitySize,
        emptyCommunities,
        queue,
        isQueued,
        neighborWeight,
        neighbors,
        state,
      } = workspace
      let head = state[HEAD]
      let length = state[QUEUE_LENGTH]
      let empty = state[EMPTY_COUNT]

      for (let taken = 0; taken < limit && length > 0; taken++) {
        const v = queue[head]
        head = head + 1 === nodeCount ? 0 : head + 1
        length--
        isQueued[v] = 0

        // Take the node out of its community, then look for the best one.
        const old = community[v]
        const strength = strengths[v]
        communityStrength[old] -= strength
        communitySize[old]--

        const first = offsets[v]
        const last = offsets[v + 1]
        let found = 0
        for (let k = first; k < last; k++) {
          const c = community[targets[k]]
          // Every weight is above 0, so 0 means not seen yet.
          if (neighborWeight[c] === 0) neighbors[found++] = c
          neighborWeight[c] += weights[k]
        }
        const scale = resolution * strength
        let best = old
        let bestGain = neighborWeight[old] - scale * communityStrength[old]
        for (let i = 0; i < found; i++) {
          const c = neighbors[i]
          const gain = neighborWeight[c] - scale * communityStrength[c]
          if (gain > bestGain + MIN_GAIN) {
            best = c
            bestGain = gain
          }
          neighborWeight[c] = 0
        }
        // Being alone gains 0. A node that is alone already stays.
        if (bestGain < -MIN_GAIN) best = emptyCommunities[--empty]

        communityStrength[best] += strength
        communitySize[best]++
        if (best === old) continue

        if (communitySize[old] === 0) emptyCommunities[empty++] = old
        community[v] = best
        state[MOVES]++
        for (let k = first; k < last; k++) {
          const u = targets[k]
          if (isQueued[u] === 0 && community[u] !== best) {
            const tail = head + length
            queue[tail >= nodeCount ? tail - nodeCount : tail] = u
            isQueued[u] = 1
            length++
          }
        }
      }

      state[HEAD] = head
      state[QUEUE_LENGTH] = length
      state[EMPTY_COUNT] = empty
      return length
    },

    startRefining(nodeCount) {
      const { strengths, refined, refinedSize, refinedStrength, queue, state } =
        workspace
      for (let v = 0; v < nodeCount; v++) {
        refined[v] = v
        refinedSize[v] = 1
        refinedStrength[v] = strengths[v]
      }
      shuffleNodes(queue, state, nodeCount)
    },

    weighCuts(first, last) {
      const { offsets, targets, weights, community, refinedCut } = workspace
      for (let v = first; v < last; v++) {
        const c = community[v]
        let cut = 0
        for (let k = offsets[v]; k < offsets[v + 1]; k++) {
          if (community[targets[k]] === c) cut += weights[k]
        }
        refinedCut[v] = cut
      }
    },

    refine(first, last, resolution) {
      const {
        offsets,
        targets,
        weights,
        strengths,
        community,
        communityStrength,
        refined,
        refinedSize,
        refinedStrength,
        refinedCut,
        queue,
        neighborWeight,
        neighbors,
        chance,
        state,
      } = workspace

      for (let i = first; i < last; i++) {
        const v = queue[i]
        // Only a node that is still alone may move, and only one that is well
        // connected to the rest of its community.
        if (refinedSize[refined[v]] !== 1) continue
        const c = community[v]
        const total = communityStrength[c]
        const strength = strengths[v]
        const scale = resolution * strength
        if (refinedCut[v] < scale * (total - strength)) continue

        let found = 0
        for (let k = offsets[v]; k < offsets[v + 1]; k++) {
          const u = targets[k]
          if (community[u] !== c) continue
          const r = refined[u]
          if (neighborWeight[r] === 0) neighbors[found++] = r
          neighborWeight[r] += weights[k]
        }

        let bestGain = 0
        for (let j = 0; j < found; j++) {
          const r = neighbors[j]
          const s = refinedStrength[r]
          const isWellConnected =
            refinedCut[r] >= resolution * s * (total - s)
          const gain = isWellConnected ? neighborWeight[r] - scale * s : -1
          chance[j] = gain
          if (gain > bestGain) bestGain = gain
        }
        // Staying alone gains 0. Unlike in the paper, it is a choice only if no
        // merge gains more. Otherwise chance could leave every node alone, and
        // runLevels() would drop a community that is worth keeping.
        const alone = bestGain > 0 ? 0 : 1
        let sum = alone
        for (let j = 0; j < found; j++) {
          chance[j] = chance[j] < 0 ? 0 : exp((chance[j] - bestGain) / THETA)
          sum += chance[j]
        }

        let left = (random(state) / 4294967296) * sum - alone
        let chosen = v
        let weight = 0
        for (let j = 0; j < found; j++) {
          const r = neighbors[j]
          if (left >= 0 && chance[j] > 0) {
            chosen = r
            weight = neighborWeight[r]
            left -= chance[j]
          }
          neighborWeight[r] = 0
        }
        if (chosen === v) continue

        refined[v] = chosen
        refinedSize[v] = 0
        refinedSize[chosen]++
        refinedStrength[chosen] += strength
        refinedCut[chosen] += refinedCut[v] - 2 * weight
      }
    },

    contract(nodeCount, firstLevelNodeCount) {
      const {
        nextStrengths,
        nextOffsets,
        community,
        communitySize,
        refined,
        refinedSize,
        refinedStrength,
        newIndex,
        memberOffsets,
        members,
        membership,
      } = workspace

      // A refined community has the number of one of its nodes.
      let count = 0
      let start = 0
      for (let r = 0; r < nodeCount; r++) {
        if (refinedSize[r] === 0) continue
        newIndex[r] = count
        nextStrengths[count] = refinedStrength[r]
        memberOffsets[count] = start
        start += refinedSize[r]
        // In place: r is never below count. Nothing reads the old values again.
        community[count] = community[r]
        count++
      }
      memberOffsets[count] = start

      for (let v = 0; v < nodeCount; v++) {
        members[memberOffsets[newIndex[refined[v]]]++] = v
      }
      // Filling a row moved its offset to the start of the next row.
      for (let i = count; i > 0; i--) memberOffsets[i] = memberOffsets[i - 1]
      memberOffsets[0] = 0

      for (let i = 0; i < firstLevelNodeCount; i++) {
        membership[i] = newIndex[refined[membership[i]]]
      }

      // Number the communities below `count`. Sizes are not needed any more.
      communitySize.fill(0, 0, nodeCount)
      let communities = 0
      for (let i = 0; i < count; i++) {
        const c = community[i]
        if (communitySize[c] === 0) communitySize[c] = ++communities
        community[i] = communitySize[c] - 1
      }
      nextOffsets[0] = 0
      return count
    },

    aggregate(first, last) {
      const {
        offsets,
        targets,
        weights,
        nextOffsets,
        nextTargets,
        nextWeights,
        refined,
        newIndex,
        memberOffsets,
        members,
        neighborWeight,
        neighbors,
      } = workspace
      let end = nextOffsets[first]
      for (let i = first; i < last; i++) {
        let found = 0
        for (let m = memberOffsets[i]; m < memberOffsets[i + 1]; m++) {
          const v = members[m]
          for (let k = offsets[v]; k < offsets[v + 1]; k++) {
            const j = newIndex[refined[targets[k]]]
            // Edges inside do not change any gain. The strength counts them.
            if (j === i) continue
            if (neighborWeight[j] === 0) neighbors[found++] = j
            neighborWeight[j] += weights[k]
          }
        }
        for (let k = 0; k < found; k++) {
          const j = neighbors[k]
          nextTargets[end] = j
          nextWeights[end] = neighborWeight[j]
          neighborWeight[j] = 0
          end++
        }
        nextOffsets[i + 1] = end
      }
    },

    nextLevel() {
      swapLevels(workspace)
    },
  }
}

export const leidenJs: LeidenKernel = (graph, params) => {
  const start = performance.now()
  const steps = createStepsJs(graph.nodeCount, graph.targets.length)
  const result = runIterations(steps, graph, params)
  return { ...result, setupMs: 0, computeMs: performance.now() - start }
}
