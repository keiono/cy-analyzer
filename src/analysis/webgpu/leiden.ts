import { createStepsJs } from '../js/leiden'
import { MOVES, runLevels, seedRandom } from '../leidenDriver'
import { modularity } from '../partition'
import type { LeidenGraph, LeidenKernel } from '../types'
import { getGpuDevice } from './device'
import * as shaders from './leidenShaders'

const { BLOCK, WORKGROUP_SIZE } = shaders

/**
 * Below this many CSR entries a level is finished on the CPU. The levels shrink
 * quickly, and on a small one the GPU spends its time waiting for the next
 * command. The first level always runs on the GPU.
 */
const MIN_GPU_ARCS = 2 ** 16

/** Rounds submitted before the first look at how many nodes still move. */
const ROUNDS_PER_BATCH = 4
const MAX_BATCHES = 12
/** Rounds stop when fewer than this share of the nodes moved in the last one. */
const FEW_MOVES = 0.002

/** WGSL has 32-bit numbers, and the sum of all strengths must fit. */
const MAX_TOTAL_STRENGTH = 2 ** 32 - 1

const SHADERS = {
  sumCommunities: shaders.SUM_COMMUNITIES,
  pickCommunity: shaders.PICK_COMMUNITY,
  move: shaders.MOVE,
  startParts: shaders.START_PARTS,
  clearCuts: shaders.CLEAR_CUTS,
  weighCuts: shaders.WEIGH_CUTS,
  pickPart: shaders.PICK_PART,
  joinPart: shaders.JOIN_PART,
  flagParts: shaders.FLAG_PARTS,
  sumBlocks: shaders.SUM_BLOCKS,
  scanBlocks: shaders.SCAN_BLOCKS,
  contract: shaders.CONTRACT,
  mapMembership: shaders.MAP_MEMBERSHIP,
  collectArcs: shaders.COLLECT_ARCS,
  countArcs: shaders.COUNT_ARCS,
  writeArcs: shaders.WRITE_ARCS,
}
type Pipelines = Record<keyof typeof SHADERS, GPUComputePipeline>

let acquired: { device: GPUDevice; pipelines: Pipelines } | undefined

const getGpu = async (): Promise<{
  device: GPUDevice
  detail: string
  pipelines: Pipelines
}> => {
  const { device, detail } = await getGpuDevice()
  if (acquired?.device !== device) {
    const entries = await Promise.all(
      Object.entries(SHADERS).map(async ([label, code]) => [
        label,
        await device.createComputePipelineAsync({
          label,
          layout: 'auto',
          compute: { module: device.createShaderModule({ label, code }) },
        }),
      ]),
    )
    acquired = { device, pipelines: Object.fromEntries(entries) as Pipelines }
  }
  return { ...acquired, detail }
}

/** A graph on the GPU, with the community of each node. */
interface Level {
  nodeCount: number
  arcCount: number
  offsets: GPUBuffer
  arcs: GPUBuffer
  strengths: GPUBuffer
  community: GPUBuffer
}

/** Everything that runs on the GPU for one graph. */
const createGpuLeiden = (
  device: GPUDevice,
  pipelines: Pipelines,
  graph: LeidenGraph,
  resolution: number,
  seed: number,
) => {
  const { STORAGE, UNIFORM, COPY_SRC, COPY_DST, MAP_READ } = GPUBufferUsage
  const firstCount = graph.nodeCount
  const buffers = new Set<GPUBuffer>()
  const createBuffer = (
    numbers: number,
    usage = STORAGE | COPY_SRC | COPY_DST,
  ): GPUBuffer => {
    const buffer = device.createBuffer({ size: numbers * 4, usage })
    buffers.add(buffer)
    return buffer
  }
  const upload = (
    data: Uint32Array<ArrayBuffer>,
    usage?: number,
  ): GPUBuffer => {
    const buffer = createBuffer(data.length, usage)
    device.queue.writeBuffer(buffer, 0, data)
    return buffer
  }
  const destroy = (buffer: GPUBuffer): void => {
    buffer.destroy()
    buffers.delete(buffer)
  }

  const arcs = new Uint32Array(2 * graph.targets.length)
  graph.targets.forEach((target, k) => {
    arcs[2 * k] = target
    arcs[2 * k + 1] = graph.weights[k]
  })
  const firstLevel = {
    nodeCount: firstCount,
    arcCount: graph.targets.length,
    offsets: upload(new Uint32Array(graph.offsets)),
    arcs: upload(arcs),
    strengths: upload(Uint32Array.from(graph.strengths)),
  }
  // Two places of two numbers per CSR entry. Shared by all levels.
  const table = createBuffer(4 * firstLevel.arcCount)
  const moved = createBuffer(1)

  // Never repeats within a run, so no two rounds toss the same coins.
  let round = Math.imul(seed + 1, 0x9e3779b9) >>> 0

  /** Records the steps of one level. Buffers made for it end with it. */
  const createRecorder = (nodeCount: number) => {
    let encoder = device.createCommandEncoder()
    const params = (): GPUBuffer => {
      round = (round + 1) >>> 0
      const data = new ArrayBuffer(16)
      new Uint32Array(data).set([nodeCount, 0, round])
      new Float32Array(data)[1] = resolution
      return upload(new Uint32Array(data), UNIFORM | COPY_DST)
    }
    const dispatch = (
      name: keyof Pipelines,
      bindings: GPUBuffer[],
      items: number,
    ): void => {
      const pass = encoder.beginComputePass()
      pass.setPipeline(pipelines[name])
      pass.setBindGroup(
        0,
        device.createBindGroup({
          layout: pipelines[name].getBindGroupLayout(0),
          entries: bindings.map((buffer, binding) => ({
            binding,
            resource: { buffer },
          })),
        }),
      )
      pass.dispatchWorkgroups(Math.ceil(items / WORKGROUP_SIZE))
      pass.end()
    }
    /** Replace each number by the sum of all before it. */
    const prefixSum = (values: GPUBuffer): void => {
      const count = values.size / 4
      const blocks = Math.ceil(count / BLOCK)
      const totals = createBuffer(blocks)
      // The only block starts at 0, which is what a new buffer holds.
      if (blocks > 1) {
        dispatch('sumBlocks', [values, totals], blocks)
        prefixSum(totals)
      }
      dispatch('scanBlocks', [values, totals], blocks)
    }
    return {
      /** For each node of this level. */
      each: (name: keyof Pipelines, bindings: GPUBuffer[]): void =>
        dispatch(name, [params(), ...bindings], nodeCount),
      dispatch,
      prefixSum,
      clear: (buffer: GPUBuffer, numbers = buffer.size / 4): void =>
        encoder.clearBuffer(buffer, 0, numbers * 4),
      copy: (
        from: GPUBuffer,
        index: number,
        to: GPUBuffer,
        at: number,
        numbers = 1,
      ): void =>
        encoder.copyBufferToBuffer(from, index * 4, to, at * 4, numbers * 4),
      submit(): void {
        device.queue.submit([encoder.finish()])
        encoder = device.createCommandEncoder()
      },
    }
  }
  type Recorder = ReturnType<typeof createRecorder>

  /** Submit what is recorded, with a copy of these ranges, and wait for it. */
  const read = async (
    recorder: Recorder,
    parts: Array<[buffer: GPUBuffer, index: number, numbers: number]>,
  ): Promise<Uint32Array[]> => {
    const total = parts.reduce((sum, [, , numbers]) => sum + numbers, 0)
    const staging = createBuffer(total, MAP_READ | COPY_DST)
    let at = 0
    for (const [buffer, index, numbers] of parts) {
      if (numbers > 0) recorder.copy(buffer, index, staging, at, numbers)
      at += numbers
    }
    recorder.submit()
    await staging.mapAsync(GPUMapMode.READ)
    const all = new Uint32Array(staging.getMappedRange()).slice()
    destroy(staging)
    at = 0
    return parts.map(([, , numbers]) => all.subarray(at, (at += numbers)))
  }

  /** Repeat a round until few nodes move. Returns the number of moves. */
  const repeat = async (
    recorder: Recorder,
    nodeCount: number,
    recordRound: () => void,
  ): Promise<number> => {
    const history = createBuffer(ROUNDS_PER_BATCH)
    let moves = 0
    for (let batch = 0; batch < MAX_BATCHES; batch++) {
      for (let i = 0; i < ROUNDS_PER_BATCH; i++) {
        recorder.clear(moved)
        recordRound()
        recorder.copy(moved, 0, history, i)
      }
      const [counts] = await read(recorder, [[history, 0, ROUNDS_PER_BATCH]])
      moves += counts.reduce((sum, count) => sum + count, 0)
      if (counts[ROUNDS_PER_BATCH - 1] <= nodeCount * FEW_MOVES) break
    }
    return moves
  }

  /** Move, refine and aggregate once. */
  const runLevel = async (
    level: Level,
    membership: GPUBuffer,
  ): Promise<{ next: Level; moves: number }> => {
    const { nodeCount: n, arcCount, offsets, arcs, strengths, community } = level
    const recorder = createRecorder(n)
    const { each, dispatch, prefixSum, clear } = recorder

    // Community numbers stay those of the first level on all levels.
    const total = createBuffer(firstCount)
    const picked = createBuffer(n)
    const isActive = upload(new Uint32Array(n).fill(1))
    each('sumCommunities', [strengths, community, total])
    const moves = await repeat(recorder, n, () => {
      each('pickCommunity', [
        offsets,
        arcs,
        strengths,
        community,
        total,
        picked,
        isActive,
        table,
      ])
      each('move', [
        offsets,
        arcs,
        strengths,
        community,
        total,
        picked,
        isActive,
        moved,
      ])
    })

    const refined = createBuffer(n)
    const parts = createBuffer(3 * n)
    each('startParts', [strengths, refined, parts])
    await repeat(recorder, n, () => {
      each('clearCuts', [parts])
      each('weighCuts', [offsets, arcs, community, refined, parts])
      each('pickPart', [
        offsets,
        arcs,
        community,
        total,
        refined,
        parts,
        picked,
        table,
      ])
      each('joinPart', [strengths, picked, refined, parts, moved])
    })

    // One more than there are numbers, so that the last one is the total.
    const newIndex = createBuffer(n + 1)
    each('flagParts', [parts, newIndex])
    prefixSum(newIndex)

    // How large the next level is, is not known yet. It is not larger than this
    // one, and rows past its end stay empty.
    const rows = createBuffer(n + 1)
    const next = {
      offsets: createBuffer(n + 1),
      arcs: createBuffer(2 * arcCount),
      strengths: createBuffer(n),
      community: createBuffer(n),
    }
    each('contract', [
      offsets,
      community,
      refined,
      parts,
      newIndex,
      next.strengths,
      next.community,
      rows,
    ])
    prefixSum(rows)
    dispatch('mapMembership', [refined, newIndex, membership], firstCount)
    clear(table, 4 * arcCount)
    each('collectArcs', [offsets, arcs, refined, newIndex, rows, table])
    each('countArcs', [rows, table, next.offsets])
    prefixSum(next.offsets)
    each('writeArcs', [rows, table, next.offsets, next.arcs])

    const [[nextCount], [nextArcCount]] = await read(recorder, [
      [newIndex, n, 1],
      [next.offsets, n, 1],
    ])
    return {
      next: { ...next, nodeCount: nextCount, arcCount: nextArcCount },
      moves,
    }
  }

  return {
    /**
     * One iteration, from the given partition. The levels on the GPU move
     * nodes in parallel, which does not always end in a stable partition. The
     * CPU takes over from there on the last levels, which also ensures that
     * the communities are connected.
     */
    async iterate(
      start: Uint32Array,
    ): Promise<{ communities: Uint32Array; moves: number }> {
      const before = new Set(buffers)
      const membership = upload(
        Uint32Array.from({ length: firstCount }, (_, i) => i),
      )
      let level: Level = {
        ...firstLevel,
        community: upload(new Uint32Array(start)),
      }
      let moves = 0
      let previousCount: number
      do {
        previousCount = level.nodeCount
        const result = await runLevel(level, membership)
        level = result.next
        moves += result.moves
      } while (
        level.arcCount >= MIN_GPU_ARCS &&
        // Hardly shrinking: it would go on like this for many levels.
        level.nodeCount < 0.9 * previousCount
      )

      const { nodeCount: n, arcCount } = level
      const [offsets, arcs, strengths, community, nodeOf] = await read(
        createRecorder(n),
        [
          [level.offsets, 0, n + 1],
          [level.arcs, 0, 2 * arcCount],
          [level.strengths, 0, n],
          [level.community, 0, n],
          [membership, 0, firstCount],
        ],
      )
      for (const buffer of buffers) if (!before.has(buffer)) destroy(buffer)

      const steps = createStepsJs(n, arcCount)
      const { workspace } = steps
      workspace.offsets.set(offsets)
      for (let k = 0; k < arcCount; k++) {
        workspace.targets[k] = arcs[2 * k]
        workspace.weights[k] = arcs[2 * k + 1]
      }
      workspace.strengths.set(strengths)
      // The steps need community numbers below the number of nodes.
      const numbers = new Map<number, number>()
      community.forEach((c, i) => {
        if (!numbers.has(c)) numbers.set(c, numbers.size)
        workspace.community[i] = numbers.get(c) as number
      })
      round = (round + 1) >>> 0
      seedRandom(workspace, round)
      runLevels(steps, n, resolution)

      return {
        communities: nodeOf.map((node) => workspace.membership[node]),
        moves: moves + workspace.state[MOVES],
      }
    },
    destroy(): void {
      for (const buffer of buffers) buffer.destroy()
    },
  }
}

/**
 * Leiden on the GPU. The algorithm of the paper moves one node at a time, each
 * knowing where all others are. Here many nodes move at the same time, so this
 * is a variant, and it finds other communities than the other backends.
 */
export const leidenWebGpu: LeidenKernel = async (graph, params) => {
  const setupStart = performance.now()
  const { device, detail, pipelines } = await getGpu()
  const start = performance.now()
  const { nodeCount: n, targets, strengths } = graph
  const { resolution, iterations, seed } = params

  const totalStrength = strengths.reduce((sum, s) => sum + s, 0)
  // The hash table has 16 bytes per CSR entry, and a part 12 per node.
  const largest = Math.max(targets.length * 16, n * 12)
  if (
    largest > device.limits.maxStorageBufferBindingSize ||
    largest > device.limits.maxBufferSize ||
    n > WORKGROUP_SIZE * device.limits.maxComputeWorkgroupsPerDimension ||
    totalStrength > MAX_TOTAL_STRENGTH
  ) {
    throw new Error('The network is too large for this GPU')
  }

  let communities = Uint32Array.from({ length: n }, (_, i) => i)
  let done = 0
  // A graph without edges is finished, and a GPU buffer cannot be empty.
  if (targets.length > 0) {
    device.pushErrorScope('validation')
    device.pushErrorScope('out-of-memory')
    const gpu = createGpuLeiden(device, pipelines, graph, resolution, seed)
    try {
      const quality = (partition: Uint32Array): number =>
        modularity(graph, partition, resolution * totalStrength)
      let best = quality(communities)
      while (done < iterations) {
        const result = await gpu.iterate(communities)
        done++
        // Moving in parallel can also make a partition worse.
        const reached = quality(result.communities)
        if (reached <= best) break
        best = reached
        communities = new Uint32Array(result.communities)
        if (result.moves === 0) break
      }
    } finally {
      gpu.destroy()
      const failures = await Promise.all([
        device.popErrorScope(),
        device.popErrorScope(),
      ])
      const failure = failures.find((candidate) => candidate !== null)
      if (failure) throw new Error(`WebGPU: ${failure.message}`)
    }
  }

  return {
    communities,
    iterations: done,
    setupMs: start - setupStart,
    computeMs: performance.now() - start,
    detail,
  }
}
