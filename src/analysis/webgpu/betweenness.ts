import type { BetweennessKernel } from '../types'
import {
  BACKWARD,
  FORWARD,
  NODES_PER_ROW,
  SOURCES_PER_WORKGROUP,
  START,
  SUM,
  TOO_MANY_PATHS,
} from './betweennessShader'
import { getGpuDevice } from './device'

/**
 * Edges looked at in one submission, at most. The GPU cannot draw the screen
 * during a submission. One level of a batch is the smallest piece of work, so
 * this also limits how many sources a batch has.
 *
 * Batches should be as large as that allows. The edges of one node are read one
 * after another, so every level waits for the node with the most edges, and
 * smaller batches mean more levels in total.
 */
const EDGES_PER_SUBMISSION = 2 ** 28

/**
 * Nodes times sources in a batch, at most. Each takes 12 bytes, so this is
 * 384 MiB. It matters for networks with few edges per node.
 */
const CELLS_PER_BATCH = 2 ** 25

/** More sources than this per batch gain little and take memory. */
const MAX_BATCH_WIDTH = 1024

/**
 * Batches in flight. Two keep the GPU busy while the result of the previous one
 * is read, without a long queue to work off after the run is cancelled.
 */
const BATCHES_IN_FLIGHT = 2

/** Levels to search before anything is known about the graph. */
const FIRST_DEPTH = 8

interface Pipelines {
  start: GPUComputePipeline
  forward: GPUComputePipeline
  backward: GPUComputePipeline
  sum: GPUComputePipeline
}

let acquired: { device: GPUDevice; pipelines: Pipelines } | undefined

const createPipelines = async (device: GPUDevice): Promise<Pipelines> => {
  const { COMPUTE } = GPUShaderStage
  /** The bindings a step uses. A stage can have only 8 storage buffers. */
  const pipeline = (
    label: string,
    code: string,
    bindings: number[],
  ): Promise<GPUComputePipeline> => {
    const layout = device.createBindGroupLayout({
      label,
      entries: bindings.map((binding) => ({
        binding,
        visibility: COMPUTE,
        buffer: BUFFER_LAYOUTS[binding],
      })),
    })
    return device.createComputePipelineAsync({
      label,
      layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
      compute: { module: device.createShaderModule({ label, code }) },
    })
  }
  const [start, forward, backward, sum] = await Promise.all([
    pipeline('start', START, STEP_BINDINGS.start),
    pipeline('forward', FORWARD, STEP_BINDINGS.forward),
    pipeline('backward', BACKWARD, STEP_BINDINGS.backward),
    pipeline('sum', SUM, STEP_BINDINGS.sum),
  ])
  return { start, forward, backward, sum }
}

/** By binding number: see COMMON in betweennessShader.ts. */
const BUFFER_LAYOUTS: GPUBufferBindingLayout[] = [
  { type: 'uniform' },
  { type: 'uniform', hasDynamicOffset: true },
  { type: 'read-only-storage' },
  { type: 'read-only-storage' },
  { type: 'storage' },
  { type: 'storage' },
  { type: 'storage' },
  { type: 'storage' },
  { type: 'read-only-storage' },
  { type: 'storage' },
]

const STEP_BINDINGS: Record<keyof Pipelines, number[]> = {
  start: [0, 4, 5, 8],
  forward: [0, 1, 2, 3, 4, 5, 7],
  backward: [0, 1, 2, 3, 4, 5, 6],
  sum: [0, 4, 5, 9],
}

const getGpu = async (): Promise<{
  device: GPUDevice
  detail: string
  pipelines: Pipelines
}> => {
  const { device, detail } = await getGpuDevice()
  if (acquired?.device !== device) {
    acquired = { device, pipelines: await createPipelines(device) }
  }
  return { ...acquired, detail }
}

/**
 * Betweenness on the GPU: the same algorithm as the other backends, for many
 * sources at once and one level of the search at a time.
 *
 * On every level all nodes are looked at, not only those the search has just
 * reached. That suits networks where a few steps lead anywhere, and is slow on
 * long chains and grids.
 *
 * WGSL has no 64-bit floats, so a batch is computed in single precision. The
 * batches are added up here, in double precision.
 */
export const betweennessWebGpu: BetweennessKernel = async (graph) => {
  const setupStart = performance.now()
  const { device, detail, pipelines } = await getGpu()
  const start = performance.now()
  const { nodeCount: n, inOffsets, inSources, outOffsets, outTargets } = graph
  const { limits } = device

  const scores = new Float64Array(n)
  // No path starts at a node without out-edges.
  const sources = Uint32Array.from({ length: n }, (_, v) => v).filter(
    (v) => outOffsets[v + 1] > outOffsets[v],
  )

  // Looking at a node costs about as much as looking at an edge.
  const edgesPerSource = n + inSources.length
  const widthLimit = Math.min(
    MAX_BATCH_WIDTH,
    sources.length,
    EDGES_PER_SUBMISSION / edgesPerSource,
    CELLS_PER_BATCH / n,
  )
  const width =
    SOURCES_PER_WORKGROUP *
    Math.max(1, Math.floor(widthLimit / SOURCES_PER_WORKGROUP))
  const levelsPerSubmission = Math.max(
    1,
    Math.floor(EDGES_PER_SUBMISSION / (width * edgesPerSource)),
  )

  const largest = Math.max(n * width * 4, inSources.byteLength)
  if (
    largest > limits.maxStorageBufferBindingSize ||
    largest > limits.maxBufferSize ||
    n > NODES_PER_ROW * limits.maxComputeWorkgroupsPerDimension
  ) {
    throw new Error('The network is too large for this GPU')
  }

  const buffers: GPUBuffer[] = []
  const createBuffer = (size: number, usage: number): GPUBuffer => {
    const buffer = device.createBuffer({ size, usage })
    buffers.push(buffer)
    return buffer
  }
  const upload = (data: Uint32Array<ArrayBuffer>): GPUBuffer => {
    const buffer = createBuffer(
      // A binding cannot be empty, and a graph without edges has none.
      Math.max(data.byteLength, 4),
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    )
    device.queue.writeBuffer(buffer, 0, data)
    return buffer
  }

  device.pushErrorScope('validation')
  device.pushErrorScope('out-of-memory')
  try {
    const { STORAGE, UNIFORM, COPY_SRC, COPY_DST, MAP_READ } = GPUBufferUsage
    const inOffsetsBuffer = upload(new Uint32Array(inOffsets))
    const inSourcesBuffer = upload(new Uint32Array(inSources))
    // The same arrays in an undirected graph.
    const outOffsetsBuffer =
      outOffsets === inOffsets
        ? inOffsetsBuffer
        : upload(new Uint32Array(outOffsets))
    const outTargetsBuffer =
      outTargets === inSources
        ? inSourcesBuffer
        : upload(new Uint32Array(outTargets))
    const sourcesBuffer = upload(sources)

    const batchBuffer = createBuffer(16, UNIFORM | COPY_DST)
    const distance = createBuffer(n * width * 4, STORAGE)
    const paths = createBuffer(n * width * 4, STORAGE)
    const share = createBuffer(n * width * 4, STORAGE)
    const status = createBuffer(4, STORAGE | COPY_SRC | COPY_DST)
    const sums = createBuffer(n * 4, STORAGE | COPY_SRC)

    // Slot i holds the number i, for the dispatch of level i.
    const stride = limits.minUniformBufferOffsetAlignment
    const createLevels = (depth: number) => {
      const values = new Uint32Array(((depth + 1) * stride) / 4)
      for (let i = 0; i <= depth; i++) values[(i * stride) / 4] = i
      const levels = createBuffer(values.byteLength, UNIFORM | COPY_DST)
      device.queue.writeBuffer(levels, 0, values)

      const bindGroup = (
        step: keyof Pipelines,
        offsets: GPUBuffer,
        neighbours: GPUBuffer,
      ): GPUBindGroup => {
        const resources: GPUBufferBinding[] = [
          { buffer: batchBuffer },
          { buffer: levels, size: 4 },
          { buffer: offsets },
          { buffer: neighbours },
          { buffer: distance },
          { buffer: paths },
          { buffer: share },
          { buffer: status },
          { buffer: sourcesBuffer },
          { buffer: sums },
        ]
        return device.createBindGroup({
          layout: pipelines[step].getBindGroupLayout(0),
          entries: STEP_BINDINGS[step].map((binding) => ({
            binding,
            resource: resources[binding],
          })),
        })
      }
      return {
        depth,
        start: bindGroup('start', inOffsetsBuffer, inSourcesBuffer),
        forward: bindGroup('forward', inOffsetsBuffer, inSourcesBuffer),
        backward: bindGroup('backward', outOffsetsBuffer, outTargetsBuffer),
        sum: bindGroup('sum', inOffsetsBuffer, inSourcesBuffer),
      }
    }
    let levels = createLevels(FIRST_DEPTH)

    /**
     * Queue the whole computation for one batch, searching `depth` levels. How
     * many are needed is known only afterwards, and waiting for it in the
     * middle would leave the GPU idle.
     */
    const submitBatch = (
      first: number,
      depth: number,
      output: GPUBuffer,
    ): void => {
      device.queue.writeBuffer(
        batchBuffer,
        0,
        new Uint32Array([n, width, first]),
      )
      device.queue.writeBuffer(status, 0, new Uint32Array([0]))

      let encoder = device.createCommandEncoder()
      let recorded = 0
      const record = (step: 'start' | 'forward' | 'backward', level: number) => {
        if (recorded === levelsPerSubmission) {
          device.queue.submit([encoder.finish()])
          encoder = device.createCommandEncoder()
          recorded = 0
        }
        const pass = encoder.beginComputePass()
        pass.setPipeline(pipelines[step])
        pass.setBindGroup(
          0,
          levels[step],
          step === 'start' ? [] : [level * stride],
        )
        pass.dispatchWorkgroups(
          Math.min(n, NODES_PER_ROW),
          Math.ceil(n / NODES_PER_ROW),
          width / SOURCES_PER_WORKGROUP,
        )
        pass.end()
        recorded++
      }
      record('start', 0)
      for (let level = 1; level <= depth; level++) record('forward', level)
      for (let level = depth; level >= 1; level--) record('backward', level)

      const pass = encoder.beginComputePass()
      pass.setPipeline(pipelines.sum)
      pass.setBindGroup(0, levels.sum)
      pass.dispatchWorkgroups(Math.ceil(n / SOURCES_PER_WORKGROUP))
      pass.end()
      encoder.copyBufferToBuffer(status, 0, output, 0, 4)
      encoder.copyBufferToBuffer(sums, 0, output, 4, n * 4)
      device.queue.submit([encoder.finish()])
    }

    interface InFlight {
      first: number
      depth: number
      output: GPUBuffer
      mapped: Promise<undefined>
    }
    const inFlight: InFlight[] = []
    const freeOutputs = Array.from({ length: BATCHES_IN_FLIGHT }, () =>
      createBuffer(4 + n * 4, MAP_READ | COPY_DST),
    )
    const waiting: number[] = []
    for (let first = 0; first < sources.length; first += width) {
      waiting.push(first)
    }
    waiting.reverse()

    let depth = FIRST_DEPTH
    let deepest = 0
    while (waiting.length > 0 || inFlight.length > 0) {
      const output = waiting.length > 0 ? freeOutputs.pop() : undefined
      if (output !== undefined) {
        const first = waiting.pop() as number
        if (depth > levels.depth) levels = createLevels(depth)
        submitBatch(first, depth, output)
        const mapped = output.mapAsync(GPUMapMode.READ)
        // Awaited below, unless an earlier batch fails and ends the run.
        mapped.catch(() => undefined)
        inFlight.push({ first, depth, output, mapped })
        continue
      }

      const done = inFlight.shift() as InFlight
      await done.mapped
      const data = done.output.getMappedRange()
      const [reached] = new Uint32Array(data, 0, 1)
      if (reached === TOO_MANY_PATHS) {
        throw new Error(
          'The network has too many shortest paths for 32-bit numbers',
        )
      }
      deepest = Math.max(deepest, reached)
      if (reached === done.depth) {
        // The search may not have been finished. Do this batch again, deeper.
        waiting.push(done.first)
        depth = Math.max(depth, 2 * done.depth)
      } else {
        const batchSums = new Float32Array(data, 4, n)
        for (let v = 0; v < n; v++) scores[v] += batchSums[v]
        // One level more than needed so far, to see that it was enough.
        depth = deepest + 1
      }
      done.output.unmap()
      freeOutputs.push(done.output)
    }

    return {
      scores,
      setupMs: start - setupStart,
      computeMs: performance.now() - start,
      detail,
    }
  } finally {
    for (const buffer of buffers) buffer.destroy()
    const failures = await Promise.all([
      device.popErrorScope(),
      device.popErrorScope(),
    ])
    const failure = failures.find((candidate) => candidate !== null)
    if (failure) throw new Error(`WebGPU: ${failure.message}`)
  }
}
