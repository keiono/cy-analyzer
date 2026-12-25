import type { InCsr, KernelResult, PageRankParams } from '../types'
import {
  CONTRIBUTE,
  GATHER,
  REDUCE_DANGLING,
  REDUCE_ERROR,
  REDUCE_SUM,
  REDUCTION_FACTOR,
  WORKGROUP_SIZE,
} from './shaders'

/**
 * Iterations submitted before the first read of the error. A read stalls until
 * the GPU is idle, which costs far more than an iteration on a small graph.
 */
const FIRST_BATCH = 8
const MAX_BATCH = 32

/**
 * Iterations still needed to reach the tolerance. The error of a power
 * iteration shrinks by a nearly constant factor each time, so the factor seen
 * over the last batch predicts the rest. A wrong guess only costs another read
 * or a few extra iterations.
 */
export const estimateRemaining = (
  errors: ArrayLike<number>,
  tolerance: number,
): number => {
  const last = errors[errors.length - 1]
  // Over half the batch: the first few iterations shrink faster than the rest.
  const span = errors.length >> 1
  if (span === 0) return 1
  const factor = (last / errors[errors.length - 1 - span]) ** (1 / span)
  // Not shrinking, which rounding causes near the limit of single precision.
  if (!(factor < 1)) return FIRST_BATCH
  return Math.max(1, Math.ceil(Math.log(tolerance / last) / Math.log(factor)))
}

interface Gpu {
  device: GPUDevice
  detail: string
  contribute: GPUComputePipeline
  gather: GPUComputePipeline
  reduceDangling: GPUComputePipeline
  reduceError: GPUComputePipeline
  reduceSum: GPUComputePipeline
}

/** One dispatch, ready to be recorded into a pass. */
interface Step {
  pipeline: GPUComputePipeline
  bindGroup: GPUBindGroup
  workgroups: number
}

let acquired: Promise<Gpu> | undefined

const acquireGpu = async (): Promise<Gpu> => {
  // Typed as always present, but missing in browsers without WebGPU and on
  // pages that are not a secure context.
  const gpu = navigator.gpu as GPU | undefined
  if (gpu === undefined) {
    throw new Error('WebGPU is not available in this browser')
  }
  const adapter = await gpu.requestAdapter({
    powerPreference: 'high-performance',
  })
  if (adapter === null) throw new Error('No WebGPU adapter was found')

  // The default limits stop at 128 MiB per binding, about 33 million edges.
  const device = await adapter.requestDevice({
    requiredLimits: {
      maxBufferSize: adapter.limits.maxBufferSize,
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
    },
  })
  void device.lost.then(() => {
    acquired = undefined
  })

  const pipeline = (label: string, code: string): Promise<GPUComputePipeline> =>
    device.createComputePipelineAsync({
      label,
      layout: 'auto',
      compute: { module: device.createShaderModule({ label, code }) },
    })
  const [contribute, gather, reduceDangling, reduceError, reduceSum] =
    await Promise.all([
      pipeline('contribute', CONTRIBUTE),
      pipeline('gather', GATHER),
      pipeline('reduceDangling', REDUCE_DANGLING),
      pipeline('reduceError', REDUCE_ERROR),
      pipeline('reduceSum', REDUCE_SUM),
    ])

  const { vendor, architecture, description } = adapter.info
  const detail =
    description || [vendor, architecture].filter(Boolean).join(' ')
  return {
    device,
    detail,
    contribute,
    gather,
    reduceDangling,
    reduceError,
    reduceSum,
  }
}

const getGpu = async (): Promise<Gpu> => {
  acquired ??= acquireGpu()
  try {
    return await acquired
  } catch (cause) {
    // Do not remember a failure: the GPU can come back.
    acquired = undefined
    throw cause
  }
}

/**
 * PageRank on the GPU, with the same recurrence as the other backends.
 *
 * WGSL has no 64-bit floats, so this runs in single precision. Rounding can
 * keep the change per iteration around 1e-7, so a tolerance below that may
 * never be reached and the run then goes on to maxIterations.
 */
export const pageRankWebGpu = async (
  graph: InCsr,
  params: PageRankParams,
): Promise<KernelResult> => {
  const setupStart = performance.now()
  const gpu = await getGpu()
  const start = performance.now()
  const { device } = gpu
  const { nodeCount: n, offsets, sources, inverseOutDegree } = graph

  const largest = Math.max(offsets.byteLength, sources.byteLength)
  if (largest > device.limits.maxStorageBufferBindingSize) {
    throw new Error('The network is too large for this GPU')
  }
  if (
    Math.ceil(n / WORKGROUP_SIZE) >
    device.limits.maxComputeWorkgroupsPerDimension
  ) {
    throw new Error('The network has too many nodes for this GPU')
  }

  const buffers: GPUBuffer[] = []
  const createBuffer = (size: number, usage: number): GPUBuffer => {
    const buffer = device.createBuffer({ size, usage })
    buffers.push(buffer)
    return buffer
  }
  const upload = (
    data: Uint32Array<ArrayBuffer> | Float32Array<ArrayBuffer>,
    usage: number,
  ): GPUBuffer => {
    const buffer = createBuffer(
      // A binding cannot be empty, and a graph without edges has no sources.
      Math.max(data.byteLength, 4),
      usage | GPUBufferUsage.COPY_DST,
    )
    device.queue.writeBuffer(buffer, 0, data)
    return buffer
  }
  const step = (
    pipeline: GPUComputePipeline,
    bindings: GPUBuffer[],
    items: number,
  ): Step => ({
    pipeline,
    bindGroup: device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: bindings.map((buffer, binding) => ({
        binding,
        resource: { buffer },
      })),
    }),
    workgroups: Math.ceil(items / WORKGROUP_SIZE),
  })

  /** Steps that reduce n mapped values to one, and the buffer it ends up in. */
  const reduction = (
    first: GPUComputePipeline,
    inputs: GPUBuffer[],
  ): { steps: Step[]; output: GPUBuffer } => {
    const partialSums = (count: number): GPUBuffer =>
      createBuffer(count * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC)

    let count = Math.ceil(n / REDUCTION_FACTOR)
    let output = partialSums(count)
    const steps = [step(first, [...inputs, output], count)]
    while (count > 1) {
      count = Math.ceil(count / REDUCTION_FACTOR)
      const input = output
      output = partialSums(count)
      steps.push(step(gpu.reduceSum, [input, output], count))
    }
    return { steps, output }
  }

  device.pushErrorScope('validation')
  device.pushErrorScope('out-of-memory')
  try {
    const { STORAGE, UNIFORM, COPY_SRC, COPY_DST, MAP_READ } = GPUBufferUsage
    const offsetsBuffer = upload(new Uint32Array(offsets), STORAGE)
    const sourcesBuffer = upload(new Uint32Array(sources), STORAGE)
    const inverseBuffer = upload(new Float32Array(inverseOutDegree), STORAGE)
    const paramsBuffer = upload(
      new Float32Array([n, params.damping]),
      UNIFORM,
    )
    const contribution = createBuffer(n * 4, STORAGE)
    const ranks = [
      upload(new Float32Array(n).fill(1 / n), STORAGE | COPY_SRC),
      createBuffer(n * 4, STORAGE | COPY_SRC),
    ]
    const errors = createBuffer(MAX_BATCH * 4, MAP_READ | COPY_DST)
    const output = createBuffer(n * 4, MAP_READ | COPY_DST)

    // The rank vector alternates between two buffers, so there are two
    // versions of every step: one for even iterations and one for odd ones.
    const phases = [0, 1].map((phase) => {
      const rank = ranks[phase]
      const next = ranks[1 - phase]
      const dangling = reduction(gpu.reduceDangling, [rank, inverseBuffer])
      const error = reduction(gpu.reduceError, [rank, next])
      return {
        errorBuffer: error.output,
        steps: [
          step(gpu.contribute, [rank, inverseBuffer, contribution], n),
          ...dangling.steps,
          step(
            gpu.gather,
            [
              paramsBuffer,
              offsetsBuffer,
              sourcesBuffer,
              contribution,
              dangling.output,
              next,
            ],
            n,
          ),
          ...error.steps,
        ],
      }
    })

    let iterations = 0
    let error = Infinity
    let planned = FIRST_BATCH
    while (iterations < params.maxIterations && error >= params.tolerance) {
      const batch = Math.min(
        planned,
        MAX_BATCH,
        params.maxIterations - iterations,
      )
      const encoder = device.createCommandEncoder()
      for (let i = 0; i < batch; i++) {
        const { steps, errorBuffer } = phases[(iterations + i) % 2]
        const pass = encoder.beginComputePass()
        for (const { pipeline, bindGroup, workgroups } of steps) {
          pass.setPipeline(pipeline)
          pass.setBindGroup(0, bindGroup)
          pass.dispatchWorkgroups(workgroups)
        }
        pass.end()
        encoder.copyBufferToBuffer(errorBuffer, 0, errors, i * 4, 4)
      }
      device.queue.submit([encoder.finish()])
      await errors.mapAsync(GPUMapMode.READ, 0, batch * 4)
      const batchErrors = new Float32Array(errors.getMappedRange(0, batch * 4))
      error = batchErrors[batch - 1]
      planned = estimateRemaining(batchErrors, params.tolerance)
      errors.unmap()
      iterations += batch
    }

    const encoder = device.createCommandEncoder()
    encoder.copyBufferToBuffer(ranks[iterations % 2], 0, output, 0, n * 4)
    device.queue.submit([encoder.finish()])
    await output.mapAsync(GPUMapMode.READ)
    const result = Float64Array.from(new Float32Array(output.getMappedRange()))
    output.unmap()

    // Single-precision sums drift from 1 by a few parts in 1e7.
    let total = 0
    for (const value of result) total += value
    for (let i = 0; i < n; i++) result[i] /= total

    return {
      ranks: result,
      iterations,
      error,
      setupMs: start - setupStart,
      computeMs: performance.now() - start,
      detail: gpu.detail,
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
