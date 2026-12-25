import type { LayoutKernel } from '../types'
import { getGpuDevice } from './device'
import { LAYOUT_STEP, LAYOUT_WORKGROUP_SIZE } from './layoutShader'

/**
 * Pairs of nodes computed per submission. The GPU also draws the screen, and
 * cannot do so during a long submission; a very long one is even killed by the
 * browser. A larger graph has its iterations split, a smaller one has several
 * iterations per submission.
 */
const PAIRS_PER_SUBMISSION = 2 ** 28

/**
 * Submissions in flight. Two keep the GPU busy, while cancelling the run does
 * not leave it with a long queue to work off.
 */
const SUBMISSIONS_IN_FLIGHT = 2

interface Gpu {
  device: GPUDevice
  detail: string
  pipeline: GPUComputePipeline
}

let acquired: { device: GPUDevice; pipeline: GPUComputePipeline } | undefined

const getGpu = async (): Promise<Gpu> => {
  const { device, detail } = await getGpuDevice()
  if (acquired?.device !== device) {
    const { COMPUTE } = GPUShaderStage
    const bindGroupLayout = device.createBindGroupLayout({
      entries: [
        {
          binding: 0,
          visibility: COMPUTE,
          buffer: { type: 'uniform', hasDynamicOffset: true },
        },
        ...[1, 2, 3].map((binding) => ({
          binding,
          visibility: COMPUTE,
          buffer: { type: 'read-only-storage' as const },
        })),
        { binding: 4, visibility: COMPUTE, buffer: { type: 'storage' } },
      ],
    })
    const pipeline = await device.createComputePipelineAsync({
      label: 'layout',
      layout: device.createPipelineLayout({
        bindGroupLayouts: [bindGroupLayout],
      }),
      compute: {
        module: device.createShaderModule({ label: 'layout', code: LAYOUT_STEP }),
      },
    })
    acquired = { device, pipeline }
  }
  return { ...acquired, detail }
}

/**
 * The layout on the GPU, with the same forces as the other backends.
 *
 * WGSL has no 64-bit floats, so this runs in single precision. A force layout
 * amplifies small differences, so after many iterations nodes can end up
 * elsewhere than on the other backends, in a layout that is as good.
 */
export const layoutWebGpu: LayoutKernel = async (graph, startAt, params) => {
  const setupStart = performance.now()
  const { device, detail, pipeline } = await getGpu()
  const start = performance.now()
  const { nodeCount: n, offsets, sources } = graph
  const { gravity, iterations, initialTemperature } = params
  const { limits } = device

  const largest = Math.max(n * 8, offsets.byteLength, sources.byteLength)
  if (largest > limits.maxStorageBufferBindingSize) {
    throw new Error('The network is too large for this GPU')
  }

  // A dispatch covers whole workgroups of nodes.
  const nodesPerDispatch =
    LAYOUT_WORKGROUP_SIZE *
    Math.min(
      Math.max(
        1,
        Math.floor(PAIRS_PER_SUBMISSION / n / LAYOUT_WORKGROUP_SIZE),
      ),
      limits.maxComputeWorkgroupsPerDimension,
    )
  const dispatchesPerIteration = Math.ceil(n / nodesPerDispatch)
  const iterationsPerSubmission =
    dispatchesPerIteration > 1
      ? 1
      : Math.max(1, Math.floor(PAIRS_PER_SUBMISSION / (n * n)))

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

  device.pushErrorScope('validation')
  device.pushErrorScope('out-of-memory')
  try {
    const { STORAGE, UNIFORM, COPY_SRC, COPY_DST, MAP_READ } = GPUBufferUsage
    const offsetsBuffer = upload(new Uint32Array(offsets), STORAGE)
    const sourcesBuffer = upload(new Uint32Array(sources), STORAGE)
    const positions = [
      upload(new Float32Array(startAt), STORAGE | COPY_SRC),
      createBuffer(n * 8, STORAGE | COPY_SRC),
    ]
    const output = createBuffer(n * 8, MAP_READ | COPY_DST)

    // The uniforms of every dispatch of one submission, one slot each.
    const stride = limits.minUniformBufferOffsetAlignment
    const slots = Math.min(iterationsPerSubmission, iterations)
    const steps = createBuffer(slots * stride, UNIFORM | COPY_DST)
    const stepData = new ArrayBuffer(slots * stride)
    const stepView = new DataView(stepData)

    // Positions alternate between two buffers, so there is a bind group for
    // even iterations and one for odd ones.
    const bindGroups = [0, 1].map((phase) =>
      device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { buffer: steps, size: 16 },
          { buffer: offsetsBuffer },
          { buffer: sourcesBuffer },
          { buffer: positions[phase] },
          { buffer: positions[1 - phase] },
        ].map((resource, binding) => ({ binding, resource })),
      }),
    )

    const inFlight: Array<Promise<undefined>> = []
    /** Submit dispatches. Each entry is an iteration and its first node. */
    const submit = async (
      dispatches: Array<{ iteration: number; first: number }>,
    ): Promise<void> => {
      if (inFlight.length === SUBMISSIONS_IN_FLIGHT) await inFlight.shift()
      const encoder = device.createCommandEncoder()
      const pass = encoder.beginComputePass()
      pass.setPipeline(pipeline)
      dispatches.forEach(({ iteration, first }, slot) => {
        const end = Math.min(first + nodesPerDispatch, n)
        const at = slot * stride
        stepView.setUint32(at, first, true)
        stepView.setUint32(at + 4, end, true)
        stepView.setFloat32(at + 8, gravity, true)
        stepView.setFloat32(
          at + 12,
          initialTemperature * (1 - iteration / iterations),
          true,
        )
        pass.setBindGroup(0, bindGroups[iteration % 2], [at])
        pass.dispatchWorkgroups(
          Math.ceil((end - first) / LAYOUT_WORKGROUP_SIZE),
        )
      })
      pass.end()
      // Queued in order: earlier submissions still see the earlier values.
      device.queue.writeBuffer(steps, 0, stepData, 0, dispatches.length * stride)
      device.queue.submit([encoder.finish()])
      inFlight.push(device.queue.onSubmittedWorkDone())
    }

    if (dispatchesPerIteration > 1) {
      for (let iteration = 0; iteration < iterations; iteration++) {
        for (let first = 0; first < n; first += nodesPerDispatch) {
          await submit([{ iteration, first }])
        }
      }
    } else {
      for (let done = 0; done < iterations; done += iterationsPerSubmission) {
        const count = Math.min(iterationsPerSubmission, iterations - done)
        await submit(
          Array.from({ length: count }, (_, i) => ({
            iteration: done + i,
            first: 0,
          })),
        )
      }
    }

    const encoder = device.createCommandEncoder()
    encoder.copyBufferToBuffer(positions[iterations % 2], 0, output, 0, n * 8)
    device.queue.submit([encoder.finish()])
    await output.mapAsync(GPUMapMode.READ)
    const result = Float64Array.from(new Float32Array(output.getMappedRange()))
    output.unmap()

    return {
      positions: result,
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
