export interface GpuDevice {
  device: GPUDevice
  /** Which adapter it is, for the results table. */
  detail: string
}

let acquired: Promise<GpuDevice> | undefined

const acquire = async (): Promise<GpuDevice> => {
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

  const { vendor, architecture, description } = adapter.info
  const detail =
    description || [vendor, architecture].filter(Boolean).join(' ')
  return { device, detail }
}

/** The GPU device, shared by every kernel and kept until it is lost. */
export const getGpuDevice = async (): Promise<GpuDevice> => {
  acquired ??= acquire()
  try {
    return await acquired
  } catch (cause) {
    // Do not remember a failure: the GPU can come back.
    acquired = undefined
    throw cause
  }
}
