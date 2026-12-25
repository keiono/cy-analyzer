import { buildInCsr } from './csr'
import { layoutJs } from './js/layout'
import type {
  Backend,
  LayoutKernel,
  LayoutParams,
  LayoutRequest,
  LayoutResult,
} from './types'
import { layoutWasm } from './wasm/layout'
import { layoutWebGpu } from './webgpu/layout'

export const LAYOUT_KERNELS: Record<Backend, LayoutKernel> = {
  js: layoutJs,
  wasm: layoutWasm,
  webgpu: layoutWebGpu,
}

const validate = ({ idealLength, gravity, iterations }: LayoutParams) => {
  if (!(idealLength > 0 && idealLength < Infinity)) {
    throw new Error('Ideal edge length must be above 0')
  }
  if (!(gravity >= 0 && gravity < Infinity)) {
    throw new Error('Gravity must be at least 0')
  }
  if (!Number.isInteger(iterations) || iterations < 1) {
    throw new Error('Iterations must be a whole number of at least 1')
  }
}

const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5))

/**
 * Starting positions: a sunflower spiral with about one node per unit of area,
 * so its radius is that of the finished layout, sqrt(n / pi). It is the same
 * every time, so all backends start alike, and no two nodes coincide.
 */
export const spiral = (nodeCount: number): Float64Array => {
  const positions = new Float64Array(2 * nodeCount)
  for (let i = 0; i < nodeCount; i++) {
    const radius = Math.sqrt((i + 0.5) / Math.PI)
    positions[2 * i] = radius * Math.cos(i * GOLDEN_ANGLE)
    positions[2 * i + 1] = radius * Math.sin(i * GOLDEN_ANGLE)
  }
  return positions
}

/** Run one layout request. Kept apart from the worker so tests can call it. */
export const runLayout = async ({
  backend,
  edges,
  params,
}: Omit<LayoutRequest, 'algorithm'>): Promise<LayoutResult> => {
  validate(params)
  const { nodeCount } = edges
  if (nodeCount === 0) throw new Error('The network has no nodes')

  const start = performance.now()
  const graph = buildInCsr(edges, false)
  const csrMs = performance.now() - start

  // Kernels work in units of the ideal length, so it is only a scale here.
  const result = await LAYOUT_KERNELS[backend](graph, spiral(nodeCount), {
    gravity: params.gravity,
    iterations: params.iterations,
    // A tenth of the frame's width, as in the paper. The frame that gives each
    // node one unit of area is sqrt(n) wide.
    initialTemperature: Math.sqrt(nodeCount) / 10,
  })
  const positions = result.positions.map((value) => value * params.idealLength)
  return { ...result, positions, backend, csrMs }
}
