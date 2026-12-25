import type { LayoutKernel } from '../types'

/** Squared distances below this count as this, to bound the repulsion. */
export const MIN_SQUARED_DISTANCE = 1e-4

/**
 * Fruchterman-Reingold, computing the repulsion between all pairs of nodes, in
 * double precision. With lengths in units of the ideal edge length and
 * d = |p[i] - p[j]|, the force on node i is
 *
 *   sum over all j of            (p[i] - p[j]) / d^2      (repulsion, 1 / d)
 *   - sum over neighbours j of   (p[i] - p[j]) * d        (attraction, d^2)
 *   - gravity * p[i]
 *
 * Node i moves along it, at most `temperature` far, and the temperature falls
 * linearly to 0. All nodes move at once, from the positions of the previous
 * iteration.
 *
 * Each pair is visited from both ends. Visiting it once would halve the work
 * here, but a GPU cannot do that without conflicting writes, and the point is
 * to run the same computation on every backend.
 */
export const layoutJs: LayoutKernel = (graph, start, params) => {
  const began = performance.now()
  const { nodeCount: n, offsets, sources } = graph
  const { gravity, iterations, initialTemperature } = params

  // Separate arrays for x and y, the layout that SIMD needs in the WASM kernel.
  let x = new Float64Array(n)
  let y = new Float64Array(n)
  for (let i = 0; i < n; i++) {
    x[i] = start[2 * i]
    y[i] = start[2 * i + 1]
  }
  let nextX = new Float64Array(n)
  let nextY = new Float64Array(n)

  for (let iteration = 0; iteration < iterations; iteration++) {
    const temperature = initialTemperature * (1 - iteration / iterations)
    for (let i = 0; i < n; i++) {
      const xi = x[i]
      const yi = y[i]
      let fx = 0
      let fy = 0
      // j = i adds nothing, because its dx and dy are 0.
      for (let j = 0; j < n; j++) {
        const dx = xi - x[j]
        const dy = yi - y[j]
        const squared = dx * dx + dy * dy
        const scale =
          1 / (squared > MIN_SQUARED_DISTANCE ? squared : MIN_SQUARED_DISTANCE)
        fx += dx * scale
        fy += dy * scale
      }
      for (let k = offsets[i]; k < offsets[i + 1]; k++) {
        const j = sources[k]
        const dx = xi - x[j]
        const dy = yi - y[j]
        const distance = Math.sqrt(dx * dx + dy * dy)
        fx -= dx * distance
        fy -= dy * distance
      }
      fx -= gravity * xi
      fy -= gravity * yi

      const force = Math.sqrt(fx * fx + fy * fy)
      const step = force > temperature ? temperature / force : 1
      nextX[i] = xi + fx * step
      nextY[i] = yi + fy * step
    }
    ;[x, nextX] = [nextX, x]
    ;[y, nextY] = [nextY, y]
  }

  const positions = new Float64Array(2 * n)
  for (let i = 0; i < n; i++) {
    positions[2 * i] = x[i]
    positions[2 * i + 1] = y[i]
  }
  return { positions, setupMs: 0, computeMs: performance.now() - began }
}
