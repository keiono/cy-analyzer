import type { EdgeList } from './types'

/** Positions are x0, y0, x1, y1, ... */
type Positions = Float64Array

/** Mean distance between linked nodes, leaving out self-loops. */
export const meanEdgeLength = (
  { sources, targets }: EdgeList,
  positions: Positions,
): number => {
  let sum = 0
  let count = 0
  for (let e = 0; e < sources.length; e++) {
    const s = 2 * sources[e]
    const t = 2 * targets[e]
    if (s === t) continue
    sum += Math.hypot(
      positions[s] - positions[t],
      positions[s + 1] - positions[t + 1],
    )
    count++
  }
  return count === 0 ? 0 : sum / count
}

/** Mean distance between where two layouts put the same node. */
export const meanDisplacement = (a: Positions, b: Positions): number => {
  let sum = 0
  for (let i = 0; i < a.length; i += 2) {
    sum += Math.hypot(a[i] - b[i], a[i + 1] - b[i + 1])
  }
  return sum / (a.length / 2)
}
