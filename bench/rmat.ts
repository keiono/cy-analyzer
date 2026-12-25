import type { EdgeList } from '../src/analysis/types'

/** Edges per node, before the direction is dropped. */
export const EDGE_FACTOR = 8

/** Small seeded generator (mulberry32), so every machine gets the same graphs. */
export const createRandom = (seed: number) => (): number => {
  seed = (seed + 0x6d2b79f5) | 0
  let t = Math.imul(seed ^ (seed >>> 15), seed | 1)
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296
}

/** The numbers 0..count-1 in random order. */
export const shuffledNumbers = (
  count: number,
  random: () => number,
): Uint32Array => {
  const shuffled = Uint32Array.from({ length: count }, (_, i) => i)
  for (let i = count - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1))
    const swap = shuffled[i]
    shuffled[i] = shuffled[j]
    shuffled[j] = swap
  }
  return shuffled
}

/**
 * A random graph with 2^scale nodes and a few very large hubs, like many real
 * networks. This is the R-MAT generator with the Graph500 probabilities
 * (0.57, 0.19, 0.19, 0.05).
 *
 * Node numbers are shuffled, as Graph500 does. Without that the hubs would sit
 * next to each other in memory, which flatters the CPU caches.
 */
export const createRmatGraph = (scale: number): EdgeList => {
  const random = createRandom(scale)
  const nodeCount = 2 ** scale
  const edgeCount = nodeCount * EDGE_FACTOR

  const shuffled = shuffledNumbers(nodeCount, random)
  const sources = new Uint32Array(edgeCount)
  const targets = new Uint32Array(edgeCount)
  for (let e = 0; e < edgeCount; e++) {
    let source = 0
    let target = 0
    for (let bit = 0; bit < scale; bit++) {
      const r = random()
      source = source * 2 + (r >= 0.76 ? 1 : 0)
      target = target * 2 + ((r >= 0.57 && r < 0.76) || r >= 0.95 ? 1 : 0)
    }
    sources[e] = shuffled[source]
    targets[e] = shuffled[target]
  }
  return { nodeCount, sources, targets }
}
