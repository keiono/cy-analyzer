import { expect, it } from 'vitest'

import { estimateRemaining } from '../src/analysis/webgpu/pagerank'

it('predicts the iterations left for a steady decrease', () => {
  // Halves each time: 1/8 needs 7 more halvings to pass 1e-3.
  expect(estimateRemaining([1, 0.5, 0.25, 0.125], 1e-3)).toBe(7)
})

it('asks for at least one iteration when it cannot predict', () => {
  expect(estimateRemaining([1], 1e-3)).toBe(1)
  expect(estimateRemaining([1e-7, 1e-7, 1e-7, 1e-7], 1e-9)).toBeGreaterThan(0)
  expect(estimateRemaining([1e-7, 1e-7, 1e-7, 2e-7], 1e-9)).toBeGreaterThan(0)
})
