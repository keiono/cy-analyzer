import { Stack, TextField } from '@mui/material'
import { useState } from 'react'

import { runInWorker } from '../analysis/client'
import type { Backend, EdgeList, PageRankParams } from '../analysis/types'
import {
  CentralityPanel,
  type CentralityRun,
  DirectedSwitch,
} from './CentralityPanel'

const PageRankPanel = (): JSX.Element => {
  // Kept as text so a field can be empty while it is being edited. The worker
  // checks the values.
  const [damping, setDamping] = useState('0.85')
  const [tolerance, setTolerance] = useState('1e-6')
  const [maxIterations, setMaxIterations] = useState('100')
  const [directed, setDirected] = useState(false)

  const run = async (
    backend: Backend,
    edges: EdgeList,
  ): Promise<CentralityRun> => {
    const params: PageRankParams = {
      damping: damping.trim() === '' ? NaN : Number(damping),
      tolerance: Number(tolerance),
      maxIterations: Number(maxIterations),
      directed,
    }
    const { ranks, iterations, error, converged, ...timing } =
      await runInWorker({ backend, edges, params })
    return {
      ...timing,
      values: ranks,
      rows: [
        ['Iterations', String(iterations)],
        ['Last change (L1)', error.toExponential(2)],
      ],
      warning: converged
        ? undefined
        : 'Stopped at the iteration limit before reaching the tolerance.',
    }
  }

  return (
    <CentralityPanel
      algorithm="pagerank"
      title="PageRank"
      testId="cy-analyzer-panel"
      run={run}
    >
      <Stack direction="row" spacing={1}>
        <TextField
          label="Damping"
          size="small"
          value={damping}
          onChange={(event) => setDamping(event.target.value)}
        />
        <TextField
          label="Tolerance"
          size="small"
          value={tolerance}
          onChange={(event) => setTolerance(event.target.value)}
        />
        <TextField
          label="Max iterations"
          size="small"
          value={maxIterations}
          onChange={(event) => setMaxIterations(event.target.value)}
        />
      </Stack>
      <DirectedSwitch directed={directed} onChange={setDirected} />
    </CentralityPanel>
  )
}

export default PageRankPanel
