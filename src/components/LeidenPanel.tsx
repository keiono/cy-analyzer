import { Stack, TextField } from '@mui/material'
import { useState } from 'react'

import { runLeidenInWorker } from '../analysis/client'
import { adjustedRandIndex } from '../analysis/partition'
import type { Backend, EdgeList, LeidenParams } from '../analysis/types'
import { CentralityPanel, type CentralityRun } from './CentralityPanel'

const LeidenPanel = (): JSX.Element => {
  // Kept as text so a field can be empty while it is being edited. The worker
  // checks the values.
  const [resolution, setResolution] = useState('1')
  const [iterations, setIterations] = useState('2')
  const [seed, setSeed] = useState('0')

  const run = async (
    backend: Backend,
    edges: EdgeList,
  ): Promise<CentralityRun> => {
    const params: LeidenParams = {
      resolution: Number(resolution),
      iterations: Number(iterations),
      seed: seed.trim() === '' ? NaN : Number(seed),
    }
    const {
      communities,
      communityCount,
      modularity,
      iterations: done,
      ...timing
    } = await runLeidenInWorker({ backend, edges, params })
    const largest = communities.reduce((n, c) => (c === 1 ? n + 1 : n), 0)
    return {
      ...timing,
      values: communities,
      rows: [
        ['Modularity', modularity.toFixed(4)],
        ['Communities', communityCount.toLocaleString()],
        ['Nodes in the largest', largest.toLocaleString()],
        ['Iterations', String(done)],
      ],
    }
  }

  return (
    <CentralityPanel
      algorithm="leiden"
      title="Leiden communities"
      description="Groups of nodes with many edges inside and few between them. Edge direction is ignored. Community 1 is the largest. WebGPU runs a parallel variant, so compare its modularity, not only its agreement."
      testId="cy-analyzer-leiden-panel"
      run={run}
      compare={(values, reference) => [
        'Agreement with TypeScript (ARI)',
        adjustedRandIndex(values, reference).toFixed(3),
      ]}
    >
      <Stack direction="row" spacing={1}>
        <TextField
          label="Resolution"
          size="small"
          value={resolution}
          onChange={(event) => setResolution(event.target.value)}
        />
        <TextField
          label="Iterations"
          size="small"
          value={iterations}
          onChange={(event) => setIterations(event.target.value)}
        />
        <TextField
          label="Random seed"
          size="small"
          value={seed}
          onChange={(event) => setSeed(event.target.value)}
        />
      </Stack>
    </CentralityPanel>
  )
}

export default LeidenPanel
