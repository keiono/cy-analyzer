import { useState } from 'react'

import { runBetweennessInWorker } from '../analysis/client'
import type { Backend, EdgeList } from '../analysis/types'
import {
  CentralityPanel,
  type CentralityRun,
  DirectedSwitch,
} from './CentralityPanel'

const BetweennessPanel = (): JSX.Element => {
  const [directed, setDirected] = useState(false)

  const run = async (
    backend: Backend,
    edges: EdgeList,
  ): Promise<CentralityRun> => {
    const { scores, ...timing } = await runBetweennessInWorker({
      backend,
      edges,
      params: { directed },
    })
    const highest = scores.reduce((max, score) => Math.max(max, score), 0)
    return {
      ...timing,
      values: scores,
      rows: [['Highest score', highest.toPrecision(6)]],
    }
  }

  return (
    <CentralityPanel
      algorithm="betweenness"
      title="Betweenness centrality"
      description="The number of shortest paths through each node, not normalized. The time grows with the number of nodes times the number of edges."
      testId="cy-analyzer-betweenness-panel"
      run={run}
    >
      <DirectedSwitch directed={directed} onChange={setDirected} />
    </CentralityPanel>
  )
}

export default BetweennessPanel
