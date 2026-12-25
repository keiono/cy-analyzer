import {
  Alert,
  Box,
  Button,
  LinearProgress,
  Stack,
  TextField,
  Typography,
} from '@mui/material'
import { useState } from 'react'

import type { IdType } from 'cyweb/ApiTypes'
import { useElementApi } from 'cyweb/ElementApi'
import { useViewportApi } from 'cyweb/ViewportApi'

import {
  AnalysisCancelledError,
  disposeAnalysisClient,
  runLayoutInWorker,
} from '../analysis/client'
import { meanDisplacement, meanEdgeLength } from '../analysis/layoutMetrics'
import {
  BACKENDS,
  type Backend,
  type LayoutParams,
  type LayoutResult,
} from '../analysis/types'
import {
  applyPositions,
  canRestorePositions,
  readNetwork,
  restorePositions,
} from '../host'
import { BACKEND_LABEL, messageOf, milliseconds, Results } from './shared'
import { useCurrentNetwork } from './useCurrentNetwork'

type Outcome =
  | {
      backend: Backend
      result: LayoutResult
      edgeLength: number
      displacement?: number
    }
  | { backend: Backend; failure: string }

/** The network the results belong to, which may not be the current one. */
interface LaidOut {
  networkId: IdType
  name: string
  nodeIds: IdType[]
}

const LayoutPanel = (): JSX.Element => {
  const network = useCurrentNetwork()
  const elementApi = useElementApi()
  const viewportApi = useViewportApi()

  // Kept as text so a field can be empty while it is being edited. The worker
  // checks the values.
  const [idealLength, setIdealLength] = useState('50')
  const [gravity, setGravity] = useState('0.1')
  const [iterations, setIterations] = useState('200')

  const [running, setRunning] = useState<Backend>()
  const [outcomes, setOutcomes] = useState<Outcome[]>([])
  const [laidOut, setLaidOut] = useState<LaidOut>()
  const [shown, setShown] = useState<Backend>()
  const [error, setError] = useState<string>()
  // Whether there is something to restore is read from host.ts while rendering.
  const [, setRevision] = useState(0)

  const show = async (
    { networkId, nodeIds }: LaidOut,
    { backend, positions }: LayoutResult,
  ): Promise<void> => {
    try {
      await applyPositions(viewportApi, networkId, nodeIds, positions)
      setShown(backend)
    } catch (cause) {
      setError(messageOf(cause))
    }
  }

  const restore = async (networkId: IdType): Promise<void> => {
    try {
      await restorePositions(viewportApi, networkId)
    } catch (cause) {
      setError(messageOf(cause))
    }
    setShown(undefined)
    setRevision((revision) => revision + 1)
  }

  const run = async (backends: readonly Backend[]): Promise<void> => {
    if (network === undefined) return
    const params: LayoutParams = {
      idealLength: Number(idealLength),
      gravity: gravity.trim() === '' ? NaN : Number(gravity),
      iterations: Number(iterations),
    }

    setError(undefined)
    setOutcomes([])
    setShown(undefined)
    try {
      const { networkId, name } = network
      const { nodeIds, edges } = readNetwork(elementApi, networkId)
      const target = { networkId, name, nodeIds }
      setLaidOut(target)
      const finished: Outcome[] = []
      let reference: Float64Array | undefined
      let last: LayoutResult | undefined

      // One after another, so the timings do not disturb each other.
      for (const backend of backends) {
        setRunning(backend)
        try {
          const result = await runLayoutInWorker({ backend, edges, params })
          finished.push({
            backend,
            result,
            edgeLength: meanEdgeLength(edges, result.positions),
            displacement:
              reference && meanDisplacement(result.positions, reference),
          })
          if (backend === 'js') reference = result.positions
          last = result
        } catch (cause) {
          if (cause instanceof AnalysisCancelledError) return
          // One backend failing, such as WebGPU in a browser without it, does
          // not stop the others.
          finished.push({ backend, failure: messageOf(cause) })
        }
        setOutcomes([...finished])
      }
      // Once at the end: drawing a layout would disturb the next timing.
      if (last !== undefined) await show(target, last)
    } catch (cause) {
      setError(messageOf(cause))
    } finally {
      setRunning(undefined)
    }
  }

  const disabled = network === undefined || running !== undefined

  return (
    <Box
      data-testid="cy-analyzer-layout-panel"
      sx={{ height: '100%', overflow: 'auto', p: 2 }}
    >
      <Stack spacing={2}>
        <Box>
          <Typography variant="h6">Force-directed layout</Typography>
          <Typography variant="body2" color="text.secondary">
            {network === undefined
              ? 'Open a network to lay it out.'
              : `${network.name}: ${network.nodeCount.toLocaleString()} nodes, ${network.edgeCount.toLocaleString()} edges`}
          </Typography>
          <Typography variant="body2" color="text.secondary">
            Fruchterman-Reingold over all pairs of nodes. The time grows with
            the square of the number of nodes.
          </Typography>
        </Box>

        <Stack direction="row" spacing={1}>
          <TextField
            label="Ideal edge length"
            size="small"
            value={idealLength}
            onChange={(event) => setIdealLength(event.target.value)}
          />
          <TextField
            label="Gravity"
            size="small"
            value={gravity}
            onChange={(event) => setGravity(event.target.value)}
          />
          <TextField
            label="Iterations"
            size="small"
            value={iterations}
            onChange={(event) => setIterations(event.target.value)}
          />
        </Stack>

        <Stack spacing={1}>
          {BACKENDS.map((backend) => (
            <Button
              key={backend}
              variant="outlined"
              disabled={disabled}
              onClick={() => void run([backend])}
            >
              {`Run on ${BACKEND_LABEL[backend]}`}
            </Button>
          ))}
          <Button
            variant="contained"
            disabled={disabled}
            onClick={() => void run(BACKENDS)}
          >
            Run all and compare
          </Button>
          {network !== undefined && canRestorePositions(network.networkId) && (
            <Button
              disabled={disabled}
              onClick={() => void restore(network.networkId)}
            >
              Restore original positions
            </Button>
          )}
        </Stack>

        {running !== undefined && (
          <Box>
            <LinearProgress />
            <Stack
              direction="row"
              alignItems="center"
              justifyContent="space-between"
            >
              <Typography variant="body2">
                {`Running on ${BACKEND_LABEL[running]}`}
              </Typography>
              <Button size="small" onClick={disposeAnalysisClient}>
                Cancel
              </Button>
            </Stack>
          </Box>
        )}

        {error !== undefined && <Alert severity="error">{error}</Alert>}

        {laidOut !== undefined && outcomes.length > 0 && (
          <Box>
            <Typography variant="subtitle2">{`Results for ${laidOut.name}`}</Typography>
            <Typography variant="body2" color="text.secondary">
              WebGPU computes in 32 bits and the others in 64. The layout
              amplifies that difference, so nodes end up elsewhere. A similar
              mean edge length indicates a comparable layout.
            </Typography>
          </Box>
        )}
        {outcomes.map((outcome) => {
          const { backend } = outcome
          if ('failure' in outcome) {
            return (
              <Alert key={backend} severity="error">
                {`${BACKEND_LABEL[backend]}: ${outcome.failure}`}
              </Alert>
            )
          }
          const { result, edgeLength, displacement } = outcome
          const rows: Array<[string, string]> = [
            ['Compute', milliseconds(result.computeMs)],
            ['Setup', milliseconds(result.setupMs)],
            ['Build CSR', milliseconds(result.csrMs)],
            ['Mean edge length', edgeLength.toFixed(1)],
          ]
          if (displacement !== undefined) {
            rows.push([
              'Mean node distance from TypeScript layout',
              displacement.toFixed(1),
            ])
          }
          if (result.detail) rows.push(['Device', result.detail])
          return (
            <Results key={backend} backend={backend} rows={rows}>
              <Button
                size="small"
                disabled={running !== undefined || shown === backend}
                onClick={() => laidOut && void show(laidOut, result)}
              >
                {shown === backend ? 'Shown in the network view' : 'Show'}
              </Button>
            </Results>
          )
        })}
      </Stack>
    </Box>
  )
}

export default LayoutPanel
