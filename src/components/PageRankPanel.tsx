import {
  Alert,
  Box,
  Button,
  FormControlLabel,
  LinearProgress,
  Stack,
  Switch,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableRow,
  TextField,
  Typography,
} from '@mui/material'
import { useState } from 'react'

import { useElementApi } from 'cyweb/ElementApi'
import { useCyWebEvent } from 'cyweb/EventBus'
import { useTableApi } from 'cyweb/TableApi'
import { useWorkspaceApi } from 'cyweb/WorkspaceApi'

import {
  AnalysisCancelledError,
  disposeAnalysisClient,
  runInWorker,
} from '../analysis/client'
import {
  BACKENDS,
  type Backend,
  type PageRankParams,
  type PageRankResult,
} from '../analysis/types'
import { readNetwork, RESULT_COLUMN, writeNodeColumn } from '../host'

const BACKEND_LABEL: Record<Backend, string> = {
  js: 'Web Worker (TypeScript)',
  wasm: 'WebAssembly (Rust)',
  webgpu: 'WebGPU',
}

type Outcome =
  | { backend: Backend; result: PageRankResult; maxDifference?: number }
  | { backend: Backend; failure: string }

const maxDifference = (a: Float64Array, b: Float64Array): number => {
  let max = 0
  for (let i = 0; i < a.length; i++) max = Math.max(max, Math.abs(a[i] - b[i]))
  return max
}

const messageOf = (cause: unknown): string =>
  cause instanceof Error ? cause.message : String(cause)

const PageRankPanel = (): JSX.Element => {
  const workspaceApi = useWorkspaceApi()
  const elementApi = useElementApi()
  const tableApi = useTableApi()

  // Kept as text so a field can be empty while it is being edited. The worker
  // checks the values.
  const [damping, setDamping] = useState('0.85')
  const [tolerance, setTolerance] = useState('1e-6')
  const [maxIterations, setMaxIterations] = useState('100')
  const [directed, setDirected] = useState(false)

  const [running, setRunning] = useState<Backend>()
  const [outcomes, setOutcomes] = useState<Outcome[]>([])
  const [analyzed, setAnalyzed] = useState('')
  const [error, setError] = useState<string>()

  // The summary below is read from the host while rendering, so the panel has
  // to render again when the current network changes.
  const [, setRevision] = useState(0)
  const refresh = (): void => setRevision((revision) => revision + 1)
  useCyWebEvent('network:switched', refresh)
  useCyWebEvent('network:loaded', refresh)
  useCyWebEvent('network:changed', refresh)
  useCyWebEvent('network:deleted', refresh)

  const current = workspaceApi.getCurrentNetworkId()
  const summary = current.success
    ? workspaceApi.getNetworkSummary(current.data.networkId)
    : undefined
  const network = summary?.success ? summary.data : undefined

  const run = async (backends: readonly Backend[]): Promise<void> => {
    if (network === undefined) return
    const { networkId } = network
    const params: PageRankParams = {
      damping: damping.trim() === '' ? NaN : Number(damping),
      tolerance: Number(tolerance),
      maxIterations: Number(maxIterations),
      directed,
    }

    setError(undefined)
    setOutcomes([])
    setAnalyzed(network.name)
    try {
      const { nodeIds, edges } = readNetwork(elementApi, networkId)
      const finished: Outcome[] = []
      let reference: Float64Array | undefined

      // One after another, so the timings do not disturb each other.
      for (const backend of backends) {
        setRunning(backend)
        try {
          const result = await runInWorker({ backend, edges, params })
          writeNodeColumn(
            tableApi,
            networkId,
            RESULT_COLUMN[backend],
            nodeIds,
            result.ranks,
          )
          finished.push({
            backend,
            result,
            maxDifference: reference && maxDifference(result.ranks, reference),
          })
          if (backend === 'js') reference = result.ranks
        } catch (cause) {
          if (cause instanceof AnalysisCancelledError) return
          // One backend failing, such as WebGPU in a browser without it, does
          // not stop the others.
          finished.push({ backend, failure: messageOf(cause) })
        }
        setOutcomes([...finished])
      }
    } catch (cause) {
      setError(messageOf(cause))
    } finally {
      setRunning(undefined)
    }
  }

  const disabled = network === undefined || running !== undefined

  return (
    <Box
      data-testid="cy-analyzer-panel"
      sx={{ height: '100%', overflow: 'auto', p: 2 }}
    >
      <Stack spacing={2}>
        <Box>
          <Typography variant="h6">PageRank</Typography>
          <Typography variant="body2" color="text.secondary">
            {network === undefined
              ? 'Open a network to analyze it.'
              : `${network.name}: ${network.nodeCount.toLocaleString()} nodes, ${network.edgeCount.toLocaleString()} edges`}
          </Typography>
        </Box>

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
        <FormControlLabel
          control={
            <Switch
              checked={directed}
              onChange={(event) => setDirected(event.target.checked)}
            />
          }
          label="Follow edge direction (source to target)"
        />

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

        {outcomes.length > 0 && (
          <Typography variant="subtitle2">{`Results for ${analyzed}`}</Typography>
        )}
        {outcomes.map((outcome) =>
          'failure' in outcome ? (
            <Alert key={outcome.backend} severity="error">
              {`${BACKEND_LABEL[outcome.backend]}: ${outcome.failure}`}
            </Alert>
          ) : (
            <ResultTable key={outcome.backend} {...outcome} />
          ),
        )}
      </Stack>
    </Box>
  )
}

const ResultTable = ({
  backend,
  result,
  maxDifference: difference,
}: Extract<Outcome, { result: PageRankResult }>): JSX.Element => {
  const milliseconds = (value: number): string => `${value.toFixed(1)} ms`
  const rows: Array<[string, string]> = [
    ['Compute', milliseconds(result.computeMs)],
    ['Setup', milliseconds(result.setupMs)],
    ['Build CSR', milliseconds(result.csrMs)],
    ['Iterations', String(result.iterations)],
    ['Last change (L1)', result.error.toExponential(2)],
  ]
  if (difference !== undefined) {
    rows.push(['Max difference from TypeScript', difference.toExponential(2)])
  }
  if (result.detail) rows.push(['Device', result.detail])
  rows.push(['Node column', RESULT_COLUMN[backend]])

  return (
    <Box data-testid={`result-${backend}`}>
      <Table size="small">
        <TableHead>
          <TableRow>
            <TableCell colSpan={2}>{BACKEND_LABEL[backend]}</TableCell>
          </TableRow>
        </TableHead>
        <TableBody>
          {rows.map(([name, value]) => (
            <TableRow key={name}>
              <TableCell>{name}</TableCell>
              <TableCell align="right">{value}</TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
      {!result.converged && (
        <Alert severity="warning">
          Stopped at the iteration limit before reaching the tolerance.
        </Alert>
      )}
    </Box>
  )
}

export default PageRankPanel
