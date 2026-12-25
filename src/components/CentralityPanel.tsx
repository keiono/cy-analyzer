import {
  Alert,
  Box,
  Button,
  FormControlLabel,
  LinearProgress,
  Stack,
  Switch,
  Typography,
} from '@mui/material'
import { type ReactNode, useState } from 'react'

import { useElementApi } from 'cyweb/ElementApi'
import { useTableApi } from 'cyweb/TableApi'

import {
  AnalysisCancelledError,
  disposeAnalysisClient,
} from '../analysis/client'
import { BACKENDS, type Backend, type EdgeList } from '../analysis/types'
import { readNetwork, resultColumn, writeNodeColumn } from '../host'
import { BACKEND_LABEL, messageOf, milliseconds, Results } from './shared'
import { useCurrentNetwork } from './useCurrentNetwork'

/** One finished run, with what the panel shows of it. */
export interface CentralityRun {
  /** One value per node, written to the node table. */
  values: Float64Array
  computeMs: number
  setupMs: number
  csrMs: number
  detail?: string
  /** Rows particular to the algorithm. */
  rows: Array<[name: string, value: string]>
  warning?: string
}

type Outcome =
  | { backend: Backend; result: CentralityRun; maxDifference?: number }
  | { backend: Backend; failure: string }

const maxDifference = (a: Float64Array, b: Float64Array): number => {
  let max = 0
  for (let i = 0; i < a.length; i++) max = Math.max(max, Math.abs(a[i] - b[i]))
  return max
}

interface Props {
  algorithm: Parameters<typeof resultColumn>[0]
  title: string
  description?: string
  testId: string
  run: (backend: Backend, edges: EdgeList) => Promise<CentralityRun>
  /** The inputs for the parameters. */
  children: ReactNode
}

/** Runs an algorithm that gives each node a value, and compares backends. */
export const CentralityPanel = ({
  algorithm,
  title,
  description,
  testId,
  run,
  children,
}: Props): JSX.Element => {
  const network = useCurrentNetwork()
  const elementApi = useElementApi()
  const tableApi = useTableApi()

  const [running, setRunning] = useState<Backend>()
  const [outcomes, setOutcomes] = useState<Outcome[]>([])
  const [analyzed, setAnalyzed] = useState('')
  const [error, setError] = useState<string>()

  const runAll = async (backends: readonly Backend[]): Promise<void> => {
    if (network === undefined) return
    const { networkId } = network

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
          const result = await run(backend, edges)
          writeNodeColumn(
            tableApi,
            networkId,
            resultColumn(algorithm, backend),
            nodeIds,
            result.values,
          )
          finished.push({
            backend,
            result,
            maxDifference: reference && maxDifference(result.values, reference),
          })
          if (backend === 'js') reference = result.values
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
    <Box data-testid={testId} sx={{ height: '100%', overflow: 'auto', p: 2 }}>
      <Stack spacing={2}>
        <Box>
          <Typography variant="h6">{title}</Typography>
          <Typography variant="body2" color="text.secondary">
            {network === undefined
              ? 'Open a network to analyze it.'
              : `${network.name}: ${network.nodeCount.toLocaleString()} nodes, ${network.edgeCount.toLocaleString()} edges`}
          </Typography>
          {description !== undefined && (
            <Typography variant="body2" color="text.secondary">
              {description}
            </Typography>
          )}
        </Box>

        {children}

        <Stack spacing={1}>
          {BACKENDS.map((backend) => (
            <Button
              key={backend}
              variant="outlined"
              disabled={disabled}
              onClick={() => void runAll([backend])}
            >
              {`Run on ${BACKEND_LABEL[backend]}`}
            </Button>
          ))}
          <Button
            variant="contained"
            disabled={disabled}
            onClick={() => void runAll(BACKENDS)}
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
            <ResultTable
              key={outcome.backend}
              column={resultColumn(algorithm, outcome.backend)}
              {...outcome}
            />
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
  column,
}: Extract<Outcome, { result: CentralityRun }> & {
  column: string
}): JSX.Element => {
  const rows: Array<[string, string]> = [
    ['Compute', milliseconds(result.computeMs)],
    ['Setup', milliseconds(result.setupMs)],
    ['Build CSR', milliseconds(result.csrMs)],
    ...result.rows,
  ]
  if (difference !== undefined) {
    rows.push(['Max difference from TypeScript', difference.toExponential(2)])
  }
  if (result.detail) rows.push(['Device', result.detail])
  rows.push(['Node column', column])

  return (
    <Results backend={backend} rows={rows}>
      {result.warning !== undefined && (
        <Alert severity="warning">{result.warning}</Alert>
      )}
    </Results>
  )
}

export const DirectedSwitch = ({
  directed,
  onChange,
}: {
  directed: boolean
  onChange: (directed: boolean) => void
}): JSX.Element => (
  <FormControlLabel
    control={
      <Switch
        checked={directed}
        onChange={(event) => onChange(event.target.checked)}
      />
    }
    label="Follow edge direction (source to target)"
  />
)
