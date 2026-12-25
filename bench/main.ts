import { BACKENDS, type Backend } from '../src/analysis/types'
import BenchWorker from './bench.worker?worker&inline'
import type { BenchMessage, SizeResult } from './types'

/** 2^10 nodes and 8 thousand edges, up to 2^20 nodes and 8 million edges. */
const SCALES = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]

/** The commit this page was built from, filled in by scripts/build-bench.mjs. */
declare const __BUILD__: string

const OPEN_DIRECTLY =
  'this page is not allowed to start a worker. It is probably open in a ' +
  'preview. Download the file and open it in Chrome from your disk.'

const element = <T extends HTMLElement>(id: string): T =>
  document.getElementById(id) as T

const startButton = element<HTMLButtonElement>('start')
const copyButton = element<HTMLButtonElement>('copy')
const status = element('status')
const summary = element('summary')
const rows = element('rows')
const report = element<HTMLTextAreaElement>('report')

const timeOf = (result: SizeResult, backend: Backend): number => {
  const measurement = result.measurements[backend]
  return 'failure' in measurement ? Infinity : measurement.medianMs
}

const fastest = (result: SizeResult): Backend =>
  BACKENDS.reduce((best, backend) =>
    timeOf(result, backend) < timeOf(result, best) ? backend : best,
  )

const addRow = (result: SizeResult): void => {
  const row = document.createElement('tr')
  const winner = fastest(result)
  const cell = (text: string, bold = false): void => {
    const td = document.createElement('td')
    td.textContent = text
    if (bold) td.className = 'fastest'
    row.append(td)
  }
  cell(result.nodeCount.toLocaleString())
  cell(result.edgeCount.toLocaleString())
  for (const backend of BACKENDS) {
    const measurement = result.measurements[backend]
    cell(
      'failure' in measurement
        ? measurement.failure
        : `${measurement.medianMs.toFixed(1)} ms`,
      backend === winner,
    )
  }
  rows.append(row)
}

/** The smallest size from which WebGPU stays the fastest. */
const crossover = (results: SizeResult[]): SizeResult | undefined => {
  const lastLoss = results.findLastIndex(
    (result) => fastest(result) !== 'webgpu',
  )
  return results[lastLoss + 1]
}

const describe = (results: SizeResult[]): string => {
  const first = crossover(results)
  return first === undefined
    ? 'WebGPU was not the fastest at the largest size measured.'
    : `WebGPU is the fastest from ${first.edgeCount.toLocaleString('en')} edges.`
}

const toText = (results: SizeResult[]): string => {
  const { webgpu } = results[0].measurements
  const device = 'failure' in webgpu ? webgpu.failure : (webgpu.detail ?? '')
  const lines = results.map(({ nodeCount, edgeCount, measurements }) =>
    [
      nodeCount,
      edgeCount,
      ...BACKENDS.flatMap((backend) => {
        const measurement = measurements[backend]
        return 'failure' in measurement
          ? [measurement.failure, '', '', '']
          : [
              measurement.medianMs.toFixed(2),
              measurement.iterations,
              measurement.runs,
              measurement.maxDifference.toExponential(2),
            ]
      }),
    ].join('\t'),
  )
  const header = [
    'nodes',
    'edges',
    ...BACKENDS.flatMap((backend) =>
      ['ms', 'iterations', 'runs', 'maxDiff'].map((name) => `${backend}_${name}`),
    ),
  ].join('\t')
  return [
    `build: ${__BUILD__}`,
    `device: ${device}`,
    `browser: ${navigator.userAgent}`,
    describe(results),
    header,
    ...lines,
  ].join('\n')
}

if (!('gpu' in navigator)) {
  status.textContent =
    'WebGPU is not available here. If this is a preview, download the file ' +
    'and open it in Chrome from your disk.'
}

startButton.addEventListener('click', () => {
  const results: SizeResult[] = []
  startButton.disabled = true
  copyButton.disabled = true
  rows.replaceChildren()
  summary.textContent = ''
  report.value = ''

  const worker = new BenchWorker()
  const finish = (text: string): void => {
    worker.terminate()
    status.textContent = text
    startButton.disabled = false
    copyButton.disabled = results.length === 0
  }
  worker.onmessage = ({ data }: MessageEvent<BenchMessage>) => {
    if (data.kind === 'progress') status.textContent = data.text
    if (data.kind === 'result') {
      results.push(data.result)
      addRow(data.result)
      report.value = toText(results)
    }
    if (data.kind === 'done') {
      summary.textContent = describe(results)
      finish('Done.')
    }
    // The sizes measured so far are still worth copying.
    if (data.kind === 'failed') finish(`Stopped: ${data.message}`)
  }
  worker.onerror = (event) => {
    // A worker that never started reports an event without a message. A preview
    // inside another app causes it, by blocking workers with its Content
    // Security Policy.
    finish(`Stopped: ${event.message || OPEN_DIRECTLY}`)
  }
  // `?max=14` in the address stops at a smaller size, for a quick check.
  const max = Number(new URLSearchParams(location.search).get('max') ?? Infinity)
  worker.postMessage(SCALES.filter((scale) => scale <= max))
})

copyButton.addEventListener('click', () => {
  // Selected as well, so the text can still be copied by hand if the browser
  // refuses access to the clipboard.
  report.select()
  navigator.clipboard.writeText(report.value).then(
    () => (status.textContent = 'Copied.'),
    () => (status.textContent = 'Select the text below and copy it.'),
  )
})
