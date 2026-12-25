// Builds the benchmark into one HTML file with nothing to load, so it can be
// opened by double-clicking it: no server, no Cytoscape Web.

import { execFileSync } from 'node:child_process'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

import { build } from 'vite'

const root = fileURLToPath(new URL('..', import.meta.url))

// "-dirty" marks a build with uncommitted changes.
const commit = execFileSync(
  'git',
  ['describe', '--always', '--dirty', '--exclude=*'],
  { cwd: root, encoding: 'utf8' },
).trim()

const [{ output }] = await build({
  root,
  // Not vite.config.ts, which builds the federated app.
  configFile: false,
  logLevel: 'warn',
  define: { __BUILD__: JSON.stringify(commit) },
  build: {
    write: false,
    target: 'esnext',
    lib: { entry: 'bench/main.ts', formats: ['iife'], name: 'bench' },
  },
})
const script = output
  .find(({ type }) => type === 'chunk')
  .code // "</script" inside the code would end the element early.
  .replaceAll('</script', '<\\/script')

const html = readFileSync(`${root}bench/template.html`, 'utf8').replace(
  '/* BENCHMARK_SCRIPT */',
  // A function, because "$&" and the like are special in a replacement string.
  () => script,
)
mkdirSync(`${root}bench/dist`, { recursive: true })
const file = `${root}bench/dist/pagerank-benchmark.html`
writeFileSync(file, html)
process.stdout.write(`${file}: ${html.length} bytes\n`)
