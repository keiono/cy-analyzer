// Builds one HTML file per benchmark with nothing to load, so it can be opened
// by double-clicking it: no server, no Cytoscape Web.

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

const template = readFileSync(`${root}bench/template.html`, 'utf8')
mkdirSync(`${root}bench/dist`, { recursive: true })
for (const [algorithm, title] of [
  ['pagerank', 'PageRank'],
  ['betweenness', 'Betweenness'],
  ['leiden', 'Leiden'],
]) {
  const html = template
    .replaceAll('{{TITLE}}', title)
    .replace('{{ALGORITHM}}', algorithm)
    // A function, because "$&" and the like are special in a replacement string.
    .replace('/* BENCHMARK_SCRIPT */', () => script)
  const file = `${root}bench/dist/${algorithm}-benchmark.html`
  writeFileSync(file, html)
  process.stdout.write(`${file}: ${html.length} bytes\n`)
}
