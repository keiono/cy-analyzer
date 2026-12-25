// Compiles wasm/ and writes the module as base64 into a TypeScript file.
//
// Base64, because the worker runs from a blob, which has no location to resolve
// a separate .wasm file against. The result is committed, so only someone
// changing the Rust code needs a Rust toolchain:
//
//   rustup target add wasm32-unknown-unknown

import { execFileSync } from 'node:child_process'
import { readFileSync, writeFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

const crate = fileURLToPath(new URL('../wasm', import.meta.url))
const built = `${crate}/target/wasm32-unknown-unknown/release/cy_analyzer_kernels.wasm`
const output = fileURLToPath(
  new URL('../src/analysis/wasm/kernels.generated.ts', import.meta.url),
)

execFileSync(
  'cargo',
  ['build', '--release', '--locked', '--target', 'wasm32-unknown-unknown'],
  { cwd: crate, stdio: 'inherit' },
)
const wasm = readFileSync(built)
writeFileSync(
  output,
  `// Generated from wasm/ by "npm run build:wasm". Do not edit.
export const KERNELS_WASM_BASE64 =
  '${wasm.toString('base64')}'
`,
)
process.stdout.write(`${output}: ${wasm.length} bytes of WebAssembly\n`)
