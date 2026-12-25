import {
  Box,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableRow,
} from '@mui/material'
import type { ReactNode } from 'react'

import type { Backend } from '../analysis/types'

export const BACKEND_LABEL: Record<Backend, string> = {
  js: 'Web Worker (TypeScript)',
  wasm: 'WebAssembly (Rust)',
  webgpu: 'WebGPU',
}

export const messageOf = (cause: unknown): string =>
  cause instanceof Error ? cause.message : String(cause)

export const milliseconds = (value: number): string => `${value.toFixed(1)} ms`

/** The numbers of one finished run, with anything else about it below them. */
export const Results = ({
  backend,
  rows,
  children,
}: {
  backend: Backend
  rows: Array<[name: string, value: string]>
  children?: ReactNode
}): JSX.Element => (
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
    {children}
  </Box>
)
