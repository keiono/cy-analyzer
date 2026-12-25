import { KERNELS_WASM_BASE64 } from './kernels.generated'

/** What the module exports besides its kernels. */
export interface HeapExports {
  memory: WebAssembly.Memory
  __heap_base: WebAssembly.Global
}

const WASM_PAGE_BYTES = 65536

let compiled: Promise<WebAssembly.Module> | undefined

/** The module with every kernel, compiled on first use. */
export const getKernelModule = (): Promise<WebAssembly.Module> => {
  compiled ??= WebAssembly.compile(
    Uint8Array.from(atob(KERNELS_WASM_BASE64), (c) => c.charCodeAt(0)),
  )
  return compiled
}

/** Lays out a kernel's arrays in the memory of a fresh instance. */
export const createHeap = ({ memory, __heap_base }: HeapExports) => {
  let end = __heap_base.value as number
  return {
    /** Set bytes aside and return their address, aligned to 8. */
    reserve(bytes: number): number {
      const address = Math.ceil(end / 8) * 8
      end = address + bytes
      return address
    },
    /**
     * Grow the memory to hold everything reserved. Create views only on the
     * buffer this returns: growing detaches the previous one.
     */
    commit(): ArrayBuffer {
      const missing = end - memory.buffer.byteLength
      if (missing > 0) memory.grow(Math.ceil(missing / WASM_PAGE_BYTES))
      return memory.buffer
    },
  }
}
