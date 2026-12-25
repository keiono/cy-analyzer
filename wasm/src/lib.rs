//! Graph kernels compiled to a WebAssembly module with no imports.
//!
//! There is no allocator and no wasm-bindgen: the caller places every array in
//! linear memory above `__heap_base` and passes the addresses in. The matching
//! layout code is `src/analysis/wasm/pagerank.ts`.
#![no_std]

use core::slice::{from_raw_parts, from_raw_parts_mut};

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
}

/// PageRank by power iteration. Same recurrence as `src/analysis/js/pagerank.ts`.
///
/// `rank` must hold the starting vector. The result is written back to `rank`,
/// the L1 change of the last iteration to `error_out`, and the number of
/// iterations is returned.
///
/// # Safety
///
/// Every pointer must be aligned and address a distinct array inside linear
/// memory: `n + 1` offsets, `offsets[n]` sources, and `n` elements each for
/// `inverse_out_degree`, `rank`, `next` and `contribution`.
#[no_mangle]
pub unsafe extern "C" fn pagerank(
    n: usize,
    offsets: *const u32,
    sources: *const u32,
    inverse_out_degree: *const f64,
    rank: *mut f64,
    next: *mut f64,
    contribution: *mut f64,
    damping: f64,
    tolerance: f64,
    max_iterations: u32,
    error_out: *mut f64,
) -> u32 {
    let offsets = from_raw_parts(offsets, n + 1);
    let sources = from_raw_parts(sources, offsets[n] as usize);
    let inverse_out_degree = from_raw_parts(inverse_out_degree, n);
    let result = from_raw_parts_mut(rank, n);
    let scratch = from_raw_parts_mut(next, n);
    let contribution = from_raw_parts_mut(contribution, n);

    let mut iterations = 0;
    let mut error = f64::INFINITY;
    {
        let mut rank = &mut *result;
        let mut next = &mut *scratch;

        while iterations < max_iterations && error >= tolerance {
            let mut dangling = 0.0;
            for ((c, &r), &inverse) in contribution
                .iter_mut()
                .zip(rank.iter())
                .zip(inverse_out_degree)
            {
                *c = r * inverse;
                if inverse == 0.0 {
                    dangling += r;
                }
            }

            let base = (1.0 - damping + damping * dangling) / n as f64;
            error = 0.0;
            for ((value, &previous), range) in
                next.iter_mut().zip(rank.iter()).zip(offsets.windows(2))
            {
                let mut sum = 0.0;
                for &source in &sources[range[0] as usize..range[1] as usize] {
                    sum += contribution[source as usize];
                }
                *value = base + damping * sum;
                error += (*value - previous).abs();
            }

            core::mem::swap(&mut rank, &mut next);
            iterations += 1;
        }
    }

    // An odd number of swaps leaves the result in the scratch array.
    if iterations % 2 == 1 {
        result.copy_from_slice(scratch);
    }
    *error_out = error;
    iterations
}
