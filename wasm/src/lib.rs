//! Graph kernels compiled to a WebAssembly module with no imports.
//!
//! There is no allocator and no wasm-bindgen: the caller places every array in
//! linear memory above `__heap_base` and passes the addresses in. The code
//! that does so is `src/analysis/wasm/`, one file per kernel.
#![no_std]

use core::arch::wasm32::*;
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

/// Squared distances below this count as this, to bound the repulsion.
const MIN_SQUARED_DISTANCE: f64 = 1e-4;

/// Fruchterman-Reingold over all pairs of nodes. Same computation as
/// `src/analysis/js/layout.ts`, which explains it, down to the last bit.
///
/// Two nodes are computed at once, one per SIMD lane. Each lane adds up its
/// forces in the same order as the scalar code, so vectorizing does not change
/// the rounding.
///
/// `x` and `y` must hold the starting positions, and receive the result.
///
/// # Safety
///
/// Every pointer must be aligned and address a distinct array inside linear
/// memory: `n + 1` offsets, `offsets[n]` sources, and `n` elements each for
/// `x`, `y`, `next_x` and `next_y`.
#[no_mangle]
#[target_feature(enable = "simd128")]
pub unsafe extern "C" fn layout(
    n: usize,
    offsets: *const u32,
    sources: *const u32,
    x: *mut f64,
    y: *mut f64,
    next_x: *mut f64,
    next_y: *mut f64,
    gravity: f64,
    iterations: u32,
    initial_temperature: f64,
) {
    let offsets = from_raw_parts(offsets, n + 1);
    let sources = from_raw_parts(sources, offsets[n] as usize);
    let result_x = from_raw_parts_mut(x, n);
    let result_y = from_raw_parts_mut(y, n);
    let scratch_x = from_raw_parts_mut(next_x, n);
    let scratch_y = from_raw_parts_mut(next_y, n);

    {
        let (mut x, mut next_x) = (&mut *result_x, &mut *scratch_x);
        let (mut y, mut next_y) = (&mut *result_y, &mut *scratch_y);

        for iteration in 0..iterations {
            let temperature =
                initial_temperature * (1.0 - iteration as f64 / iterations as f64);

            let mut first = 0;
            while first < n {
                // With an odd n, the last node fills both lanes.
                let pair = [first, (first + 1).min(n - 1)];
                let (fx, fy) = repulsion(x, y, pair);
                for lane in 0..2 {
                    let i = pair[lane];
                    let (mut fx, mut fy) = (fx[lane], fy[lane]);
                    for &j in &sources[offsets[i] as usize..offsets[i + 1] as usize] {
                        let dx = x[i] - x[j as usize];
                        let dy = y[i] - y[j as usize];
                        let distance = sqrt(dx * dx + dy * dy);
                        fx -= dx * distance;
                        fy -= dy * distance;
                    }
                    fx -= gravity * x[i];
                    fy -= gravity * y[i];

                    let force = sqrt(fx * fx + fy * fy);
                    let step = if force > temperature {
                        temperature / force
                    } else {
                        1.0
                    };
                    next_x[i] = x[i] + fx * step;
                    next_y[i] = y[i] + fy * step;
                }
                first += 2;
            }

            core::mem::swap(&mut x, &mut next_x);
            core::mem::swap(&mut y, &mut next_y);
        }
    }

    // An odd number of swaps leaves the result in the scratch arrays.
    if iterations % 2 == 1 {
        result_x.copy_from_slice(scratch_x);
        result_y.copy_from_slice(scratch_y);
    }
}

/// The repulsion of all nodes on the two nodes in `pair`, as x and y parts.
#[inline]
#[target_feature(enable = "simd128")]
fn repulsion(x: &[f64], y: &[f64], pair: [usize; 2]) -> ([f64; 2], [f64; 2]) {
    let xi = f64x2(x[pair[0]], x[pair[1]]);
    let yi = f64x2(y[pair[0]], y[pair[1]]);
    let minimum = f64x2_splat(MIN_SQUARED_DISTANCE);
    let one = f64x2_splat(1.0);
    let mut fx = f64x2_splat(0.0);
    let mut fy = f64x2_splat(0.0);
    for (&xj, &yj) in x.iter().zip(y) {
        let dx = f64x2_sub(xi, f64x2_splat(xj));
        let dy = f64x2_sub(yi, f64x2_splat(yj));
        let squared = f64x2_add(f64x2_mul(dx, dx), f64x2_mul(dy, dy));
        let scale = f64x2_div(one, f64x2_pmax(squared, minimum));
        fx = f64x2_add(fx, f64x2_mul(dx, scale));
        fy = f64x2_add(fy, f64x2_mul(dy, scale));
    }
    (
        [f64x2_extract_lane::<0>(fx), f64x2_extract_lane::<1>(fx)],
        [f64x2_extract_lane::<0>(fy), f64x2_extract_lane::<1>(fy)],
    )
}

/// `f64::sqrt` is not in `core`; WebAssembly has an instruction for it.
#[inline]
#[target_feature(enable = "simd128")]
fn sqrt(value: f64) -> f64 {
    f64x2_extract_lane::<0>(f64x2_sqrt(f64x2_splat(value)))
}
