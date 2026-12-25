//! Graph kernels compiled to a WebAssembly module with no imports.
//!
//! There is no allocator and no wasm-bindgen: the caller places every array in
//! linear memory above `__heap_base` and passes the addresses in. The code
//! that does so is `src/analysis/wasm/`, one file per kernel.
#![no_std]

mod leiden;

use core::arch::wasm32::*;
use core::slice::{from_raw_parts, from_raw_parts_mut};

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
}

/// One iteration of PageRank. Same recurrence as `src/analysis/js/pagerank.ts`.
///
/// Reads the ranks from `rank`, writes the new ones to `next` and returns the
/// L1 norm of the change.
///
/// The caller loops over the iterations, because a browser starts with quickly
/// compiled, slow code and switches to the optimized code only when a function
/// is called again.
///
/// # Safety
///
/// Every pointer must be aligned and address a distinct array inside linear
/// memory: `n + 1` offsets, `offsets[n]` sources, and `n` elements each for
/// `inverse_out_degree`, `rank`, `next` and `contribution`.
#[no_mangle]
pub unsafe extern "C" fn pagerank_step(
    n: usize,
    offsets: *const u32,
    sources: *const u32,
    inverse_out_degree: *const f64,
    rank: *const f64,
    next: *mut f64,
    contribution: *mut f64,
    damping: f64,
) -> f64 {
    let offsets = from_raw_parts(offsets, n + 1);
    let sources = from_raw_parts(sources, offsets[n] as usize);
    let inverse_out_degree = from_raw_parts(inverse_out_degree, n);
    let rank = from_raw_parts(rank, n);
    let next = from_raw_parts_mut(next, n);
    let contribution = from_raw_parts_mut(contribution, n);

    let mut dangling = 0.0;
    for ((c, &r), &inverse) in contribution.iter_mut().zip(rank).zip(inverse_out_degree) {
        *c = r * inverse;
        if inverse == 0.0 {
            dangling += r;
        }
    }

    let base = (1.0 - damping + damping * dangling) / n as f64;
    let mut error = 0.0;
    for ((value, &previous), range) in next.iter_mut().zip(rank).zip(offsets.windows(2)) {
        let mut sum = 0.0;
        for &source in &sources[range[0] as usize..range[1] as usize] {
            sum += contribution[source as usize];
        }
        *value = base + damping * sum;
        error += (*value - previous).abs();
    }
    error
}

/// Squared distances below this count as this, to bound the repulsion.
const MIN_SQUARED_DISTANCE: f64 = 1e-4;

/// One iteration of Fruchterman-Reingold over all pairs of nodes. Same
/// computation as `src/analysis/js/layout.ts`, which explains it, down to the
/// last bit.
///
/// The caller loops over the iterations, because a browser starts with quickly
/// compiled, slow code and switches to the optimized code only when a function
/// is called again.
///
/// Two nodes are computed at once, one per SIMD lane. Each lane adds up its
/// forces in the same order as the scalar code, so vectorizing does not change
/// the rounding.
///
/// # Safety
///
/// Every pointer must be aligned and address a distinct array inside linear
/// memory: `n + 1` offsets, `offsets[n]` sources, and `n` elements each for
/// `x`, `y`, `next_x` and `next_y`.
#[no_mangle]
#[target_feature(enable = "simd128")]
pub unsafe extern "C" fn layout_step(
    n: usize,
    offsets: *const u32,
    sources: *const u32,
    x: *const f64,
    y: *const f64,
    next_x: *mut f64,
    next_y: *mut f64,
    gravity: f64,
    temperature: f64,
) {
    let offsets = from_raw_parts(offsets, n + 1);
    let sources = from_raw_parts(sources, offsets[n] as usize);
    let x = from_raw_parts(x, n);
    let y = from_raw_parts(y, n);
    let next_x = from_raw_parts_mut(next_x, n);
    let next_y = from_raw_parts_mut(next_y, n);

    for first in (0..n).step_by(2) {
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

/// Not reached yet, in `distance`.
const UNREACHED: u32 = u32::MAX;

/// Add what one source node contributes to the betweenness of all others. Same
/// computation as `src/analysis/js/betweenness.ts`, which explains it, down to
/// the last bit.
///
/// The caller loops over the sources, because a browser starts with quickly
/// compiled, slow code and switches to the optimized code only when a function
/// is called again.
///
/// # Safety
///
/// Every pointer must be aligned and address a distinct array inside linear
/// memory: `n + 1` offsets, `offsets[n]` targets, and `n` elements each for the
/// others. Every element of `distance` must be `UNREACHED`, and is again when
/// this returns.
#[no_mangle]
pub unsafe extern "C" fn betweenness_source(
    n: usize,
    offsets: *const u32,
    targets: *const u32,
    source: usize,
    distance: *mut u32,
    paths: *mut f64,
    share: *mut f64,
    queue: *mut u32,
    scores: *mut f64,
) {
    let offsets = from_raw_parts(offsets, n + 1);
    let targets = from_raw_parts(targets, offsets[n] as usize);
    let distance = from_raw_parts_mut(distance, n);
    let paths = from_raw_parts_mut(paths, n);
    let share = from_raw_parts_mut(share, n);
    let queue = from_raw_parts_mut(queue, n);
    let scores = from_raw_parts_mut(scores, n);
    let successors = |v: usize| &targets[offsets[v] as usize..offsets[v + 1] as usize];

    distance[source] = 0;
    paths[source] = 1.0;
    queue[0] = source as u32;
    let mut reached = 1;

    let mut head = 0;
    while head < reached {
        let v = queue[head] as usize;
        head += 1;
        let next = distance[v] + 1;
        let paths_to_v = paths[v];
        for &w in successors(v) {
            let w = w as usize;
            if distance[w] == UNREACHED {
                distance[w] = next;
                paths[w] = paths_to_v;
                queue[reached] = w as u32;
                reached += 1;
            } else if distance[w] == next {
                paths[w] += paths_to_v;
            }
        }
    }

    // The source itself, at queue[0], is an end of these paths, not between.
    for &v in queue[1..reached].iter().rev() {
        let v = v as usize;
        let next = distance[v] + 1;
        let mut sum = 0.0;
        for &w in successors(v) {
            if distance[w as usize] == next {
                sum += share[w as usize];
            }
        }
        share[v] = 1.0 / paths[v] + sum;
        scores[v] += paths[v] * sum;
    }

    for &v in &queue[..reached] {
        distance[v as usize] = UNREACHED;
    }
}
