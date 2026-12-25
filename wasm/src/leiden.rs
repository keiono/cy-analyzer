//! The steps of Leiden community detection. Same computation as
//! `src/analysis/js/leiden.ts`, which explains it, down to the last bit. What
//! runs them, and in which order, is `src/analysis/leidenDriver.ts`.

/// The arrays, all in linear memory. The order is that of `WORKSPACE_FIELDS`.
#[repr(C)]
pub struct Workspace {
    weights: *mut f64,
    next_weights: *mut f64,
    strengths: *mut f64,
    next_strengths: *mut f64,
    community_strength: *mut f64,
    refined_strength: *mut f64,
    refined_cut: *mut f64,
    neighbor_weight: *mut f64,
    chance: *mut f64,
    offsets: *mut u32,
    next_offsets: *mut u32,
    targets: *mut u32,
    next_targets: *mut u32,
    community: *mut u32,
    community_size: *mut u32,
    empty_communities: *mut u32,
    refined: *mut u32,
    refined_size: *mut u32,
    queue: *mut u32,
    is_queued: *mut u32,
    neighbors: *mut u32,
    new_index: *mut u32,
    member_offsets: *mut u32,
    members: *mut u32,
    membership: *mut u32,
    state: *mut u32,
}

// Indices into `state`.
const HEAD: usize = 0;
const QUEUE_LENGTH: usize = 1;
const EMPTY_COUNT: usize = 2;
const RANDOM: usize = 3;
const MOVES: usize = 4;

const MIN_GAIN: f64 = 1e-9;
const THETA: f64 = 0.01;

/// Element `index` of an array of the workspace. Not bounds-checked: the
/// indices come from the graph, which TypeScript has checked.
macro_rules! at {
    ($array:expr, $index:expr) => {
        *$array.add($index as usize)
    };
}

unsafe fn random(state: *mut u32) -> u32 {
    let mut x = at!(state, RANDOM);
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    at!(state, RANDOM) = x;
    x
}

unsafe fn shuffle_nodes(w: &Workspace, node_count: usize) {
    for i in 0..node_count {
        at!(w.queue, i) = i as u32;
    }
    for i in (1..node_count).rev() {
        let j = random(w.state) as usize % (i + 1);
        core::ptr::swap(w.queue.add(i), w.queue.add(j));
    }
}

fn exp(x: f64) -> f64 {
    let mut y = 1.0 + x / 1024.0;
    if y < 0.0 {
        y = 0.0;
    }
    for _ in 0..10 {
        y *= y;
    }
    y
}

/// # Safety
///
/// For this and all functions below: the workspace must hold the addresses of
/// distinct, aligned arrays of the lengths in `WORKSPACE_FIELDS`, with a valid
/// graph and partition in them, and the ranges must be inside it.
#[no_mangle]
pub unsafe extern "C" fn leiden_start_moving(w: &Workspace, node_count: usize) {
    for c in 0..node_count {
        at!(w.community_strength, c) = 0.0;
        at!(w.community_size, c) = 0;
        at!(w.is_queued, c) = 1;
    }
    for v in 0..node_count {
        let c = at!(w.community, v);
        at!(w.community_strength, c) += at!(w.strengths, v);
        at!(w.community_size, c) += 1;
    }
    let mut empty = 0;
    for c in 0..node_count {
        if at!(w.community_size, c) == 0 {
            at!(w.empty_communities, empty) = c as u32;
            empty += 1;
        }
    }
    at!(w.state, EMPTY_COUNT) = empty;

    shuffle_nodes(w, node_count);
    at!(w.state, HEAD) = 0;
    at!(w.state, QUEUE_LENGTH) = node_count as u32;
}

#[no_mangle]
pub unsafe extern "C" fn leiden_move(
    w: &Workspace,
    node_count: usize,
    resolution: f64,
    limit: usize,
) -> usize {
    let mut head = at!(w.state, HEAD) as usize;
    let mut length = at!(w.state, QUEUE_LENGTH) as usize;
    let mut empty = at!(w.state, EMPTY_COUNT);

    let mut taken = 0;
    while taken < limit && length > 0 {
        taken += 1;
        let v = at!(w.queue, head);
        head = if head + 1 == node_count { 0 } else { head + 1 };
        length -= 1;
        at!(w.is_queued, v) = 0;

        let old = at!(w.community, v);
        let strength = at!(w.strengths, v);
        at!(w.community_strength, old) -= strength;
        at!(w.community_size, old) -= 1;

        let arcs = at!(w.offsets, v)..at!(w.offsets, v + 1);
        let mut found = 0;
        for k in arcs.clone() {
            let c = at!(w.community, at!(w.targets, k));
            if at!(w.neighbor_weight, c) == 0.0 {
                at!(w.neighbors, found) = c;
                found += 1;
            }
            at!(w.neighbor_weight, c) += at!(w.weights, k);
        }
        let scale = resolution * strength;
        let mut best = old;
        let mut best_gain =
            at!(w.neighbor_weight, old) - scale * at!(w.community_strength, old);
        for i in 0..found {
            let c = at!(w.neighbors, i);
            let gain = at!(w.neighbor_weight, c) - scale * at!(w.community_strength, c);
            if gain > best_gain + MIN_GAIN {
                best = c;
                best_gain = gain;
            }
            at!(w.neighbor_weight, c) = 0.0;
        }
        if best_gain < -MIN_GAIN {
            empty -= 1;
            best = at!(w.empty_communities, empty);
        }

        at!(w.community_strength, best) += strength;
        at!(w.community_size, best) += 1;
        if best == old {
            continue;
        }

        if at!(w.community_size, old) == 0 {
            at!(w.empty_communities, empty) = old;
            empty += 1;
        }
        at!(w.community, v) = best;
        at!(w.state, MOVES) += 1;
        for k in arcs {
            let u = at!(w.targets, k);
            if at!(w.is_queued, u) == 0 && at!(w.community, u) != best {
                let tail = head + length;
                let tail = if tail >= node_count { tail - node_count } else { tail };
                at!(w.queue, tail) = u;
                at!(w.is_queued, u) = 1;
                length += 1;
            }
        }
    }

    at!(w.state, HEAD) = head as u32;
    at!(w.state, QUEUE_LENGTH) = length as u32;
    at!(w.state, EMPTY_COUNT) = empty;
    length
}

#[no_mangle]
pub unsafe extern "C" fn leiden_start_refining(w: &Workspace, node_count: usize) {
    for v in 0..node_count {
        at!(w.refined, v) = v as u32;
        at!(w.refined_size, v) = 1;
        at!(w.refined_strength, v) = at!(w.strengths, v);
    }
    shuffle_nodes(w, node_count);
}

#[no_mangle]
pub unsafe extern "C" fn leiden_weigh_cuts(w: &Workspace, first: usize, last: usize) {
    for v in first..last {
        let c = at!(w.community, v);
        let mut cut = 0.0;
        for k in at!(w.offsets, v)..at!(w.offsets, v + 1) {
            if at!(w.community, at!(w.targets, k)) == c {
                cut += at!(w.weights, k);
            }
        }
        at!(w.refined_cut, v) = cut;
    }
}

#[no_mangle]
pub unsafe extern "C" fn leiden_refine(w: &Workspace, first: usize, last: usize, resolution: f64) {
    for i in first..last {
        let v = at!(w.queue, i);
        if at!(w.refined_size, at!(w.refined, v)) != 1 {
            continue;
        }
        let c = at!(w.community, v);
        let total = at!(w.community_strength, c);
        let strength = at!(w.strengths, v);
        let scale = resolution * strength;
        if at!(w.refined_cut, v) < scale * (total - strength) {
            continue;
        }

        let mut found = 0;
        for k in at!(w.offsets, v)..at!(w.offsets, v + 1) {
            let u = at!(w.targets, k);
            if at!(w.community, u) != c {
                continue;
            }
            let r = at!(w.refined, u);
            if at!(w.neighbor_weight, r) == 0.0 {
                at!(w.neighbors, found) = r;
                found += 1;
            }
            at!(w.neighbor_weight, r) += at!(w.weights, k);
        }

        let mut best_gain = 0.0;
        for j in 0..found {
            let r = at!(w.neighbors, j);
            let s = at!(w.refined_strength, r);
            let is_well_connected = at!(w.refined_cut, r) >= resolution * s * (total - s);
            let gain = if is_well_connected {
                at!(w.neighbor_weight, r) - scale * s
            } else {
                -1.0
            };
            at!(w.chance, j) = gain;
            if gain > best_gain {
                best_gain = gain;
            }
        }
        let alone = if best_gain > 0.0 { 0.0 } else { 1.0 };
        let mut sum = alone;
        for j in 0..found {
            let gain = at!(w.chance, j);
            let chance = if gain < 0.0 {
                0.0
            } else {
                exp((gain - best_gain) / THETA)
            };
            at!(w.chance, j) = chance;
            sum += chance;
        }

        let mut left = random(w.state) as f64 / 4294967296.0 * sum - alone;
        let mut chosen = v;
        let mut weight = 0.0;
        for j in 0..found {
            let r = at!(w.neighbors, j);
            let chance = at!(w.chance, j);
            if left >= 0.0 && chance > 0.0 {
                chosen = r;
                weight = at!(w.neighbor_weight, r);
                left -= chance;
            }
            at!(w.neighbor_weight, r) = 0.0;
        }
        if chosen == v {
            continue;
        }

        at!(w.refined, v) = chosen;
        at!(w.refined_size, v) = 0;
        at!(w.refined_size, chosen) += 1;
        at!(w.refined_strength, chosen) += strength;
        at!(w.refined_cut, chosen) += at!(w.refined_cut, v) - 2.0 * weight;
    }
}

#[no_mangle]
pub unsafe extern "C" fn leiden_contract(
    w: &Workspace,
    node_count: usize,
    first_level_node_count: usize,
) -> usize {
    let mut count = 0;
    let mut start = 0;
    for r in 0..node_count {
        if at!(w.refined_size, r) == 0 {
            continue;
        }
        at!(w.new_index, r) = count as u32;
        at!(w.next_strengths, count) = at!(w.refined_strength, r);
        at!(w.member_offsets, count) = start;
        start += at!(w.refined_size, r);
        at!(w.community, count) = at!(w.community, r);
        count += 1;
    }
    at!(w.member_offsets, count) = start;

    for v in 0..node_count {
        let row = w.member_offsets.add(at!(w.new_index, at!(w.refined, v)) as usize);
        at!(w.members, *row) = v as u32;
        *row += 1;
    }
    for i in (1..=count).rev() {
        at!(w.member_offsets, i) = at!(w.member_offsets, i - 1);
    }
    at!(w.member_offsets, 0) = 0;

    for i in 0..first_level_node_count {
        let node = at!(w.membership, i);
        at!(w.membership, i) = at!(w.new_index, at!(w.refined, node));
    }

    for c in 0..node_count {
        at!(w.community_size, c) = 0;
    }
    let mut communities = 0;
    for i in 0..count {
        let c = at!(w.community, i);
        if at!(w.community_size, c) == 0 {
            communities += 1;
            at!(w.community_size, c) = communities;
        }
        at!(w.community, i) = at!(w.community_size, c) - 1;
    }
    at!(w.next_offsets, 0) = 0;
    count
}

#[no_mangle]
pub unsafe extern "C" fn leiden_aggregate(w: &Workspace, first: usize, last: usize) {
    let mut end = at!(w.next_offsets, first);
    for i in first..last {
        let mut found = 0;
        for m in at!(w.member_offsets, i)..at!(w.member_offsets, i + 1) {
            let v = at!(w.members, m);
            for k in at!(w.offsets, v)..at!(w.offsets, v + 1) {
                let j = at!(w.new_index, at!(w.refined, at!(w.targets, k)));
                if j as usize == i {
                    continue;
                }
                if at!(w.neighbor_weight, j) == 0.0 {
                    at!(w.neighbors, found) = j;
                    found += 1;
                }
                at!(w.neighbor_weight, j) += at!(w.weights, k);
            }
        }
        for k in 0..found {
            let j = at!(w.neighbors, k);
            at!(w.next_targets, end) = j;
            at!(w.next_weights, end) = at!(w.neighbor_weight, j);
            at!(w.neighbor_weight, j) = 0.0;
            end += 1;
        }
        at!(w.next_offsets, i + 1) = end;
    }
}
