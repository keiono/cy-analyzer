import { THETA } from '../js/leiden'

export const WORKGROUP_SIZE = 64
/** Numbers one invocation adds up in a prefix sum. */
export const BLOCK = 64

/**
 * All weights and strengths are whole numbers, and WGSL has no 64-bit floats.
 * So sums are kept as u32, which is exact, and only gains are computed as f32.
 *
 * `arcs` holds the target and the weight of each CSR entry.
 */
const PARAMS = /* wgsl */ `
struct Params {
  nodeCount: u32,
  resolution: f32,
  round: u32,
}
@group(0) @binding(0) var<uniform> params: Params;

/** Mixes two numbers into 32 random bits (PCG). */
fn hash(a: u32, b: u32) -> u32 {
  var x = a * 747796405u + b * 2891336453u + 277803737u;
  x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  x = (x >> 22u) ^ x;
  x = (x ^ (a + 0x9e3779b9u)) * 747796405u;
  return x ^ (x >> 16u);
}
`

/**
 * A hash table per node, with two places per CSR entry of the node, so that it
 * never fills up. A place holds a community + 1, or 0, and a sum of weights.
 */
const NODE_TABLE = /* wgsl */ `
fn clearTable(first: u32, last: u32) {
  for (var i = 2u * first; i < 2u * last; i++) { table[i] = vec2u(0u); }
}
fn addToTable(first: u32, last: u32, label: u32, weight: u32) {
  let size = 2u * (last - first);
  var i = hash(label, 0u) % size;
  loop {
    let place = 2u * first + i;
    let key = table[place].x;
    if (key == 0u || key == label + 1u) {
      table[place] = vec2u(label + 1u, table[place].y + weight);
      return;
    }
    i = select(i + 1u, 0u, i + 1u == size);
  }
}
`

const MAIN = (body: string, count = 'params.nodeCount'): string => /* wgsl */ `
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) id: vec3u) {
  let v = id.x;
  if (v >= ${count}) { return; }
  ${body}
}
`

/** Sum up the strength of each community. It starts as zeros. */
export const SUM_COMMUNITIES = /* wgsl */ `
${PARAMS}
@group(0) @binding(1) var<storage, read> strengths: array<u32>;
@group(0) @binding(2) var<storage, read> community: array<u32>;
@group(0) @binding(3) var<storage, read_write> total: array<atomic<u32>>;
${MAIN('atomicAdd(&total[community[v]], strengths[v]);')}
`

/**
 * Moving, first half: each node picks the community that gains most, all of
 * them at the same time and from the same state.
 *
 * Neighbours that do so together can swap places for ever, or crowd into one
 * community. Therefore only a random half of the nodes picks in each round.
 */
export const PICK_COMMUNITY = /* wgsl */ `
${PARAMS}
@group(0) @binding(1) var<storage, read> offsets: array<u32>;
@group(0) @binding(2) var<storage, read> arcs: array<vec2u>;
@group(0) @binding(3) var<storage, read> strengths: array<u32>;
@group(0) @binding(4) var<storage, read> community: array<u32>;
@group(0) @binding(5) var<storage, read> total: array<u32>;
@group(0) @binding(6) var<storage, read_write> picked: array<u32>;
@group(0) @binding(7) var<storage, read_write> isActive: array<u32>;
@group(0) @binding(8) var<storage, read_write> table: array<vec2u>;
${NODE_TABLE}
${MAIN(/* wgsl */ `
  let old = community[v];
  picked[v] = old;
  let first = offsets[v];
  let last = offsets[v + 1];
  if (isActive[v] == 0u || first == last) { return; }
  if ((hash(v, params.round) & 1u) == 0u) { return; }
  isActive[v] = 0u;

  clearTable(first, last);
  // Its own community is a choice even without a neighbour in it.
  var inOld = 0u;
  for (var k = first; k < last; k++) {
    let c = community[arcs[k].x];
    if (c == old) { inOld += arcs[k].y; }
    else { addToTable(first, last, c, arcs[k].y); }
  }
  let scale = params.resolution * f32(strengths[v]);
  var best = old;
  var bestGain = f32(inOld) - scale * f32(total[old] - strengths[v]);
  // Below this a difference may be rounding.
  bestGain += 1e-5 * (1.0 + abs(bestGain));
  for (var i = 2u * first; i < 2u * last; i++) {
    if (table[i].x == 0u) { continue; }
    let c = table[i].x - 1u;
    let gain = f32(table[i].y) - scale * f32(total[c]);
    if (gain > bestGain || (gain == bestGain && c < best)) {
      best = c;
      bestGain = gain;
    }
  }
  // Being alone gains 0. The community with the node's own number is one that
  // only this node can pick, if it is empty.
  if (bestGain < 0.0 && total[v] == 0u) { best = v; }
  picked[v] = best;
`)}
`

/** Moving, second half: carry the moves out, and wake up the neighbours. */
export const MOVE = /* wgsl */ `
${PARAMS}
@group(0) @binding(1) var<storage, read> offsets: array<u32>;
@group(0) @binding(2) var<storage, read> arcs: array<vec2u>;
@group(0) @binding(3) var<storage, read> strengths: array<u32>;
@group(0) @binding(4) var<storage, read_write> community: array<u32>;
@group(0) @binding(5) var<storage, read_write> total: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read> picked: array<u32>;
@group(0) @binding(7) var<storage, read_write> isActive: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> moved: atomic<u32>;
${MAIN(/* wgsl */ `
  let old = community[v];
  let goal = picked[v];
  if (old == goal) { return; }
  atomicSub(&total[old], strengths[v]);
  atomicAdd(&total[goal], strengths[v]);
  community[v] = goal;
  atomicAdd(&moved, 1u);
  for (var k = offsets[v]; k < offsets[v + 1]; k++) {
    let u = arcs[k].x;
    if (picked[u] != goal) { atomicStore(&isActive[u], 1u); }
  }
`)}
`

const PART = (type: string): string => /* wgsl */ `
/** A refined community. It has the number of one of its nodes. */
struct Part {
  strength: ${type},
  size: ${type},
  /** Weight of the edges to the rest of its community. */
  cut: ${type},
}
`

export const START_PARTS = /* wgsl */ `
${PARAMS}
${PART('u32')}
@group(0) @binding(1) var<storage, read> strengths: array<u32>;
@group(0) @binding(2) var<storage, read_write> refined: array<u32>;
@group(0) @binding(3) var<storage, read_write> parts: array<Part>;
${MAIN('refined[v] = v; parts[v] = Part(strengths[v], 1u, 0u);')}
`

export const CLEAR_CUTS = /* wgsl */ `
${PARAMS}
${PART('u32')}
@group(0) @binding(1) var<storage, read_write> parts: array<Part>;
${MAIN('parts[v].cut = 0u;')}
`

/** Computed anew in each round, since many nodes may join a part at once. */
export const WEIGH_CUTS = /* wgsl */ `
${PARAMS}
${PART('atomic<u32>')}
@group(0) @binding(1) var<storage, read> offsets: array<u32>;
@group(0) @binding(2) var<storage, read> arcs: array<vec2u>;
@group(0) @binding(3) var<storage, read> community: array<u32>;
@group(0) @binding(4) var<storage, read> refined: array<u32>;
@group(0) @binding(5) var<storage, read_write> parts: array<Part>;
${MAIN(/* wgsl */ `
  var cut = 0u;
  for (var k = offsets[v]; k < offsets[v + 1]; k++) {
    let u = arcs[k].x;
    if (community[u] == community[v] && refined[u] != refined[v]) {
      cut += arcs[k].y;
    }
  }
  atomicAdd(&parts[refined[v]].cut, cut);
`)}
`

/**
 * Refining, first half: each node that is still alone picks a part to join.
 *
 * In every round a coin decides for each part whether it only receives nodes
 * or, if it is a single node, only leaves. So no node joins a part that is
 * going away at the same time, and every part stays connected.
 *
 * The pick is random as in the paper: taking the highest of
 * `gain / theta + Gumbel noise` chooses each with a probability proportional
 * to exp(gain / theta).
 */
export const PICK_PART = /* wgsl */ `
${PARAMS}
${PART('u32')}
@group(0) @binding(1) var<storage, read> offsets: array<u32>;
@group(0) @binding(2) var<storage, read> arcs: array<vec2u>;
@group(0) @binding(3) var<storage, read> community: array<u32>;
@group(0) @binding(4) var<storage, read> total: array<u32>;
@group(0) @binding(5) var<storage, read> refined: array<u32>;
@group(0) @binding(6) var<storage, read> parts: array<Part>;
@group(0) @binding(7) var<storage, read_write> picked: array<u32>;
@group(0) @binding(8) var<storage, read_write> table: array<vec2u>;
${NODE_TABLE}
fn receives(part: u32) -> bool {
  return (hash(part, params.round) & 1u) == 1u;
}
fn isWellConnected(part: Part, whole: f32) -> bool {
  let strength = f32(part.strength);
  return f32(part.cut) >= params.resolution * strength * (whole - strength);
}
fn noise(part: u32, node: u32) -> f32 {
  let uniformly = (f32(hash(hash(part, node), params.round) >> 9u) + 0.5)
    / 8388608.0;
  return -log(-log(uniformly));
}
${MAIN(/* wgsl */ `
  picked[v] = refined[v];
  let own = parts[refined[v]];
  if (own.size != 1u || receives(v)) { return; }
  let c = community[v];
  let whole = f32(total[c]);
  if (!isWellConnected(own, whole)) { return; }

  let first = offsets[v];
  let last = offsets[v + 1];
  clearTable(first, last);
  for (var k = first; k < last; k++) {
    let u = arcs[k].x;
    if (community[u] == c && receives(refined[u])) {
      addToTable(first, last, refined[u], arcs[k].y);
    }
  }
  // Staying alone gains 0 and is one of the choices.
  var best = v;
  var highest = noise(v, v);
  let scale = params.resolution * f32(own.strength);
  for (var i = 2u * first; i < 2u * last; i++) {
    if (table[i].x == 0u) { continue; }
    let r = table[i].x - 1u;
    let gain = f32(table[i].y) - scale * f32(parts[r].strength);
    if (gain < 0.0 || !isWellConnected(parts[r], whole)) { continue; }
    let value = gain / ${THETA} + noise(r, v);
    if (value > highest) {
      best = r;
      highest = value;
    }
  }
  picked[v] = best;
`)}
`

/** Refining, second half: carry the merges out. */
export const JOIN_PART = /* wgsl */ `
${PARAMS}
${PART('atomic<u32>')}
@group(0) @binding(1) var<storage, read> strengths: array<u32>;
@group(0) @binding(2) var<storage, read> picked: array<u32>;
@group(0) @binding(3) var<storage, read_write> refined: array<u32>;
@group(0) @binding(4) var<storage, read_write> parts: array<Part>;
@group(0) @binding(5) var<storage, read_write> moved: atomic<u32>;
${MAIN(/* wgsl */ `
  let goal = picked[v];
  if (goal == refined[v]) { return; }
  // The part it leaves has its own number and nothing else in it.
  atomicStore(&parts[v].strength, 0u);
  atomicStore(&parts[v].size, 0u);
  atomicAdd(&parts[goal].strength, strengths[v]);
  atomicAdd(&parts[goal].size, 1u);
  refined[v] = goal;
  atomicAdd(&moved, 1u);
`)}
`

/** 1 for every number that is a part, to number the parts by a prefix sum. */
export const FLAG_PARTS = /* wgsl */ `
${PARAMS}
${PART('u32')}
@group(0) @binding(1) var<storage, read> parts: array<Part>;
@group(0) @binding(2) var<storage, read_write> newIndex: array<u32>;
${MAIN('newIndex[v] = select(0u, 1u, parts[v].size > 0u);')}
`

/** One level up in a prefix sum: the total of each block. */
export const SUM_BLOCKS = /* wgsl */ `
@group(0) @binding(0) var<storage, read> values: array<u32>;
@group(0) @binding(1) var<storage, read_write> totals: array<u32>;
${MAIN(/* wgsl */ `
  var sum = 0u;
  let last = min((v + 1u) * ${BLOCK}u, arrayLength(&values));
  for (var i = v * ${BLOCK}u; i < last; i++) { sum += values[i]; }
  totals[v] = sum;
`, 'arrayLength(&totals)')}
`

/** One level down: each value becomes the sum of all before it. */
export const SCAN_BLOCKS = /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> values: array<u32>;
@group(0) @binding(1) var<storage, read> starts: array<u32>;
${MAIN(/* wgsl */ `
  var sum = starts[v];
  let last = min((v + 1u) * ${BLOCK}u, arrayLength(&values));
  for (var i = v * ${BLOCK}u; i < last; i++) {
    let value = values[i];
    values[i] = sum;
    sum += value;
  }
`, `(arrayLength(&values) + ${BLOCK - 1}u) / ${BLOCK}u`)}
`

/** The nodes of the next level, and what each node here becomes part of. */
export const CONTRACT = /* wgsl */ `
${PARAMS}
${PART('u32')}
@group(0) @binding(1) var<storage, read> offsets: array<u32>;
@group(0) @binding(2) var<storage, read> community: array<u32>;
@group(0) @binding(3) var<storage, read> refined: array<u32>;
@group(0) @binding(4) var<storage, read> parts: array<Part>;
@group(0) @binding(5) var<storage, read> newIndex: array<u32>;
@group(0) @binding(6) var<storage, read_write> nextStrengths: array<u32>;
@group(0) @binding(7) var<storage, read_write> nextCommunity: array<u32>;
/** How many CSR entries the nodes of each part have together. */
@group(0) @binding(8) var<storage, read_write> rows: array<atomic<u32>>;
${MAIN(/* wgsl */ `
  if (parts[v].size > 0u) {
    nextStrengths[newIndex[v]] = parts[v].strength;
    nextCommunity[newIndex[v]] = community[v];
  }
  atomicAdd(&rows[newIndex[refined[v]]], offsets[v + 1] - offsets[v]);
`)}
`

export const MAP_MEMBERSHIP = /* wgsl */ `
@group(0) @binding(0) var<storage, read> refined: array<u32>;
@group(0) @binding(1) var<storage, read> newIndex: array<u32>;
@group(0) @binding(2) var<storage, read_write> membership: array<u32>;
${MAIN(
  'membership[v] = newIndex[refined[membership[v]]];',
  'arrayLength(&membership)',
)}
`

/**
 * Add the edges of each node to the hash table of its part. Like NODE_TABLE,
 * with two places per entry, but the nodes of a part write to it together.
 */
export const COLLECT_ARCS = /* wgsl */ `
${PARAMS}
struct Place { key: atomic<u32>, weight: atomic<u32> }
@group(0) @binding(1) var<storage, read> offsets: array<u32>;
@group(0) @binding(2) var<storage, read> arcs: array<vec2u>;
@group(0) @binding(3) var<storage, read> refined: array<u32>;
@group(0) @binding(4) var<storage, read> newIndex: array<u32>;
@group(0) @binding(5) var<storage, read> rows: array<u32>;
@group(0) @binding(6) var<storage, read_write> table: array<Place>;
${MAIN(/* wgsl */ `
  let part = newIndex[refined[v]];
  let first = 2u * rows[part];
  let size = 2u * rows[part + 1] - first;
  for (var k = offsets[v]; k < offsets[v + 1]; k++) {
    let goal = newIndex[refined[arcs[k].x]];
    if (goal == part) { continue; }
    var i = hash(goal, 0u) % size;
    loop {
      let key = atomicLoad(&table[first + i].key);
      if (key == goal + 1u) { break; }
      if (key == 0u) {
        let result = atomicCompareExchangeWeak(
          &table[first + i].key, 0u, goal + 1u);
        // If it failed, look at the same place again: another node took it,
        // or the exchange failed for no reason, which it may.
        if (result.exchanged) { break; }
        continue;
      }
      i = select(i + 1u, 0u, i + 1u == size);
    }
    atomicAdd(&table[first + i].weight, arcs[k].y);
  }
`)}
`

export const COUNT_ARCS = /* wgsl */ `
${PARAMS}
@group(0) @binding(1) var<storage, read> rows: array<u32>;
@group(0) @binding(2) var<storage, read> table: array<vec2u>;
@group(0) @binding(3) var<storage, read_write> nextOffsets: array<u32>;
${MAIN(/* wgsl */ `
  var count = 0u;
  for (var i = 2u * rows[v]; i < 2u * rows[v + 1]; i++) {
    count += select(0u, 1u, table[i].x > 0u);
  }
  nextOffsets[v] = count;
`)}
`

export const WRITE_ARCS = /* wgsl */ `
${PARAMS}
@group(0) @binding(1) var<storage, read> rows: array<u32>;
@group(0) @binding(2) var<storage, read> table: array<vec2u>;
@group(0) @binding(3) var<storage, read> nextOffsets: array<u32>;
@group(0) @binding(4) var<storage, read_write> nextArcs: array<vec2u>;
${MAIN(/* wgsl */ `
  var end = nextOffsets[v];
  for (var i = 2u * rows[v]; i < 2u * rows[v + 1]; i++) {
    if (table[i].x == 0u) { continue; }
    nextArcs[end] = vec2u(table[i].x - 1u, table[i].y);
    end++;
  }
`)}
`
