/**
 * Sources one workgroup searches from. Its invocations all read the edges of
 * the same node, each for another source, so they stay in step.
 */
export const SOURCES_PER_WORKGROUP = 64

/** Nodes along x in a dispatch, which is limited to 65535 workgroups a side. */
export const NODES_PER_ROW = 32768

/** Path counts above this are given up on: the next level could overflow. */
const MAX_PATHS = 1e30

/** What `status` holds when path counts were too large. */
export const TOO_MANY_PATHS = 0xffffffff

/**
 * Bindings shared by all steps. The arrays of a batch hold one value per node
 * and source, with the sources of a node next to each other: `cell` below.
 */
const COMMON = /* wgsl */ `
struct Batch {
  nodeCount: u32,
  /** Sources in this batch, a multiple of ${SOURCES_PER_WORKGROUP}. */
  width: u32,
  /** Where this batch starts in \`sources\`. */
  first: u32,
}

@group(0) @binding(0) var<uniform> batch: Batch;
@group(0) @binding(1) var<uniform> level: u32;
@group(0) @binding(2) var<storage, read> offsets: array<u32>;
@group(0) @binding(3) var<storage, read> neighbours: array<u32>;
@group(0) @binding(4) var<storage, read_write> distance: array<u32>;
@group(0) @binding(5) var<storage, read_write> paths: array<f32>;
@group(0) @binding(6) var<storage, read_write> share: array<f32>;
/** The largest distance found, or TOO_MANY_PATHS. */
@group(0) @binding(7) var<storage, read_write> status: atomic<u32>;
/** The nodes to search from. */
@group(0) @binding(8) var<storage, read> sources: array<u32>;
@group(0) @binding(9) var<storage, read_write> sums: array<f32>;

const UNREACHED = 0xffffffffu;

fn nodeOf(workgroup: vec3u) -> u32 {
  return workgroup.y * ${NODES_PER_ROW}u + workgroup.x;
}
`

const perNodeAndSource = (body: string): string => /* wgsl */ `${COMMON}
@compute @workgroup_size(${SOURCES_PER_WORKGROUP})
fn main(
  @builtin(workgroup_id) workgroup: vec3u,
  @builtin(local_invocation_index) local: u32,
) {
  let v = nodeOf(workgroup);
  if (v >= batch.nodeCount) { return; }
  let lane = workgroup.z * ${SOURCES_PER_WORKGROUP}u + local;
  let cell = v * batch.width + lane;
  ${body}
}
`

export const START = perNodeAndSource(/* wgsl */ `
  let index = batch.first + lane;
  // The last batch can have fewer sources than its width.
  let isSource = index < arrayLength(&sources) && sources[index] == v;
  distance[cell] = select(UNREACHED, 0u, isSource);
  paths[cell] = select(0.0, 1.0, isSource);
`)

/**
 * One level of the breadth-first searches. A node that has not been reached
 * looks for in-neighbours on the previous level. Each invocation writes only
 * its own cell, so this needs no atomic additions, which WGSL lacks for floats.
 *
 * Others may read \`distance[cell]\` while it is written. They compare it with
 * the previous level, and it is that neither before nor after.
 */
export const FORWARD = perNodeAndSource(/* wgsl */ `
  if (distance[cell] != UNREACHED) { return; }
  var sum = 0.0;
  for (var k = offsets[v]; k < offsets[v + 1]; k++) {
    let near = neighbours[k] * batch.width + lane;
    if (distance[near] == level - 1) { sum += paths[near]; }
  }
  if (sum == 0.0) { return; }
  distance[cell] = level;
  paths[cell] = sum;
  atomicMax(&status, select(level, ${TOO_MANY_PATHS}u, sum > ${MAX_PATHS}));
`)

/**
 * The dependencies of the nodes on one level, from those one level further.
 * They replace the path counts, which nothing reads after this.
 */
export const BACKWARD = perNodeAndSource(/* wgsl */ `
  if (distance[cell] != level) { return; }
  var sum = 0.0;
  for (var k = offsets[v]; k < offsets[v + 1]; k++) {
    let far = neighbours[k] * batch.width + lane;
    if (distance[far] == level + 1) { sum += share[far]; }
  }
  share[cell] = 1.0 / paths[cell] + sum;
  paths[cell] *= sum;
`)

/** Add up the dependencies of each node over the sources of the batch. */
export const SUM = /* wgsl */ `${COMMON}
@compute @workgroup_size(${SOURCES_PER_WORKGROUP})
fn main(@builtin(global_invocation_id) id: vec3u) {
  let v = id.x;
  if (v >= batch.nodeCount) { return; }
  var sum = 0.0;
  for (var cell = v * batch.width; cell < (v + 1) * batch.width; cell++) {
    // The source itself is an end of its paths, not between.
    if (distance[cell] != 0) { sum += paths[cell]; }
  }
  sums[v] = sum;
}
`
