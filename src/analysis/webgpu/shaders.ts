/** Invocations per workgroup, in every pipeline. */
export const WORKGROUP_SIZE = 64
/** Values one invocation adds up in a reduction pass. */
export const REDUCTION_FACTOR = 64

/** contribution[i] = rank[i] / outDegree[i] */
export const CONTRIBUTE = /* wgsl */ `
@group(0) @binding(0) var<storage, read> rank: array<f32>;
@group(0) @binding(1) var<storage, read> inverseOutDegree: array<f32>;
@group(0) @binding(2) var<storage, read_write> contribution: array<f32>;

@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= arrayLength(&rank)) { return; }
  contribution[i] = rank[i] * inverseOutDegree[i];
}
`

/** The PageRank recurrence, one invocation per node. */
export const GATHER = /* wgsl */ `
struct Params { nodeCount: f32, damping: f32 }

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> offsets: array<u32>;
@group(0) @binding(2) var<storage, read> sources: array<u32>;
@group(0) @binding(3) var<storage, read> contribution: array<f32>;
@group(0) @binding(4) var<storage, read> dangling: array<f32>;
@group(0) @binding(5) var<storage, read_write> next: array<f32>;

@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= arrayLength(&next)) { return; }
  var sum = 0.0;
  for (var k = offsets[i]; k < offsets[i + 1]; k++) {
    sum += contribution[sources[k]];
  }
  let base = (1.0 - params.damping + params.damping * dangling[0])
    / params.nodeCount;
  next[i] = base + params.damping * sum;
}
`

/**
 * First level of a reduction: \`term\` maps node i to the value to add up, and
 * each invocation adds up REDUCTION_FACTOR of them.
 */
const firstReduction = (term: string): string => /* wgsl */ `
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> partialSums: array<f32>;

@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= arrayLength(&partialSums)) { return; }
  let first = id.x * ${REDUCTION_FACTOR}u;
  let last = min(first + ${REDUCTION_FACTOR}u, arrayLength(&a));
  var sum = 0.0;
  for (var i = first; i < last; i++) {
    sum += ${term};
  }
  partialSums[id.x] = sum;
}
`

/** a = rank, b = inverseOutDegree: the rank held by dangling nodes. */
export const REDUCE_DANGLING = firstReduction('select(0.0, a[i], b[i] == 0.0)')

/** a = rank, b = next: the L1 norm of the change. */
export const REDUCE_ERROR = firstReduction('abs(a[i] - b[i])')

/** Later levels of a reduction, which only add up the partial sums. */
export const REDUCE_SUM = /* wgsl */ `
@group(0) @binding(0) var<storage, read> values: array<f32>;
@group(0) @binding(1) var<storage, read_write> partialSums: array<f32>;

@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= arrayLength(&partialSums)) { return; }
  let first = id.x * ${REDUCTION_FACTOR}u;
  let last = min(first + ${REDUCTION_FACTOR}u, arrayLength(&values));
  var sum = 0.0;
  for (var i = first; i < last; i++) {
    sum += values[i];
  }
  partialSums[id.x] = sum;
}
`
