import { MIN_SQUARED_DISTANCE } from '../js/layout'

export const LAYOUT_WORKGROUP_SIZE = 64

/**
 * One iteration of the layout for the nodes from `first` on, one invocation
 * per node. src/analysis/js/layout.ts explains the forces.
 */
export const LAYOUT_STEP = /* wgsl */ `
struct Step { first: u32, end: u32, gravity: f32, temperature: f32 }

@group(0) @binding(0) var<uniform> step: Step;
@group(0) @binding(1) var<storage, read> offsets: array<u32>;
@group(0) @binding(2) var<storage, read> sources: array<u32>;
@group(0) @binding(3) var<storage, read> position: array<vec2f>;
@group(0) @binding(4) var<storage, read_write> next: array<vec2f>;

@compute @workgroup_size(${LAYOUT_WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = step.first + id.x;
  if (i >= step.end) { return; }
  let p = position[i];
  var force = vec2f(0.0);

  let n = arrayLength(&position);
  for (var j = 0u; j < n; j++) {
    let delta = p - position[j];
    force += delta / max(dot(delta, delta), ${MIN_SQUARED_DISTANCE});
  }
  for (var k = offsets[i]; k < offsets[i + 1]; k++) {
    let delta = p - position[sources[k]];
    force -= delta * length(delta);
  }
  force -= step.gravity * p;

  let strength = length(force);
  next[i] = p + force * select(1.0, step.temperature / strength,
    strength > step.temperature);
}
`
