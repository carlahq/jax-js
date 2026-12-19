# Thin `@jax-js/jax` Fork (`third_party/jax-js`)

- **Upstream repository:** `https://github.com/ekzhang/jax-js` (MIT License)
- **Base tag & commit:** `jax/v0.1.30` (`8ff2f57c773831c0fac371ca1e13c9b40dc61d90`)
- **Workspace package version:** `0.1.30-carla.1`

## What this fork adds (and nothing more)

This fork contains **zero Carla or model-specific WGSL kernels**. All domain kernels live in
`packages/carla-jax/src/kernels/`. The fork adds only three small, generic, upstreamable hooks:

1. **Custom WebGPU routine registration (`registerCustomRoutine`, `registerWebGPURoutine`):**
   - `src/routineRegistry.ts` & `src/customRoutine.ts` allow downstream packages to register
     WebGPU-only primitives + `abstractEval` + `vmap`/`jvp` refusal rules + `createRoutineShader`
     factories cleanly at runtime, usable in both eager execution and `jit()` traces without
     modifying `jax-js` core.
   - `src/routineRegistry.ts` is a leaf module with no runtime backend imports so `tsdown` preserves
     dynamic-import code splitting for `backend/webgpu`.
2. **Ephemeral uniform cleanup & 3D dispatch grid (`ShaderInfo.destroyUniformAfterSubmit`,
   `[x, y, z]`):**
   - `src/backend/webgpu/codegen.ts` adds `destroyUniformAfterSubmit?: boolean` and optional 3rd
     grid dimension on `ShaderInfo`.
   - `src/backend/webgpu.ts` destroys flagged uniform buffers in `finally` right after
     `device.queue.submit(...)` and forwards `grid[2] ?? 1` to `dispatchWorkgroups`.
3. **Optional WebGPU `"subgroups"` feature negotiation (`src/backend.ts`):**
   - Adds `"subgroups"` to `requestedFeatures` in `createBackend("webgpu")`; filtered by
     `adapter.features.has()`, so adapters without subgroups remain unaffected.

## Deliberate omission: WebGPU command-encoder batching

Default-on WebGPU command-encoder batching is **intentionally omitted** from this fork. Move 3A
empirical measurement on Apple M4 Max proved that batching 312 decode ops into a single
`GPUCommandEncoder` regressed end-to-end FITQ throughput from `89.1 tok/s` to `65.3 tok/s`
(`7.739 → 13.378 ms/step` GPU busy) due to serialized compute-pass boundaries and loss of CPU-encode
/ GPU-compute overlap.

## Rebasing onto a newer upstream `ekzhang/jax-js` release

1. Diff the modified files against `ekzhang/jax-js@jax/v0.1.30` (`src/backend.ts`,
   `src/backend/webgpu.ts`, `src/backend/webgpu/codegen.ts`, `src/backend/webgpu/routines.ts`,
   `src/frontend/array.ts`, `src/frontend/vmap.ts`, `src/frontend/jvp.ts`, `src/index.ts`, plus new
   `src/routineRegistry.ts` and `src/customRoutine.ts`).
2. Replace `third_party/jax-js/src` with the new upstream `src` and re-apply that ~150-line diff.
3. Run
   `pnpm --filter @jax-js/jax check && pnpm --filter @jax-js/jax build && pnpm --filter @jax-js/jax test`.
