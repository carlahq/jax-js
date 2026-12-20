import { expect, test, vi } from "vitest";

import { DType } from "../alu";
import { defaultDevice, getBackend, init } from "../backend";
import { createMixedDotShader } from "../backend/webgpu/routines";
import { jit, lax, numpy as np } from "../index";

await init("cpu");

test("splits kernels that exceed maxArgs when an input is already black", () => {
  // WebGPU and WebGL allow 7-8 buffers per kernel. Lower the limit on the cpu
  // backend so a small program has to be split.
  defaultDevice("cpu");
  const maxArgs = vi
    .spyOn(getBackend("cpu"), "maxArgs", "get")
    .mockReturnValue(3);
  try {
    // The where() sees 4 buffers: w through its condition, and a, b, c through
    // y and sin(y). The condition is marked black first, which is not enough,
    // so y must be marked black next instead of the condition again.
    const f = jit((w: np.Array, a: np.Array, b: np.Array, c: np.Array) => {
      const y = a.add(b).add(c);
      return np.where(w.greater(0), y.ref, np.sin(y));
    });
    const out = f(
      np.array([1, -1]),
      np.array([1, 2]),
      np.array([3, 4]),
      np.array([5, 6]),
    );
    const [x0, x1] = out.js() as number[];
    expect(x0).toBeCloseTo(9);
    expect(x1).toBeCloseTo(Math.sin(12));
  } finally {
    maxArgs.mockRestore();
  }
});

test("jit dynamicAxes buckets leading dimension to power of two and slices output", () => {
  defaultDevice("cpu");
  let traceCount = 0;
  const fn = jit(
    (x: np.Array, w: np.Array) => {
      traceCount++;
      return np.matmul(x, w);
    },
    { dynamicAxes: { 0: [0] } },
  );

  const w = np.array([
    [1, 2],
    [3, 4],
  ]);

  // 3 rows -> bucket 4, 4 rows -> bucket 4 (reuses same compiled Jaxpr!)
  const x3 = np.array([
    [1, 0],
    [0, 1],
    [1, 1],
  ]);
  const out3 = fn(x3, w.ref);
  expect(out3.shape).toEqual([3, 2]);
  expect(out3.js()).toEqual([
    [1, 2],
    [3, 4],
    [4, 6],
  ]);
  expect(traceCount).toBe(1);

  const x4 = np.array([
    [1, 0],
    [0, 1],
    [1, 1],
    [2, 0],
  ]);
  const out4 = fn(x4, w.ref);
  expect(out4.shape).toEqual([4, 2]);
  expect(out4.js()).toEqual([
    [1, 2],
    [3, 4],
    [4, 6],
    [2, 4],
  ]);
  expect(traceCount).toBe(1);

  w.dispose();
  fn.dispose();
});

test("lax.scan computes cumulative sum in eager and jit modes", () => {
  defaultDevice("cpu");
  const step = (carry: np.Array, x: np.Array): [np.Array, np.Array] => {
    const next = carry.add(x);
    return [next.ref, next];
  };

  const initCarry = np.array([0, 0]);
  const xs = np.array([
    [1, 2],
    [3, 4],
    [5, 6],
  ]);

  const [finalEager, ysEager] = lax.scan(step, initCarry.ref, xs.ref);
  expect(finalEager.js()).toEqual([9, 12]);
  expect(ysEager.js()).toEqual([
    [1, 2],
    [4, 6],
    [9, 12],
  ]);

  const jittedScan = jit((c: np.Array, arr: np.Array) =>
    lax.scan(step, c, arr),
  );
  const [finalJit, ysJit] = jittedScan(initCarry.ref, xs.ref);
  expect(finalJit.js()).toEqual([9, 12]);
  expect(ysJit.js()).toEqual([
    [1, 2],
    [4, 6],
    [9, 12],
  ]);

  const [finalRev, ysRev] = lax.scan(step, initCarry, xs, { reverse: true });
  expect(finalRev.js()).toEqual([9, 12]);
  expect(ysRev.js()).toEqual([
    [9, 12],
    [8, 10],
    [5, 6],
  ]);
  jittedScan.dispose();
});

test("createMixedDotShader generates f16 weight unpacking with f32 accumulation", () => {
  const mockWithF16 = {
    features: new Set(["shader-f16"]),
  } as unknown as GPUDevice;
  const shaderF16 = createMixedDotShader(mockWithF16, {
    m: 32,
    k: 64,
    n: 16,
    lhsDtype: DType.Float32,
    rhsDtype: DType.Float16,
    outDtype: DType.Float32,
  });
  expect(shaderF16.code).toContain("enable f16;");
  expect(shaderF16.code).toContain("var<storage, read> b: array<f16>;");
  expect(shaderF16.code).toContain("var acc: f32 = 0.0;");

  const mockNoF16 = {
    features: new Set<string>(),
  } as unknown as GPUDevice;
  const shaderPacked = createMixedDotShader(mockNoF16, {
    m: 32,
    k: 64,
    n: 16,
    lhsDtype: DType.Float32,
    rhsDtype: DType.Float16,
    outDtype: DType.Float32,
  });
  expect(shaderPacked.code).not.toContain("enable f16;");
  expect(shaderPacked.code).toContain("var<storage, read> b: array<u32>;");
  expect(shaderPacked.code).toContain("unpack2x16float");
});

test("createMixedDotShader splits large row grids without exceeding device limits", () => {
  const device = {
    features: new Set<string>(),
    limits: {
      maxComputeWorkgroupsPerDimension: 4,
      maxComputeWorkgroupSizeX: 16,
      maxComputeWorkgroupSizeY: 16,
      maxComputeInvocationsPerWorkgroup: 256,
    },
  } as unknown as GPUDevice;
  const shader = createMixedDotShader(device, {
    m: 128, k: 32, n: 16, batches: 2,
    lhsDtype: DType.Float32, rhsDtype: DType.Float32, outDtype: DType.Float32,
  });
  expect(shader.passes[0]!.grid).toEqual([1, 4, 4]);
  expect(shader.code).toContain("rowGroup");
  const wideShader = createMixedDotShader(device, {
    m: 512, k: 32, n: 32, batches: 2,
    lhsDtype: DType.Float32, rhsDtype: DType.Float32, outDtype: DType.Float32,
  });
  expect(wideShader.passes[0]!.grid).toEqual([1, 4, 4]);
  expect(wideShader.code).toContain("rowGroup");
  expect(() => createMixedDotShader(device, {
    m: 128, k: 32, n: 16, batches: 5,
    lhsDtype: DType.Float32, rhsDtype: DType.Float32, outDtype: DType.Float32,
  })).toThrow("WebGPU tiled dot grid exceeds device limits");
});
