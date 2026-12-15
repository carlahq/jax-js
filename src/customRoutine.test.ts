import { beforeAll, expect, it } from "vitest";

import {
  DType,
  defaultDevice,
  grad,
  init,
  makeJaxpr,
  numpy as np,
  registerCustomRoutine,
  vmap,
} from "./index";
import { getWebGPURoutineFactory } from "./routineRegistry";

beforeAll(async () => {
  await init("cpu");
  defaultDevice("cpu");
});

it("registers custom routines with implementationId, factory, and non-consuming CPU guards", () => {
  const customOp = registerCustomRoutine({
    primitive: "test_custom_op_f32",
    routine: "TestCustomOpF32",
    implementationId: "test-custom-op-v1",
    outputs: "single",
    webgpuOnlyError: "TEST_WEBGPU_ONLY",
    abstractEval([x]) {
      if (x.dtype !== DType.Float32 || x.shape.length !== 2) {
        throw new Error("TEST_UNSUPPORTED_CONTRACT");
      }
      return [{ shape: x.shape, dtype: DType.Float32, weakType: false }];
    },
    validateInputs(args) {
      const [x] = args as np.Array[];
      if (x.dtype !== DType.Float32 || x.shape.length !== 2) {
        throw new Error("TEST_UNSUPPORTED_CONTRACT");
      }
    },
    webgpuShader(_device, type) {
      return [
        {
          code: "@compute @workgroup_size(1) fn main() {}",
          numInputs: 1,
          numOutputs: 1,
          hasUniform: false,
          destroyUniformAfterSubmit: true,
          passes: [{ grid: [type.inputShapes[0][0], 1, 1] }],
        },
      ];
    },
  });

  expect(customOp.implementationId).toBe("test-custom-op-v1");
  expect(getWebGPURoutineFactory("TestCustomOpF32")).toBeTypeOf("function");

  const x = np.zeros([2, 4], { dtype: DType.Float32 });
  try {
    expect(() => customOp(x)).toThrow("TEST_WEBGPU_ONLY");
    expect(x.refCount).toBe(1);
  } finally {
    x.dispose();
  }
});

it("disposes tracers on vmap/grad rejection and supports validateInputs + makeJaxpr", () => {
  const checkedOp = registerCustomRoutine({
    primitive: "test_custom_non_webgpu_checked_f32",
    routine: "TestCustomNonWebgpuCheckedF32",
    outputs: "multi",
    webgpuOnly: false,
    vmapError: "TEST_VMAP_UNSUPPORTED",
    jvpError: "TEST_JVP_UNSUPPORTED",
    abstractEval([x]) {
      if (x.shape.length !== 2) throw new Error("BAD_RANK");
      return [
        { shape: x.shape, dtype: DType.Float32 },
        { shape: x.shape, dtype: DType.Float32 },
      ];
    },
    validateInputs(args) {
      const [x] = args as np.Array[];
      if (x.shape.length !== 2) throw new Error("BAD_RANK");
    },
    webgpuShader() {
      return [];
    },
  });

  const x = np.zeros([2, 4], { dtype: DType.Float32 });
  const bad = np.zeros([4], { dtype: DType.Float32 });
  try {
    expect(() => checkedOp(bad)).toThrow("BAD_RANK");
    expect(bad.refCount).toBe(1);

    expect(() => vmap((t: np.Array) => checkedOp(t)[0])(x.ref.reshape([1, 2, 4]))).toThrow(
      "TEST_VMAP_UNSUPPORTED",
    );
    expect(x.refCount).toBe(1);

    expect(() => grad((t: np.Array) => checkedOp(t)[0].sum())(x.ref)).toThrow(
      "TEST_JVP_UNSUPPORTED",
    );
    expect(x.refCount).toBe(1);

    const { jaxpr } = makeJaxpr((t: np.Array) => checkedOp(t))(x.ref);
    expect(jaxpr.jaxpr.eqns).toHaveLength(1);
    expect(jaxpr.jaxpr.outs).toHaveLength(2);
    expect(jaxpr.jaxpr.outs[0].aval.shape).toEqual([2, 4]);
    jaxpr.dispose();
  } finally {
    x.dispose();
    bad.dispose();
  }
});
