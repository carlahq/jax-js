import { DType } from "./alu";
import { defaultDevice } from "./backend";
import { Array } from "./frontend/array";
import {
  AbstractValue,
  bind,
  bind1,
  Primitive,
  routinePrimitives,
  ShapedArray,
  TracerValue,
} from "./frontend/core";
import { abstractEvalRules } from "./frontend/jaxpr";
import { Routines } from "./routine";
import {
  CustomJvpRule,
  CustomVmapRule,
  CustomWebGPURoutineShaderFactory,
  registerCustomJvpRule,
  registerCustomVmapRule,
  registerRoutineInPlaceOutputs,
  registerWebGPURoutine,
} from "./routineRegistry";

export interface CustomRoutineOutputSpec {
  shape: number[];
  dtype: DType;
  weakType?: boolean;
}

export interface CustomRoutineSpec<Params = Record<string, never>> {
  primitive: string;
  routine: string;
  implementationId?: string;
  outputs: "single" | "multi";
  abstractEval: (
    avals: AbstractValue[],
    params: Params,
  ) => (ShapedArray | CustomRoutineOutputSpec)[];
  webgpuShader: CustomWebGPURoutineShaderFactory;
  validateInputs?: (args: TracerValue[], params: Params) => void;
  inPlaceOutputs?: Record<number, number>;
  webgpuOnly?: boolean;
  webgpuOnlyError?: string;
  vmapRule?: CustomVmapRule;
  jvpRule?: CustomJvpRule;
  vmapError?: string;
  jvpError?: string;
}

export type CustomRoutineCallable<
  Ret,
  Id extends string | undefined = string | undefined,
> = ((...args: Array[]) => Ret) & { readonly implementationId: Id };

export function registerCustomRoutine<
  Params = Record<string, never>,
  Id extends string | undefined = string | undefined,
>(
  spec: CustomRoutineSpec<Params> & {
    outputs: "single";
    implementationId?: Id;
  },
): CustomRoutineCallable<Array, Id>;
export function registerCustomRoutine<
  Params = Record<string, never>,
  Id extends string | undefined = string | undefined,
>(
  spec: CustomRoutineSpec<Params> & { outputs: "multi"; implementationId?: Id },
): CustomRoutineCallable<Array[], Id>;
export function registerCustomRoutine<
  Params = Record<string, never>,
  Id extends string | undefined = string | undefined,
>(
  spec: CustomRoutineSpec<Params> & { implementationId?: Id },
): CustomRoutineCallable<Array | Array[], Id> {
  routinePrimitives.set(spec.primitive as Primitive, spec.routine as Routines);

  (
    abstractEvalRules as unknown as Record<
      string,
      (avals: AbstractValue[], params: Params) => ShapedArray[]
    >
  )[spec.primitive] = (avals, params) =>
    spec
      .abstractEval(avals, params)
      .map((out) =>
        out instanceof ShapedArray
          ? out
          : new ShapedArray(out.shape, out.dtype, out.weakType ?? false),
      );

  registerWebGPURoutine(spec.routine, spec.webgpuShader);
  if (spec.inPlaceOutputs) {
    registerRoutineInPlaceOutputs(spec.primitive, spec.inPlaceOutputs);
  }

  registerCustomVmapRule(
    spec.primitive,
    spec.vmapRule ??
      ((_axisSize, values) => {
        for (const v of values) v.dispose();
        throw new Error(
          spec.vmapError ?? `${spec.primitive}: vmap unsupported`,
        );
      }),
  );

  registerCustomJvpRule(
    spec.primitive,
    spec.jvpRule ??
      ((primals, tangents) => {
        for (const p of primals) p.dispose();
        for (const t of tangents) t.dispose();
        throw new Error(
          spec.jvpError ?? `${spec.primitive}: JVP/grad unsupported`,
        );
      }),
  );

  const webgpuOnly = spec.webgpuOnly ?? true;
  const fn = (...args: Array[]) => {
    if (webgpuOnly && defaultDevice() !== "webgpu") {
      throw new Error(
        spec.webgpuOnlyError ?? `${spec.primitive} is only supported on WebGPU`,
      );
    }
    spec.validateInputs?.(args, {} as Params);
    return spec.outputs === "single"
      ? bind1(spec.primitive as Primitive, args)
      : bind(spec.primitive as Primitive, args);
  };

  if (spec.implementationId !== undefined) {
    Object.defineProperty(fn, "implementationId", {
      value: spec.implementationId,
    });
  }

  return fn as CustomRoutineCallable<Array | Array[], Id>;
}
