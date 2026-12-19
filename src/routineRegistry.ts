// Leaf registry for downstream custom WebGPU routines and transforms.
// Keeps type-only backend imports so WebGPU code-splitting stays intact.

import type { ShaderInfo } from "./backend/webgpu/codegen";
import type { Tracer } from "./frontend/core";
import type { RoutineType } from "./routine";

export type CustomWebGPURoutineShaderFactory = (
  device: GPUDevice,
  type: RoutineType,
  params?: any,
) => ShaderInfo[];

export type CustomVmapRule = (
  axisSize: number,
  values: Tracer[],
  bdims: (number | null)[],
  params: any,
) => [Tracer[], (number | null)[]];

export type CustomJvpRule = (
  primals: Tracer[],
  tangents: Tracer[],
  params: any,
) => [Tracer[], Tracer[]];

const webgpuRoutineFactories = new Map<
  string,
  CustomWebGPURoutineShaderFactory
>();
const customVmapRules = new Map<string, CustomVmapRule>();
const customJvpRules = new Map<string, CustomJvpRule>();
const routineInPlaceOutputs = new Map<string, Record<number, number>>();

export function registerWebGPURoutine(
  name: string,
  factory: CustomWebGPURoutineShaderFactory,
): void {
  webgpuRoutineFactories.set(name, factory);
}

export function getWebGPURoutineFactory(
  name: string,
): CustomWebGPURoutineShaderFactory | undefined {
  return webgpuRoutineFactories.get(name);
}

export function registerCustomVmapRule(
  primitive: string,
  rule: CustomVmapRule,
): void {
  customVmapRules.set(primitive, rule);
}

export function getCustomVmapRule(
  primitive: string,
): CustomVmapRule | undefined {
  return customVmapRules.get(primitive);
}

export function registerCustomJvpRule(
  primitive: string,
  rule: CustomJvpRule,
): void {
  customJvpRules.set(primitive, rule);
}

export function getCustomJvpRule(primitive: string): CustomJvpRule | undefined {
  return customJvpRules.get(primitive);
}

export function registerRoutineInPlaceOutputs(
  primitive: string,
  outputs: Record<number, number>,
): void {
  routineInPlaceOutputs.set(primitive, outputs);
}

export function getRoutineInPlaceOutputs(
  primitive: string,
): Record<number, number> | undefined {
  return routineInPlaceOutputs.get(primitive);
}
