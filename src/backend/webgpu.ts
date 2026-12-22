import { AluExp, AluOp, DType, Kernel } from "../alu";
import { Backend, Device, Executable, Slot, SlotError } from "../backend";
import { Routine } from "../routine";
import { tuneWebgpu } from "../tuner";
import { DEBUG, findPow2, FpHash, prod, range, strip1 } from "../utils";
import {
  calculateGrid,
  constToWgsl,
  dtypeToWgsl,
  reduceOpWgsl,
  ShaderInfo,
  subgroupReduceOpWgsl,
  WgslBuilder,
  WgslExpCodegen,
} from "./webgpu/codegen";
import { mapAsyncRead } from "./webgpu/firefoxPoll";
import { nullaryKernelSource } from "./webgpu/nullaryKernel";
import { SyncReader } from "./webgpu/reader";
import {
  createRoutineShader,
  tryCreateTiledDotShader,
} from "./webgpu/routines";
import { maybeAcquireTracingSlot, recordTrace } from "./webgpu/tracing";

interface ShaderDispatch extends ShaderInfo {
  pipeline: GPUComputePipeline; // Compiled pipeline for the shader.
}

const MAX_REUSABLE_BUFFER_BYTES = 64 * 1024 * 1024;
const MAX_REUSABLE_BUFFERS_PER_SIZE = 64;
const MAX_POOL_TOTAL_BYTES = 256 * 1024 * 1024;
const MAX_BIND_GROUP_CACHE = 4096;

class BindGroupCache {
  #bufferIds = new WeakMap<GPUBuffer, number>();
  #pipelineIds = new WeakMap<GPUComputePipeline, number>();
  #nextId = 1;
  #cache = new Map<string, GPUBindGroup>();

  #id(map: WeakMap<object, number>, obj: object): number {
    let id = map.get(obj);
    if (id === undefined) {
      id = this.#nextId++;
      map.set(obj, id);
    }
    return id;
  }

  getOrCreate(
    device: GPUDevice,
    pipeline: GPUComputePipeline,
    inputs: GPUBuffer[],
    outputs: GPUBuffer[],
    skip: Set<number> | null,
  ): GPUBindGroup {
    const parts: number[] = [this.#id(this.#pipelineIds, pipeline)];
    for (let i = 0; i < inputs.length; i++) {
      if (skip?.has(i)) continue;
      parts.push(this.#id(this.#bufferIds, inputs[i]));
    }
    for (const out of outputs) {
      parts.push(this.#id(this.#bufferIds, out));
    }
    const key = parts.join(",");
    const cached = this.#cache.get(key);
    if (cached) {
      this.#cache.delete(key);
      this.#cache.set(key, cached);
      return cached;
    }

    const entries: GPUBindGroupEntry[] = [];
    let binding = 0;
    for (let i = 0; i < inputs.length; i++) {
      if (skip?.has(i)) continue;
      entries.push({ binding: binding++, resource: { buffer: inputs[i] } });
    }
    for (const buffer of outputs) {
      entries.push({ binding: binding++, resource: { buffer } });
    }
    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries,
    });
    if (this.#cache.size >= MAX_BIND_GROUP_CACHE) {
      const oldest = this.#cache.keys().next().value;
      if (oldest !== undefined) this.#cache.delete(oldest);
    }
    this.#cache.set(key, bindGroup);
    return bindGroup;
  }

  clear(): void {
    this.#cache.clear();
  }
}

/**
 * Size- and usage-bucketed GPUBuffer pool with LRU eviction under a global
 * byte budget. Eliminates createBuffer / destroy driver churn across jit
 * dispatches and TensorScope teardowns.
 */
class GPUBufferPool {
  #buckets = new Map<string, { size: number; buffers: GPUBuffer[] }>();
  #totalBytes = 0;

  constructor(readonly device: GPUDevice) {}

  get totalBytes(): number {
    return this.#totalBytes;
  }

  #key(size: number, usage: GPUBufferUsageFlags): string {
    return `${size}:${usage}`;
  }

  acquire(size: number, usage: GPUBufferUsageFlags): GPUBuffer {
    const key = this.#key(size, usage);
    const bucket = this.#buckets.get(key);
    if (bucket && bucket.buffers.length > 0) {
      const buffer = bucket.buffers.pop()!;
      this.#totalBytes -= bucket.size;
      if (bucket.buffers.length === 0) {
        this.#buckets.delete(key);
      } else {
        // Refresh LRU order.
        this.#buckets.delete(key);
        this.#buckets.set(key, bucket);
      }
      return buffer;
    }
    return this.device.createBuffer({ size, usage });
  }

  release(buffer: GPUBuffer, size: number, usage: GPUBufferUsageFlags): void {
    if (size > MAX_REUSABLE_BUFFER_BYTES || size <= 0) {
      buffer.destroy();
      return;
    }
    const key = this.#key(size, usage);
    const existing = this.#buckets.get(key);
    if (existing && existing.buffers.length >= MAX_REUSABLE_BUFFERS_PER_SIZE) {
      buffer.destroy();
      return;
    }
    this.trim(MAX_POOL_TOTAL_BYTES - size);
    if (existing) {
      existing.buffers.push(buffer);
      // Refresh LRU order.
      this.#buckets.delete(key);
      this.#buckets.set(key, existing);
    } else {
      this.#buckets.set(key, { size, buffers: [buffer] });
    }
    this.#totalBytes += size;
  }

  trim(targetBytes = 0): void {
    const cap = Math.max(0, targetBytes);
    for (const [key, bucket] of this.#buckets) {
      while (this.#totalBytes > cap && bucket.buffers.length > 0) {
        const buf = bucket.buffers.shift()!;
        this.#totalBytes -= bucket.size;
        buf.destroy();
      }
      if (bucket.buffers.length === 0) {
        this.#buckets.delete(key);
      }
      if (this.#totalBytes <= cap) break;
    }
  }
}

/** Implementation of `Backend` that uses WebGPU in browsers. */
export class WebGPUBackend implements Backend {
  readonly type: Device = "webgpu";
  readonly maxArgs: number;

  readonly pipelines: ShaderPipelineCache;
  readonly syncReader: SyncReader;
  readonly buffers: Map<
    Slot,
    {
      ref: number;
      size: number; // Refers to "true size" requested, less padding.
      allocatedSize: number; // Actual GPUBuffer size.
      buffer: GPUBuffer;
    }
  >;
  nextSlot: number;

  #cachedShaderMap = new Map<number, ShaderInfo>();
  #reusableZsb: GPUBuffer;
  #bufferPool: GPUBufferPool;
  #bindGroupCache = new BindGroupCache();
  #batchEncoder: GPUCommandEncoder | null = null;
  #batchDeferredDestroys: GPUBuffer[] = [];
  #batchDeferredReleases: {
    buffer: GPUBuffer;
    size: number;
    usage: GPUBufferUsageFlags;
  }[] = [];

  constructor(readonly device: GPUDevice) {
    if (DEBUG >= 3 && device.adapterInfo) {
      console.info(
        "webgpu adapter:",
        device.adapterInfo.vendor,
        device.adapterInfo.architecture,
      );
    }
    this.maxArgs = this.device.limits.maxStorageBuffersPerShaderStage - 1;
    this.pipelines = new ShaderPipelineCache(device);
    this.syncReader = new SyncReader(device);
    this.buffers = new Map();
    this.nextSlot = 1;
    this.#bufferPool = new GPUBufferPool(device);

    // Special "zero-size buffer" that's reused across all allocations of size
    // zero, backing slots for those allocations.
    //
    // WebGPU allows creating buffers of size 0, but you cannot actually make
    // bindings of size 0 when calling `createBindGroup()`. The simplest way to
    // handle this is to just create a buffer of minimum size (4 bytes) and
    // reuse that across all zero-size allocations.
    this.#reusableZsb = this.#createBuffer(4);

    device.addEventListener("uncapturederror", (event) => {
      console.error("Uncaptured error in WebGPU backend:", event.error.message);
    });
  }

  malloc(size: number, initialData?: Uint8Array<ArrayBuffer>): Slot {
    // All GPUBuffer must be a multiple of 4 bytes in length, to support copy
    // operations. Pad it to a multiple of 4.
    if (initialData && initialData.byteLength !== size) {
      throw new Error("initialData size does not match buffer size");
    }
    let allocatedSize = Math.ceil(size / 4) * 4 || 4;
    if (allocatedSize <= MAX_REUSABLE_BUFFER_BYTES) {
      // We also pad buffers to size ranges to promote reuse.
      // Size ranges are: 4, 8, 16, 32, 64, 128, 192, 256, 320, ...
      //   (i.e., four values per power-of-two range, with min distance 64 bytes)
      const nextPowerOfTwo = 2 ** Math.ceil(Math.log2(allocatedSize));
      const step = Math.min(nextPowerOfTwo, Math.max(64, nextPowerOfTwo / 8));
      allocatedSize = Math.ceil(allocatedSize / step) * step;
    }

    const buffer =
      size === 0 ? this.#reusableZsb : this.#acquireBuffer(allocatedSize);

    if (initialData && size > 0) {
      if (initialData.byteLength % 4 === 0) {
        this.device.queue.writeBuffer(buffer, 0, initialData);
      } else {
        // Copy all but the last few bytes, then copy 4 bytes as remainder.
        const aligned = initialData.byteLength - (initialData.byteLength % 4);
        if (aligned > 0) {
          this.device.queue.writeBuffer(buffer, 0, initialData, 0, aligned);
        }
        const remainder = new Uint8Array(4);
        remainder.set(initialData.subarray(aligned));
        this.device.queue.writeBuffer(buffer, aligned, remainder);
      }
    }

    const slot = this.nextSlot++;
    this.buffers.set(slot, { buffer, size, allocatedSize, ref: 1 });
    return slot;
  }

  incRef(slot: Slot): void {
    const buffer = this.buffers.get(slot);
    if (!buffer) throw new SlotError(slot);
    buffer.ref++;
  }

  decRef(slot: Slot): void {
    const buffer = this.buffers.get(slot);
    if (!buffer) throw new SlotError(slot);
    buffer.ref--;
    if (buffer.ref === 0) {
      this.buffers.delete(slot);
      if (buffer.buffer !== this.#reusableZsb) {
        this.#releaseBuffer(buffer.buffer, buffer.allocatedSize);
      }
    }
  }

  async read(
    slot: Slot,
    start?: number,
    count?: number,
  ): Promise<Uint8Array<ArrayBuffer>> {
    if (this.#batchEncoder) this.endBatch();
    const { buffer, size } = this.#getBuffer(slot);
    if (buffer === this.#reusableZsb) return new Uint8Array();
    if (start === undefined) start = 0;
    if (count === undefined) count = size - start;

    // Need a GPUBuffer with MAP_READ usage when transfering data to host.
    const paddedSize = Math.ceil(count / 4) * 4 || 4;
    const readUsage = GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST;
    const staging = this.#bufferPool.acquire(paddedSize, readUsage);
    try {
      const commandEncoder = this.device.createCommandEncoder();
      commandEncoder.copyBufferToBuffer(buffer, start, staging, 0, paddedSize);
      this.device.queue.submit([commandEncoder.finish()]);

      await mapAsyncRead(this.device, staging);
      const arrayBuffer = staging.getMappedRange();
      return new Uint8Array(arrayBuffer.slice(), 0, count);
    } finally {
      if (staging.mapState === "mapped") staging.unmap();
      this.#bufferPool.release(staging, paddedSize, readUsage);
    }
  }

  readSync(
    slot: Slot,
    start?: number,
    count?: number,
  ): Uint8Array<ArrayBuffer> {
    if (this.#batchEncoder) this.endBatch();
    const { buffer, size } = this.#getBuffer(slot);
    if (buffer === this.#reusableZsb) return new Uint8Array();
    if (start === undefined) start = 0;
    if (count === undefined) count = size - start;
    return this.syncReader.read(buffer, start, count);
  }

  #cachedShader(kernel: Kernel): ShaderInfo {
    const cacheKey = FpHash.hash(kernel);
    let result = this.#cachedShaderMap.get(cacheKey);
    if (!result) {
      result = pipelineSource(this.device, kernel);
      this.#cachedShaderMap.set(cacheKey, result);
    }
    return result;
  }

  async prepareKernel(kernel: Kernel): Promise<Executable<ShaderDispatch[]>> {
    const shader = this.#cachedShader(kernel);
    const pipeline = await this.pipelines.prepare(shader);
    return new Executable(kernel, [{ ...shader, pipeline }]);
  }

  prepareKernelSync(kernel: Kernel): Executable<ShaderDispatch[]> {
    const shader = this.#cachedShader(kernel);
    const pipeline = this.pipelines.prepareSync(shader);
    return new Executable(kernel, [{ ...shader, pipeline }]);
  }

  async prepareRoutine(
    routine: Routine,
  ): Promise<Executable<ShaderDispatch[]>> {
    const shaders = createRoutineShader(this.device, routine);
    const dispatches = await Promise.all(
      shaders.map(async (shader) => {
        const pipeline = await this.pipelines.prepare(shader);
        return { ...shader, pipeline };
      }),
    );
    return new Executable(routine, dispatches);
  }

  prepareRoutineSync(routine: Routine): Executable<ShaderDispatch[]> {
    const shaders = createRoutineShader(this.device, routine);
    const dispatches = shaders.map((shader) => {
      const pipeline = this.pipelines.prepareSync(shader);
      return { ...shader, pipeline };
    });
    return new Executable(routine, dispatches);
  }

  dispatch(
    exe: Executable<ShaderDispatch[]>,
    inputs: Slot[],
    outputs: Slot[],
  ): void {
    const inputBuffers = inputs.map((slot) => this.#getBuffer(slot).buffer);
    const outputBuffers = outputs.map((slot) => this.#getBuffer(slot).buffer);
    pipelineSubmit(
      this.device,
      exe,
      inputBuffers,
      outputBuffers,
      this.#bufferPool,
      this.#batchEncoder,
      this.#batchEncoder ? this.#batchDeferredDestroys : undefined,
      this.#batchEncoder ? this.#batchDeferredReleases : undefined,
      this.#bindGroupCache,
    );
  }

  beginBatch(): void {
    if (!this.#batchEncoder) {
      this.#batchEncoder = this.device.createCommandEncoder();
    }
  }

  endBatch(): void {
    const encoder = this.#batchEncoder;
    if (!encoder) return;
    this.#batchEncoder = null;
    try {
      this.device.queue.submit([encoder.finish()]);
    } finally {
      for (const b of this.#batchDeferredDestroys.splice(0)) b.destroy();
      for (const item of this.#batchDeferredReleases.splice(0)) {
        this.#bufferPool.release(item.buffer, item.size, item.usage);
      }
    }
  }

  /** Evict pooled GPUBuffers to reclaim GPU memory (e.g. on memory pressure). */
  releasePooledBuffers(targetBytes = 0): void {
    this.#bufferPool.trim(targetBytes);
    this.#bindGroupCache.clear();
  }

  /**
   * Reclaim compiled-cache references only after compilation and GPU work are
   * quiesced. WebGPU pipelines have no general destroy operation; clearing the
   * maps releases the backend's strong references without invalidating live
   * executables.
   */
  async releaseCompiledCaches(): Promise<void> {
    const pending = [...this.pipelines.inProgress.values()];
    if (pending.length) await Promise.allSettled(pending);
    this.pipelines.clear();
    this.releasePooledBuffers();
  }

  copySlice(
    src: Slot,
    srcOffset: number,
    dst: Slot,
    dstOffset: number,
    byteLength: number,
  ): void {
    if (byteLength === 0) return;
    const srcBuf = this.#getBuffer(src).buffer;
    const dstBuf = this.#getBuffer(dst).buffer;
    if (srcOffset % 4 !== 0 || dstOffset % 4 !== 0 || byteLength % 4 !== 0) {
      throw new Error(
        `WebGPU copySlice requires 4-byte aligned offsets and byteLength, got srcOffset=${srcOffset}, dstOffset=${dstOffset}, byteLength=${byteLength}`,
      );
    }
    const commandEncoder =
      this.#batchEncoder ?? this.device.createCommandEncoder();
    commandEncoder.copyBufferToBuffer(
      srcBuf,
      srcOffset,
      dstBuf,
      dstOffset,
      byteLength,
    );
    if (!this.#batchEncoder) {
      this.device.queue.submit([commandEncoder.finish()]);
    }
  }

  #getBuffer(slot: Slot): { buffer: GPUBuffer; size: number } {
    const buffer = this.buffers.get(slot);
    if (!buffer) throw new SlotError(slot);
    return { buffer: buffer.buffer, size: buffer.size };
  }

  #acquireBuffer(size: number): GPUBuffer {
    if (size > MAX_REUSABLE_BUFFER_BYTES) return this.#createBuffer(size);
    return this.#bufferPool.acquire(
      size,
      GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST,
    );
  }

  #releaseBuffer(buffer: GPUBuffer, size: number): void {
    this.#bufferPool.release(
      buffer,
      size,
      GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST,
    );
  }

  /**
   * Create a GPU buffer.
   *
   * By default, this creates a general-purpose buffer with the given size.
   *
   * - If `mapped` is true, initialize the buffer in mapped mode so that it can
   *   be populated with data from the CPU. (Call `.unmap()` later.)
   * - If `read` is true, create a staging buffer for returning data to CPU.
   *   (Call `.mapAsync()` later.)
   */
  #createBuffer(
    size: number,
    { mapped = false, read = false } = {},
  ): GPUBuffer {
    if (read && mapped) {
      throw new Error("mapped and read cannot both be true");
    }
    const buffer = this.device.createBuffer({
      size,
      usage: read
        ? GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
        : GPUBufferUsage.STORAGE |
          GPUBufferUsage.COPY_SRC |
          GPUBufferUsage.COPY_DST,
      mappedAtCreation: mapped,
    });
    return buffer;
  }
}

/**
 * Compiles an expression into WebGPU shader source code.
 *
 * Returns the shader source and the number of workgroups to dispatch along x
 * and y axes, to run the kernel.
 */
function pipelineSource(device: GPUDevice, kernel: Kernel): ShaderInfo {
  const nullaryKernel = nullaryKernelSource(device, kernel);
  if (nullaryKernel) return nullaryKernel;

  const tiledDot = tryCreateTiledDotShader(device, kernel);
  if (tiledDot) return tiledDot;

  const tune = tuneWebgpu(kernel);
  if (DEBUG >= 3) {
    console.info(`kernel.exp: ${kernel.exp}\ntune.exp: ${tune.exp}`);
  }

  const { nargs, reduction: re } = kernel;
  const args = Array.from({ length: nargs }, (_, i) => `in${i}`);

  const hasNonInputF16 =
    kernel.dtype === DType.Float16 ||
    re?.dtype === DType.Float16 ||
    [tune.exp, tune.epilogue].some(
      (e) =>
        e?.some(
          (n) => n.dtype === DType.Float16 && n.op !== AluOp.GlobalIndex,
        ) ?? false,
    );
  const usePackedF16 = !device.features.has("shader-f16") && !hasNonInputF16;
  const packedF16Args = new Set<number>();

  const groupCount = re ? (tune.size.groups ?? 1) : 1;
  const groupedReduction = Boolean(re && groupCount > 1);
  const useSubgroups =
    groupedReduction &&
    device.features.has("subgroups" as GPUFeatureName) &&
    re!.dtype !== DType.Bool &&
    (re!.op === AluOp.Add ||
      re!.op === AluOp.Mul ||
      re!.op === AluOp.Min ||
      re!.op === AluOp.Max);

  const wb = new WgslBuilder();
  wb.emitPreamble(
    device,
    [tune.exp, tune.epilogue],
    usePackedF16,
    useSubgroups,
  );

  const usedArgs: (DType | null)[] = Array.from({ length: nargs }, () => null);
  tune.exp.fold((exp) => {
    if (exp.op === AluOp.GlobalIndex) usedArgs[exp.arg[0]] = exp.dtype;
  });
  tune.epilogue?.fold((exp) => {
    if (exp.op === AluOp.GlobalIndex) usedArgs[exp.arg[0]] = exp.dtype;
  });

  // binding(0..n-1): input buffers
  // binding(n): output buffer
  for (let i = 0; i < nargs; i++) {
    // If not used, just assume float32, all that matters is size / alignment.
    let ty = dtypeToWgsl(usedArgs[i] ?? DType.Float32, true);
    if (usePackedF16 && usedArgs[i] === DType.Float16) {
      packedF16Args.add(i);
      ty = "u32";
    }
    wb.emit(
      `@group(0) @binding(${i}) var<storage, read> ${args[i]} : array<${ty}>;`,
    );
  }

  const resultTy = dtypeToWgsl(kernel.dtype, true);
  wb.emit(
    `@group(0) @binding(${nargs}) var<storage, read_write> result : array<${resultTy}>;`,
  );

  if (groupedReduction && tune.threadCount % groupCount !== 0) {
    throw new Error("WebGPU grouped reduction has invalid thread count");
  }
  if (groupedReduction && groupCount > device.limits.maxComputeWorkgroupSizeX) {
    throw new Error("WebGPU grouped reduction exceeds workgroup size limit");
  }
  const vec4Elementwise =
    !re &&
    !groupedReduction &&
    tune.threadCount >= 256 &&
    tune.threadCount % 4 === 0 &&
    !usePackedF16 &&
    !tune.exp.some(
      (e) =>
        e.op === AluOp.GlobalIndex &&
        !(e.src[0].op === AluOp.Special && e.src[0].arg[0] === "gidx"),
    );
  const dispatchThreads = vec4Elementwise
    ? tune.threadCount / 4
    : tune.threadCount;

  const workgroupSize = groupedReduction
    ? groupCount
    : findPow2(dispatchThreads, 256);

  // Determine grid size, may need to be 3D due to limits on X.
  // maxComputeWorkgroupsPerDimension ~ 65535, so we use 16384 when exceeded.
  const gridSize = groupedReduction
    ? tune.threadCount / groupCount
    : Math.ceil(dispatchThreads / workgroupSize);
  const [gridX, gridY] = calculateGrid(gridSize);

  if (groupedReduction) {
    const partialTy = dtypeToWgsl(re!.dtype);
    for (let i = 0; i < (tune.size.upcast ?? 1); i++) {
      wb.emit(
        `var<workgroup> partial${i}: array<${partialTy}, ${groupCount}>;`,
      );
    }
  }

  wb.emit("", `@compute @workgroup_size(${workgroupSize})`);
  if (groupedReduction) {
    wb.emit(
      "fn main(",
      wb.pushIndent,
      "@builtin(local_invocation_id) lid : vec3<u32>,",
      "@builtin(workgroup_id) wg_id : vec3<u32>,",
      ...(useSubgroups
        ? [
            "@builtin(subgroup_invocation_id) sg_id : u32,",
            "@builtin(subgroup_size) sg_size : u32,",
          ]
        : []),
      wb.popIndent,
      ") {",
      wb.pushIndent,
    );
    if (gridY === 1) {
      wb.emit(
        `if (wg_id.x >= ${gridSize}u) { return; }`,
        "let gidx: i32 = i32(wg_id.x);",
      );
    } else {
      wb.emit(
        `if (${gridX}u * wg_id.y + wg_id.x >= ${gridSize}u) { return; }`,
        `let gidx: i32 = i32(${gridX}u * wg_id.y + wg_id.x);`,
      );
    }
    wb.emit("let group: i32 = i32(lid.x);");
  } else {
    wb.emit(
      "fn main(@builtin(global_invocation_id) id : vec3<u32>) {",
      wb.pushIndent,
    );
    const idxVar = vec4Elementwise ? "baseIdx" : "gidx";
    if (gridY === 1) {
      wb.emit(
        `if (id.x >= ${dispatchThreads}) { return; }`,
        `let ${idxVar}: i32 = i32(id.x);`,
      );
    } else {
      const sizeX = gridX * workgroupSize;
      wb.emit(
        `if (${sizeX} * id.y + id.x >= ${dispatchThreads}) { return; }`,
        `let ${idxVar}: i32 = i32(${sizeX} * id.y + id.x);`,
      );
    }
  }

  wb.emitPhonyAssignments(args);

  const gen = new WgslExpCodegen(
    wb,
    args,
    packedF16Args.size > 0 ? packedF16Args : undefined,
  );
  if (!re) {
    if (vec4Elementwise) {
      for (let k = 0; k < 4; k++) {
        wb.emit("{", wb.pushIndent, `let gidx: i32 = baseIdx * 4 + ${k};`);
        gen.reset();
        gen.countReferences(tune.exp);
        let rhs = strip1(gen.run(tune.exp));
        if (resultTy !== dtypeToWgsl(tune.exp.dtype))
          rhs = `${resultTy}(${rhs})`;
        wb.emit(`result[gidx] = ${rhs};`, wb.popIndent, "}");
      }
    } else {
      gen.countReferences(tune.exp);
      let rhs = strip1(gen.run(tune.exp));
      if (resultTy !== dtypeToWgsl(tune.exp.dtype)) rhs = `${resultTy}(${rhs})`;
      wb.emit(`result[gidx] = ${rhs};`);
    }
  } else {
    const unroll = tune.size.unroll ?? 1;
    const upcast = tune.size.upcast ?? 1;

    const acc = [...Array(upcast)].map((_, i) => `acc${i}`);
    for (let i = 0; i < upcast; i++) {
      wb.emit(
        `var ${acc[i]}: ${dtypeToWgsl(re.dtype)} = ${constToWgsl(re.dtype, re.identity)};`,
      ); // Initialize accumulators.
    }

    wb.emit(
      `for (var ridx: i32 = 0; ridx < ${tune.size.reduce}; ridx++) {`,
      wb.pushIndent,
    );

    // Now generate (shared) expressions for each accumulator and unroll value.
    const exps: AluExp[][] = [];
    const cache = new Map<number, AluExp>();
    for (let up = 0; up < upcast; up++) {
      exps.push([]);
      for (let un = 0; un < unroll; un++) {
        const exp = tune.exp.substitute({
          upcast: AluExp.i32(up),
          unroll: AluExp.i32(un),
        });
        exps[up].push(exp.simplify(cache));
        gen.countReferences(exps[up][un]);
      }
    }

    // After references are counted, we can generate the code.
    const items = exps.map((ar) => ar.map((x) => gen.run(x)).map(strip1));
    for (let i = 0; i < upcast; i++) {
      let rhs = items[i][0];
      for (let j = 1; j < unroll; j++) {
        if (re.op === AluOp.Add) rhs = `${rhs} + ${items[i][j]}`;
        else if (re.op === AluOp.Mul) rhs = `${rhs} * ${items[i][j]}`;
        else if (re.op === AluOp.Min) {
          // For booleans, min is AND; for numerics, use min()
          rhs =
            re.dtype === DType.Bool
              ? `(${rhs} && ${items[i][j]})`
              : `min(${rhs}, ${items[i][j]})`;
        } else if (re.op === AluOp.Max) {
          // For booleans, max is OR; for numerics, use max()
          rhs =
            re.dtype === DType.Bool
              ? `(${rhs} || ${items[i][j]})`
              : `max(${rhs}, ${items[i][j]})`;
        } else throw new Error(`Unsupported reduction op: ${re.op}`);
      }
      if (re.op === AluOp.Add) wb.emit(`${acc[i]} += ${rhs};`);
      else if (re.op === AluOp.Mul) wb.emit(`${acc[i]} *= ${rhs};`);
      else if (re.op === AluOp.Min) {
        // For booleans, min is AND; for numerics, use min()
        if (re.dtype === DType.Bool)
          wb.emit(`${acc[i]} = ${acc[i]} && ${rhs};`);
        else wb.emit(`${acc[i]} = min(${acc[i]}, ${rhs});`);
      } else if (re.op === AluOp.Max) {
        // For booleans, max is OR; for numerics, use max()
        if (re.dtype === DType.Bool)
          wb.emit(`${acc[i]} = ${acc[i]} || ${rhs};`);
        else wb.emit(`${acc[i]} = max(${acc[i]}, ${rhs});`);
      } else throw new Error(`Unsupported reduction op: ${re.op}`);
    }
    wb.emit(wb.popIndent, "}");

    if (groupedReduction) {
      if (useSubgroups) {
        for (let i = 0; i < upcast; i++) {
          wb.emit(
            `let sgVal${i} = ${subgroupReduceOpWgsl(re.op, acc[i])};`,
            `if (sg_id == 0u) { partial${i}[lid.x / sg_size] = sgVal${i}; }`,
          );
        }
        wb.emit("workgroupBarrier();");
        wb.emit(`let numSubgroups: u32 = (u32(${groupCount}) + sg_size - 1u) / sg_size;`);
        // Subgroup operations require uniform control flow. Evaluate the lane
        // value and reduction for every lane; the existing lid.x == 0 output
        // guard below selects the single result write.
        const identityStr = constToWgsl(re.dtype, re.identity);
        for (let i = 0; i < upcast; i++) {
          wb.emit(
            `let laneVal${i} = select(${identityStr}, partial${i}[min(lid.x, ${groupCount - 1}u)], lid.x < numSubgroups);`,
            `${acc[i]} = ${subgroupReduceOpWgsl(re.op, `laneVal${i}`)};`,
          );
        }
      } else {
        for (let i = 0; i < upcast; i++)
          wb.emit(`partial${i}[lid.x] = ${acc[i]};`);
        wb.emit("workgroupBarrier();");
        for (let stride = groupCount / 2; stride >= 1; stride /= 2) {
          wb.emit(`if (lid.x < ${stride}u) {`, wb.pushIndent);
          for (let i = 0; i < upcast; i++) {
            wb.emit(
              `partial${i}[lid.x] = ${reduceOpWgsl(
                re.op,
                re.dtype,
                `partial${i}[lid.x]`,
                `partial${i}[lid.x + ${stride}u]`,
              )};`,
            );
          }
          wb.emit(wb.popIndent, "}", "workgroupBarrier();");
        }
      }
    }

    // Exited the reduction loop scope. Erase any local variables.
    gen.reset();

    const outputIdxExps: AluExp[] = [];
    const fusionExps: AluExp[] = [];
    for (let i = 0; i < upcast; i++) {
      const exp = tune.outputIdxExp.substitute({ upcast: AluExp.i32(i) });
      outputIdxExps.push(exp.simplify(cache));
      gen.countReferences(outputIdxExps[i]);
      fusionExps.push(
        tune
          .epilogue!.substitute({
            acc: AluExp.variable(re.dtype, acc[i]),
            upcast: AluExp.i32(i),
          })
          .simplify(cache),
      );
      gen.countReferences(fusionExps[i]);
    }
    if (groupedReduction) {
      wb.emit("if (lid.x == 0u) {", wb.pushIndent);
      if (!useSubgroups) {
        for (let i = 0; i < upcast; i++)
          wb.emit(`${acc[i]} = partial${i}[0u];`);
      }
    }
    for (let i = 0; i < upcast; i++) {
      const index = strip1(gen.run(outputIdxExps[i]));
      let rhs = strip1(gen.run(fusionExps[i]));
      if (resultTy !== dtypeToWgsl(fusionExps[i].dtype))
        rhs = `${resultTy}(${rhs})`;
      wb.emit(`result[${index}] = ${rhs};`);
    }
    if (groupedReduction) wb.emit(wb.popIndent, "}");
  }

  wb.emit(wb.popIndent, "}");
  return {
    code: wb.toString(),
    numInputs: nargs,
    numOutputs: 1,
    hasUniform: false,
    passes: [{ grid: [gridX, gridY] }],
  };
}

function pipelineSubmit(
  device: GPUDevice,
  exe: Executable<ShaderDispatch[]>,
  inputs: GPUBuffer[],
  outputs: GPUBuffer[],
  pool?: GPUBufferPool,
  batchEncoder?: GPUCommandEncoder | null,
  deferredDestroys?: GPUBuffer[],
  deferredReleases?: {
    buffer: GPUBuffer;
    size: number;
    usage: GPUBufferUsageFlags;
  }[],
  bindGroupCache?: BindGroupCache,
) {
  const { data: pipelines, source } = exe;
  const commandEncoder = batchEncoder ?? device.createCommandEncoder();
  const pooledUniforms: { buffer: GPUBuffer; size: number }[] = [];
  const ephemeralUniforms: GPUBuffer[] = [];
  const uniformUsage = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
  try {
    for (const { pipeline, ...shader } of pipelines) {
      if (
        inputs.length !== shader.numInputs ||
        outputs.length !== shader.numOutputs
      ) {
        throw new Error(
          `webgpu: expected ${shader.numInputs} inputs and ${shader.numOutputs} outputs, ` +
            `got ${inputs.length} inputs and ${outputs.length} outputs`,
        );
      }

      if (shader.clearOutputs) {
        for (const output of outputs) commandEncoder.clearBuffer(output);
      }

      const filteredPasses = shader.passes.filter(({ grid }) => prod(grid) > 0);
      if (filteredPasses.length === 0) continue; // No work to do.

      const skip = shader.skipInputBindings
        ? new Set(shader.skipInputBindings)
        : null;
      const slot = maybeAcquireTracingSlot(device);
      let bindGroup: GPUBindGroup;
      if (bindGroupCache) {
        bindGroup = bindGroupCache.getOrCreate(
          device,
          pipeline,
          inputs,
          outputs,
          skip,
        );
      } else {
        const entries: GPUBindGroupEntry[] = [];
        let binding = 0;
        for (let i = 0; i < inputs.length; i++) {
          if (skip?.has(i)) continue;
          entries.push({ binding: binding++, resource: { buffer: inputs[i] } });
        }
        for (const buffer of outputs) {
          entries.push({ binding: binding++, resource: { buffer } });
        }
        bindGroup = device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries,
        });
      }

      let uniformBindGroup: GPUBindGroup | null = null;
      let uniformAlignment = 0;
      if (shader.hasUniform) {
        // This shader requires uniforms, create a shared buffer with uniform
        // values for each pass of the shader (use dynamic offsets).
        const uniforms = filteredPasses.map(({ uniform }) => uniform!);
        const [uniformBuffer, alignment, totalSize] = combineUniforms(
          device,
          uniforms,
          pool,
        );
        if (shader.destroyUniformAfterSubmit) {
          ephemeralUniforms.push(uniformBuffer);
        } else if (pool) {
          pooledUniforms.push({ buffer: uniformBuffer, size: totalSize });
        }
        uniformAlignment = alignment;
        uniformBindGroup = device.createBindGroup({
          layout: pipeline.getBindGroupLayout(1),
          entries: [
            {
              binding: 0,
              resource: { buffer: uniformBuffer, size: alignment },
            },
          ],
        });
      }

      for (let i = 0; i < filteredPasses.length; i++) {
        const { grid } = filteredPasses[i];
        let timestampWrites: GPUComputePassTimestampWrites | undefined;
        if (slot) {
          const isFirst = i === 0;
          const isLast = i === filteredPasses.length - 1;
          if (isFirst || isLast) {
            timestampWrites = {
              querySet: slot.batch.querySet,
              ...(isFirst
                ? { beginningOfPassWriteIndex: slot.beginIndex }
                : {}),
              ...(isLast ? { endOfPassWriteIndex: slot.endIndex } : {}),
            };
          }
        }
        const passEncoder = commandEncoder.beginComputePass({
          timestampWrites,
        });
        passEncoder.setPipeline(pipeline);
        passEncoder.setBindGroup(0, bindGroup);
        if (uniformBindGroup)
          passEncoder.setBindGroup(1, uniformBindGroup, [i * uniformAlignment]);
        passEncoder.dispatchWorkgroups(grid[0], grid[1], grid[2] ?? 1);
        passEncoder.end();
      }

      if (slot) {
        recordTrace(device, slot, source, filteredPasses.length, shader.code);
      }
    }

    if (!batchEncoder) {
      device.queue.submit([commandEncoder.finish()]);
    }
  } finally {
    // Submitted commands retain their resources; destroy/release prevents retention leaks.
    if (batchEncoder) {
      if (deferredDestroys) deferredDestroys.push(...ephemeralUniforms);
      if (deferredReleases) {
        for (const { buffer, size } of pooledUniforms) {
          deferredReleases.push({ buffer, size, usage: uniformUsage });
        }
      }
    } else {
      for (const buffer of ephemeralUniforms) buffer.destroy();
      if (pool) {
        for (const { buffer, size } of pooledUniforms) {
          pool.release(buffer, size, uniformUsage);
        }
      }
    }
  }
}

function combineUniforms(
  device: GPUDevice,
  uniforms: Uint8Array<ArrayBuffer>[],
  pool?: GPUBufferPool,
): [GPUBuffer, number, number] {
  for (const buf of uniforms) {
    if (
      !buf ||
      buf.byteLength === 0 ||
      buf.byteLength !== uniforms[0].byteLength
    ) {
      throw new Error("webgpu: Uniform mismatch between shader passes");
    }
  }
  const minAlign = device.limits.minUniformBufferOffsetAlignment;
  const alignment = Math.ceil(uniforms[0].byteLength / minAlign) * minAlign;
  const totalSize = alignment * uniforms.length;
  if (pool) {
    const buffer = pool.acquire(
      totalSize,
      GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    );
    const data = new Uint8Array(totalSize);
    for (let i = 0; i < uniforms.length; i++)
      data.set(uniforms[i], i * alignment);
    device.queue.writeBuffer(buffer, 0, data);
    return [buffer, alignment, totalSize];
  }
  const buffer = device.createBuffer({
    size: totalSize,
    usage: GPUBufferUsage.UNIFORM,
    mappedAtCreation: true,
  });
  const bufferMapped = new Uint8Array(buffer.getMappedRange());
  for (let i = 0; i < uniforms.length; i++)
    bufferMapped.set(uniforms[i], i * alignment);
  buffer.unmap();
  return [buffer, alignment, totalSize];
}

/**
 * A cache for compiled GPU compute pipelines, keyed by the shader source.
 *
 * This supports both async compilation (recommended) and a synchronous variant.
 * If the pipeline is not in the cache, it will be compiled and added. For async
 * compilation, only one compilation will be in progress at a time for a given
 * shader source.
 */
class ShaderPipelineCache {
  cache: Map<string, GPUComputePipeline>;
  inProgress: Map<string, Promise<GPUComputePipeline>>;

  constructor(readonly device: GPUDevice) {
    this.cache = new Map();
    this.inProgress = new Map();
  }

  #getLayout(shader: ShaderInfo): GPUPipelineLayout {
    const boundInputs =
      shader.numInputs - (shader.skipInputBindings?.length ?? 0);
    if (
      boundInputs + shader.numOutputs >
      this.device.limits.maxStorageBuffersPerShaderStage
    ) {
      // This is a hard limit in WebGPU. All platforms have at least 8 storage
      // buffers per shader stage, and >99% support 10. If you pass more than this
      // many inputs then you risk running into this limit.
      const actual = boundInputs + shader.numOutputs;
      const max = this.device.limits.maxStorageBuffersPerShaderStage;
      throw new Error(
        `Too many buffers (${actual}) for WebGPU pipeline (max: ${max})`,
      );
    }
    const bindGroupLayouts: GPUBindGroupLayout[] = [
      this.device.createBindGroupLayout({
        entries: range(boundInputs + shader.numOutputs).map((i) => ({
          binding: i,
          visibility: GPUShaderStage.COMPUTE,
          buffer: {
            type: i < boundInputs ? "read-only-storage" : "storage",
          },
        })),
      }),
    ];
    if (shader.hasUniform) {
      bindGroupLayouts.push(
        this.device.createBindGroupLayout({
          entries: [
            {
              binding: 0,
              visibility: GPUShaderStage.COMPUTE,
              buffer: { type: "uniform", hasDynamicOffset: true },
            },
          ],
        }),
      );
    }
    return this.device.createPipelineLayout({ bindGroupLayouts });
  }

  async prepare(shader: ShaderInfo): Promise<GPUComputePipeline> {
    const existingPipeline = this.cache.get(shader.code);
    if (existingPipeline) return existingPipeline;

    const existingPromise = this.inProgress.get(shader.code);
    if (existingPromise) return await existingPromise;

    if (DEBUG >= 2) {
      console.info("=========== WebGPU shader ===========\n" + shader.code);
    }

    const shaderModule = this.device.createShaderModule({ code: shader.code });
    const promise = (async () => {
      this.device.pushErrorScope("validation");
      try {
        const pipeline = await this.device.createComputePipelineAsync({
          layout: this.#getLayout(shader),
          compute: {
            module: shaderModule,
            entryPoint: "main",
          },
        });
        await this.device.popErrorScope();
        return pipeline;
      } catch (_error: unknown) {
        // This can race with other compilations, but it shouldn't happen in
        // correct code. Any validation error here is a bug in `jax-js`.
        const scope = await this.device.popErrorScope();
        const emsg = await compileError(shaderModule, scope, shader.code);
        throw new Error(emsg);
      }
    })();
    this.inProgress.set(shader.code, promise);

    // This could race against getSync(), but it's okay since shader pipeline
    // creation is deterministic + idempotent.
    try {
      const pipeline = await promise;
      if (this.inProgress.get(shader.code) === promise) {
        this.inProgress.delete(shader.code);
        this.cache.set(shader.code, pipeline);
      }
      return pipeline;
    } finally {
      if (this.inProgress.get(shader.code) === promise) this.inProgress.delete(shader.code);
    }
  }

  prepareSync(shader: ShaderInfo): GPUComputePipeline {
    const existingPipeline = this.cache.get(shader.code);
    if (existingPipeline) return existingPipeline;

    if (DEBUG >= 2) {
      console.info("=========== WebGPU shader ===========\n" + shader.code);
    }

    const shaderModule = this.device.createShaderModule({ code: shader.code });
    this.device.pushErrorScope("validation");
    const pipeline = this.device.createComputePipeline({
      layout: this.#getLayout(shader),
      compute: {
        module: shaderModule,
        entryPoint: "main",
      },
    });
    this.device.popErrorScope().then(async (scope) => {
      // This happens asynchronously, so we can't throw here. But shader syntax
      // validation errors should never occur in correct code. Any issues here
      // reflect bugs in jax-js.
      if (scope !== null) {
        const emsg = await compileError(shaderModule, scope, shader.code);
        console.error(emsg);
      }
    });
    this.cache.set(shader.code, pipeline);
    return pipeline;
  }

  clear(): void {
    if (this.inProgress.size) throw new Error('Cannot clear WebGPU pipelines while compilation is pending');
    this.cache.clear();
  }
}

/** Gather information about a compilation error and format it. */
async function compileError(
  shaderModule: GPUShaderModule,
  scope: GPUError | null,
  code: string,
): Promise<string> {
  let message = `Failed to compile shader: ${scope ? scope.message : "(no error scope)"}`;
  const info = await shaderModule.getCompilationInfo();
  for (const msg of info.messages) {
    message += `\n  [${msg.type} at ${msg.lineNum}:${msg.linePos}] ${msg.message}`;
  }
  if (code) {
    message += `\n\n${code}`;
  }
  return message;
}
