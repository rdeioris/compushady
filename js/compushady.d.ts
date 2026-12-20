// Types of the compushady npm package (WebGPU compute with the Python module's API).

export * from './formats.js';
export * as formats from './formats.js';

export declare const HEAP_DEFAULT: 0;
export declare const HEAP_UPLOAD: 1;
export declare const HEAP_READBACK: 2;
export type HeapType = 0 | 1 | 2;

export declare const SAMPLER_FILTER_POINT: 0;
export declare const SAMPLER_FILTER_LINEAR: 1;
export declare const SAMPLER_ADDRESS_MODE_WRAP: 0;
export declare const SAMPLER_ADDRESS_MODE_MIRROR: 1;
export declare const SAMPLER_ADDRESS_MODE_CLAMP: 2;
export declare const SAMPLER_ADDRESS_MODE_BORDER: 3;
export declare const SAMPLER_BORDER_COLOR_TRANSPARENT_BLACK: 0;
export declare const SAMPLER_BORDER_COLOR_OPAQUE_BLACK: 1;
export declare const SAMPLER_BORDER_COLOR_OPAQUE_WHITE: 2;
export declare const PLANE_ALL: 0;
export declare const PLANE_DEPTH: 1;
export declare const PLANE_STENCIL: 2;
export declare const PLANE_Y: 3;
export declare const PLANE_UV: 4;
export type Plane = 0 | 1 | 2 | 3 | 4;
/** At most this many dynamic constant buffers per pipeline (`dynamicCbv`). */
export declare const MAX_DYNAMIC_CBV: 8;
/** Dynamic offsets (`CommandList.setDynamicOffsets`) are multiples of this. */
export declare const DYNAMIC_OFFSET_ALIGNMENT: 256;

export interface FormatCaps {
  sampled: boolean;
  filterable: boolean;
  storage: boolean;
  storageReadWrite: boolean;
  render: boolean;
  blend: boolean;
  depth: boolean;
  copy: boolean;
}
/** The sample counts a `Texture2D` of `format` can have on `device` (default: the current one):
 * 1, then those of 2, 4 and 8 it can be drawn into with (WebGPU: 4). */
export declare function getSampleCounts(format: number, device?: Device): number[];
/** What `format` can do on `device` (default: the current one). */
export declare function getFormatCaps(format: number, device?: Device): FormatCaps;

export interface SubresourceLayout {
  width: number;
  height: number;
  blocksWide: number;
  blocksHigh: number;
  blockSize: number;
  rowPitch: number;
  size: number;
}

export interface ViewOptions {
  mips?: [number, number];
  slices?: [number, number];
  format?: number;
  plane?: Plane;
  array?: boolean;
}

/** Bytes for uploads and push constants. */
export type BytesLike = ArrayBufferView | ArrayBuffer | ArrayLike<number> | string;

export interface InitOptions {
  /** URL, Response or bytes of `compushady_wasm_bg.wasm` (default: `dist/` next to the module). */
  wasm?: string | URL | Response | BufferSource | WebAssembly.Module;
  /** Fill `DeviceLost.report` when the current device is lost (default false; the first
   * `init` only). */
  breadcrumbs?: boolean;
  /** The browser API (default: WebGPU, WebGL2 where there is none; the first `init` only).
   * WebGL2 only rasterizes: no compute pipelines or UAVs. */
  backend?: 'webgpu' | 'webgl2';
}

/** Load the WebAssembly module and open the GPU; await it once before anything else. */
export declare function init(options?: InitOptions): Promise<Device>;

export interface RequestDeviceOptions {
  /** As in `init`, when the module is not loaded yet. */
  wasm?: InitOptions['wasm'];
  /** Fill `DeviceLost.report` when the device is lost (default false). */
  breadcrumbs?: boolean;
  /** As in `init`. */
  backend?: 'webgpu' | 'webgl2';
}

/** What the GPU was doing when the device was lost, with breadcrumbs (see `requestDevice`). */
export interface DeviceLostReport {
  /** Label of the command list that was executing ("" when unknown). */
  list: string;
  /** Debug groups entered and not left, outermost first. */
  openGroups: string[];
  lastCompleted: string | null;
  /** Always null on WebGPU. */
  faultAddress: bigint | null;
  faultResources: string[];
  details: string;
  /** The queue of `list` ('main' on WebGPU, whose one queue runs every kind of list). */
  queue: 'main' | 'compute' | 'copy';
}

/** The GPU device was lost (removed, hung, reset): every later call on it throws this. */
export declare class DeviceLost extends Error {
  constructor(message: string, reason: string, report: DeviceLostReport | null);
  readonly reason: string;
  /** Null unless the device was made with `init({breadcrumbs: true})` or
   * `requestDevice({breadcrumbs: true})`. */
  readonly report: DeviceLostReport | null;
}

/** A new device (not made current), on `options.backend` as in `init`. */
export declare function requestDevice(options?: RequestDeviceOptions): Promise<Device>;

/** Timestamp slots made by `Device.createTimestamps`. */
export declare class Timestamps {
  private constructor();
}
export declare function getCurrentDevice(): Device;
export declare function setCurrentDevice(device: Device): void;
export declare function getDiscoveredDevices(): Device[];
/** The backend of the current device ('webgpu' before `init`). */
export declare function getBackend(): { name: 'webgpu' | 'webgl2'; getShaderBinaryType(): 'spirv' };

export declare class Device {
  readonly name: string;
  readonly backend: string;
  /** Compute pipelines: false on WebGL2, which only rasterizes. */
  readonly compute: boolean;
  /** WebGPU validation errors collected since the last call. */
  debugMessages(): string[];
  /** A new, empty command list for a queue of `kind` (default `'main'`): a kind, or
   * `{ kind, reusable }`, where `reusable: true` makes a list that `finish()` closes for reuse. */
  createCommandList(options?: QueueKind | { kind?: QueueKind; reusable?: boolean }): CommandList;
  /** The device's queue of `kind`. WebGPU has one queue: the compute and copy queues alias it. */
  queue(kind: QueueKind): Queue;
  /** Resolves when the work submitted so far on every queue is done. */
  waitIdle(): Promise<void>;
  /** Compute lists run concurrently with the main queue (always false in browsers). */
  readonly hasAsyncCompute: boolean;
  /** Copy lists run concurrently with the main queue (always false in browsers). */
  readonly hasCopyQueue: boolean;
  /** Copy lists can write and resolve timestamps. */
  readonly hasCopyTimestamps: boolean;
  /** Whether reusable command lists work on this device. */
  readonly hasReusableLists: boolean;
  /** Pipelines take `dynamicCbv` (true on WebGPU). */
  readonly hasDynamicConstantBuffers: boolean;
  /** Pipelines read vertex buffers (`vertexBuffers`, `CommandList.setVertexBuffer`); true on WebGPU and WebGL2. */
  readonly hasVertexBuffers: boolean;
  /** What every buffer view offset (`Buffer.view`) is a multiple of (256 on WebGPU). */
  readonly minBufferViewOffsetAlignment: number;
  /** `count` timestamp slots for `CommandList.writeTimestamp`; throws Unsupported without `hasTimestamps` (browsers have none inside encoders). */
  createTimestamps(count: number): Timestamps;
  /** Nanoseconds per tick of resolved timestamps (0 without timestamps). */
  readonly timestampPeriodNs: number;
  readonly hasTimestamps: boolean;
  /** 64-bit integer atomics on storage buffers (always false in browsers). */
  readonly hasInt64Atomics: boolean;
  /** 64-bit integer atomics on group-shared memory too (always false in browsers). */
  readonly hasInt64AtomicsShared: boolean;
  /** The device was lost: every later call on it throws `DeviceLost`. */
  readonly isLost: boolean;
  /** Mark the device lost, as the GPU would (tests). */
  _debugLose(reason: string): void;
}

/** Completion of queued GPU work; `await fence` works too. */
export declare class Fence implements PromiseLike<void> {
  readonly done: boolean;
  wait(): Promise<void>;
  then<A = void, B = never>(onfulfilled?: ((value: void) => A | PromiseLike<A>) | null, onrejected?: ((reason: any) => B | PromiseLike<B>) | null): PromiseLike<A | B>;
}

/** Arguments of `copyTo` (Python names; camelCase works too). Zero means "whole resource". */
export interface CopyRegion {
  size?: number;
  src_offset?: number;
  dst_offset?: number;
  width?: number;
  height?: number;
  depth?: number;
  src_x?: number;
  src_y?: number;
  src_z?: number;
  dst_x?: number;
  dst_y?: number;
  dst_z?: number;
  src_slice?: number;
  dst_slice?: number;
  src_mip?: number;
  dst_mip?: number;
  src_plane?: Plane;
  dst_plane?: Plane;
  [camelCase: string]: number | undefined;
}

export declare abstract class Resource {
  readonly device: Device;
  /** Name the resource (capture tools, validation messages, device-lost reports). */
  setLabel(label: string): void;
  /** What `setLabel` set, or null. */
  readonly label: string | null;
  readonly size: number;
  readonly heapSize: number;
  readonly heapType: HeapType;
  readonly rowPitch: number;
  /** A view to bind (mips and slices as `[start, stop]`); views cannot be copied. */
  view(options?: ViewOptions): this;
  /** Size, blocks and row pitch of one mip and plane in a buffer (what `copyTo` uses). */
  planeLayout(mip?: number, plane?: Plane): SubresourceLayout;
  /** Queue a GPU copy (buffer↔buffer, buffer↔texture, texture↔texture). */
  copyTo(destination: Resource, region?: CopyRegion): void;
  copyToSubmit(destination: Resource, region?: CopyRegion): Fence;
  copyToAsync(destination: Resource, region?: CopyRegion): Promise<void>;
  /** Resolve this multisampled colour texture into `destination`, an ordinary `Texture2D` of the
   * same format and size. Depth and integer formats do not resolve. */
  resolveTo(destination: Resource): void;
  resolveToSubmit(destination: Resource): Fence;
  resolveToAsync(destination: Resource): Promise<void>;
}

export interface BufferOptions {
  heap_type?: HeapType;
  heapType?: HeapType;
  stride?: number;
  format?: number;
  device?: Device;
}

/** A range of a buffer (`Buffer.view`); zero means the buffer's (`size`: to the end). */
export interface BufferViewOptions {
  /** Byte offset: a multiple of `device.minBufferViewOffsetAlignment` and of the element size. */
  offset?: number;
  size?: number;
  /** Element size of a structured view. */
  stride?: number;
  /** Texel format of a typed view. */
  format?: number;
}

export declare class Buffer extends Resource {
  constructor(size: number, heapType?: HeapType, stride?: number, format?: number, device?: Device);
  constructor(size: number, options: BufferOptions);
  upload(data: BytesLike, offset?: number): void;
  upload2d(data: BytesLike, pitch: number, width: number, height: number, bytesPerPixel: number): void;
  uploadChunked(data: BytesLike, stride: number, filler: BytesLike): void;
  /** `size` bytes at `offset` (0 = up to the end) of an upload or readback buffer. */
  readback(size?: number, offset?: number): Promise<Uint8Array>;
  readback2d(pitch: number, width: number, height: number, bytesPerPixel: number): Promise<Uint8Array>;
  /** A range view to bind as CBV, SRV or UAV; it keeps the buffer alive and cannot be copied,
   * uploaded to or read back. */
  view(options?: BufferViewOptions): this;
}

export interface TextureOptions {
  slices?: number;
  mips?: number;
  mutable_format?: boolean;
  mutableFormat?: boolean;
  /** `Texture2D` only: samples per pixel (one of `getSampleCounts(format)`) of a multisampled
   * render or depth target, which is drawn into, read sample by sample and resolved
   * (`resolveTo`); it has one mip and one slice and takes no upload, readback, copy or UAV. */
  samples?: number;
  device?: Device;
}

export declare class Texture1D extends Resource {
  constructor(width: number, format: number, options?: TextureOptions);
  readonly width: number;
  readonly slices: number;
}

export declare class Texture2D extends Resource {
  constructor(width: number, height: number, format: number, options?: TextureOptions);
  readonly width: number;
  readonly height: number;
  readonly slices: number;
  readonly samples: number;
}

export declare class Texture3D extends Resource {
  constructor(width: number, height: number, depth: number, format: number, options?: { mips?: number; mutable_format?: boolean; mutableFormat?: boolean; device?: Device });
  readonly width: number;
  readonly height: number;
  readonly depth: number;
}

export interface SamplerOptions {
  address_mode_u?: number;
  address_mode_v?: number;
  address_mode_w?: number;
  filter_min?: number;
  filter_mag?: number;
  filter_mip?: number;
  anisotropy?: number;
  compare?: CompareOp;
  lod_min?: number;
  lod_max?: number;
  border?: number;
  addressModeU?: number;
  addressModeV?: number;
  addressModeW?: number;
  filterMin?: number;
  filterMag?: number;
  filterMip?: number;
  lodMin?: number;
  lodMax?: number;
  device?: Device;
}

export declare class Sampler {
  setLabel(label: string): void;
  constructor(addressModeU?: number, addressModeV?: number, addressModeW?: number, filterMin?: number, filterMag?: number, device?: Device);
  constructor(options: SamplerOptions);
}

export declare class Shader {
  /** The compiled blob (SPIR-V in compushady's binding model). */
  readonly code: Uint8Array;
}

export interface ShaderCompiler {
  /** `target` (a shader model like `'cs_6_0'`) is accepted as in Python and ignored (GLSL: `cs_*` only). */
  compile(source: string, entryPoint?: string, target?: string | null, device?: Device): Shader;
  /** @deprecated Pass the device fourth, after `target`. */
  compile(source: string, entryPoint: string, device: Device): Shader;
}

/** WGSL: resources are assigned to CBV/SRV/UAV/sampler slots in `@group/@binding` order. */
export declare const wgsl: ShaderCompiler;
/** GLSL compute shaders. */
export declare const glsl: ShaderCompiler;
export declare const spirv: { load(code: BytesLike): Shader };
export declare const shaders: { wgsl: ShaderCompiler; glsl: ShaderCompiler; spirv: typeof spirv };

export interface ComputeOptions {
  cbv?: Resource[];
  srv?: Resource[];
  uav?: Resource[];
  samplers?: Sampler[];
  push_size?: number;
  pushSize?: number;
  bindless?: boolean;
  max_bindless?: number;
  /** Window sizes in bytes of dynamic constant buffers, CBV slots `0..length` (offsets from
   * `CommandList.setDynamicOffsets`; one-shot calls read offset 0). */
  dynamic_cbv?: number[];
  dynamicCbv?: number[];
  device?: Device;
}

export declare class Compute {
  setLabel(label: string): void;
  constructor(shader: Shader, options?: ComputeOptions);
  readonly device: Device;
  /** Queue a dispatch of `x * y * z` thread groups (runs before any later readback). */
  dispatch(x: number, y: number, z: number, push?: BytesLike): void;
  dispatchSubmit(x: number, y: number, z: number, push?: BytesLike): Fence;
  dispatchAsync(x: number, y: number, z: number, push?: BytesLike): Promise<void>;
  dispatchIndirect(indirectBuffer: Buffer, offset?: number, push?: BytesLike): void;
  dispatchIndirectSubmit(indirectBuffer: Buffer, offset?: number, push?: BytesLike): Fence;
  dispatchIndirectAsync(indirectBuffer: Buffer, offset?: number, push?: BytesLike): Promise<void>;
  bindCbv(index: number, resource: Resource): void;
  bindSrv(index: number, resource: Resource): void;
  bindUav(index: number, resource: Resource): void;
}

export type BlendFactor = "zero" | "one" | "src" | "one-minus-src" | "src-alpha" | "one-minus-src-alpha" | "dst" | "one-minus-dst" | "dst-alpha" | "one-minus-dst-alpha" | "src-alpha-saturated" | "constant" | "one-minus-constant" | "src1" | "one-minus-src1" | "src1-alpha" | "one-minus-src1-alpha";
export type BlendOp = "add" | "subtract" | "reverse-subtract" | "min" | "max";
/** `src * srcFactor (op) dst * dstFactor`; the defaults (one, zero, add) do not blend. */
export interface BlendComponent { src?: BlendFactor; dst?: BlendFactor; op?: BlendOp }
/** Blending of one colour target; `writeMask` is R = 1, G = 2, B = 4, A = 8 (default 15). */
export interface BlendState { color?: BlendComponent; alpha?: BlendComponent; writeMask?: number }
export type CompareOp = "never" | "less" | "equal" | "less-equal" | "greater" | "not-equal" | "greater-equal" | "always";
/** Defaults: `less`, write on, no bias. */
export interface DepthState { compare?: CompareOp; write?: boolean; bias?: { constant?: number; slope?: number; clamp?: number } }
export type CullMode = "none" | "front" | "back";
export type Topology = "triangle-list" | "triangle-strip" | "line-list" | "line-strip" | "point-list";
export type IndexFormat = "u16" | "u32";
/** A vertex attribute format (WebGPU's GPUVertexFormat names). */
export type AttributeFormat =
  | "float32" | "float32x2" | "float32x3" | "float32x4" | "float16x2" | "float16x4"
  | "snorm16x2" | "snorm16x4" | "unorm16x2" | "unorm16x4" | "snorm8x4" | "unorm8x4" | "uint8x4"
  | "uint32" | "uint32x2" | "uint32x3" | "uint32x4" | "sint32" | "sint32x2" | "sint32x3" | "sint32x4";
/** One vertex shader input (`@location(location)`), `offset` bytes into each vertex (or instance). */
export interface VertexAttribute { location: number; format: AttributeFormat; offset?: number }
/** A vertex buffer slot: bytes from one vertex (or instance) to the next, and its attributes. */
export interface VertexBufferLayout { stride: number; perInstance?: boolean; attributes: VertexAttribute[] }
/** The kind of a queue and of the command lists submitted to it. */
export type QueueKind = "main" | "compute" | "copy";
/** What a render pass does with a target at the start: keep it, don't care, or clear to a value (`[r, g, b, a]` or a depth number). */
export type Load<T> = "load" | "dont-care" | T;

export interface RasterizerOptions extends ComputeOptions {
  /** Render targets (`@location(0..)` / `SV_Target0..`): 2D textures of the same size, up to 8. */
  rtv?: Texture2D[];
  /** Depth target: a `D32_FLOAT` texture (by default depth test less, with depth writes). */
  dsv?: Texture2D | null;
  /** Draw triangle edges only (when the adapter supports it). */
  wireframe?: boolean;
  /** Counter-clockwise triangles are front facing (default: clockwise). */
  ccw?: boolean;
  /** Formats of the colour targets (default: those of `rtv`); with no `rtv` the pipeline draws in `CommandList` render passes only. */
  rtvFormats?: number[];
  /** Format of the depth target (default: that of `dsv`). */
  dsvFormat?: number;
  /** Samples per pixel of the targets the pipeline draws into (default: those of `rtv`/`dsv`,
   * or 1 for a pipeline of formats). A render pass refuses a pipeline of another count. */
  samples?: number;
  /** One per colour target (default: no blending, all channels written). */
  blend?: BlendState[];
  depth?: DepthState;
  /** Default `"back"`. */
  cull?: CullMode;
  /** Default `"triangle-list"`. */
  topology?: Topology;
  /** One layout per vertex buffer slot (buffers set with `CommandList.setVertexBuffer`): the
   * pipeline then draws in render passes only. */
  vertexBuffers?: VertexBufferLayout[];
}

export interface RenderPassDesc {
  color: { view: Texture2D; load: Load<number[]>; store?: boolean }[];
  depth?: { view: Texture2D; load: Load<number>; store?: boolean; stencil?: 'load' | 'dont-care' | number };
}

export interface DrawIndexedOptions {
  instances?: number;
  firstIndex?: number;
  baseVertex?: number;
  firstInstance?: number;
  push?: BytesLike;
  /** Byte offset into the index buffer (a multiple of the index size). */
  offset?: number;
  /** Default `"u32"`. */
  format?: IndexFormat;
}

/**
 * Many operations recorded, then submitted as one unit; compushady inserts the barriers between
 * them. Each command uses the resources its pipeline is bound to when it is recorded. The list
 * cannot be used after `submit`. No ray tracing on WebGPU. A `reusable` list can instead be
 * closed with `finish()`, which returns a `RecordedList`. `kind` picks the queue the list runs
 * on (`submit()` sends it there); what a kind cannot record throws, and the list stays usable.
 */
export declare class CommandList {
  constructor(options?: Device | { device?: Device; reusable?: boolean; kind?: QueueKind });
  readonly device: Device;
  readonly kind: QueueKind;
  dispatch(compute: Compute, x: number, y: number, z: number, push?: BytesLike): void;
  dispatchIndirect(compute: Compute, indirectBuffer: Buffer, offset?: number, push?: BytesLike): void;
  draw(rasterizer: Rasterizer, numVertices: number, numInstances?: number, startVertex?: number, startInstance?: number, push?: BytesLike): void;
  drawIndirect(rasterizer: Rasterizer, indirectBuffer: Buffer, offset?: number, drawCount?: number, stride?: number, push?: BytesLike): void;
  clear(rasterizer: Rasterizer, color?: [number, number, number, number] | number[]): void;
  /** Open a render pass on up to 8 colour targets and an optional depth target (all of one size). */
  beginRender(desc: RenderPassDesc): void;
  endRender(): void;
  /** Byte offsets (multiples of 256, at most 8) of the dynamic constant buffers of the following
   * operations, one per `dynamicCbv` slot, until the next call. (There are no heap access
   * declarations: WebGPU has no descriptor heaps or bindless pipelines.) */
  setDynamicOffsets(offsets: ArrayLike<number>): void;
  /** Viewport in pixels of the open pass (depth range default 0 to 1). */
  setViewport(x: number, y: number, width: number, height: number, minDepth?: number, maxDepth?: number): void;
  setScissor(x: number, y: number, width: number, height: number): void;
  /** The colour of the `"constant"` blend factors. */
  setBlendConstant(color: number[]): void;
  setIndexBuffer(buffer: Buffer, offset?: number, format?: IndexFormat): void;
  /** The buffer of vertex buffer slot `slot` for the following draws of the pass, from `offset` bytes. */
  setVertexBuffer(slot: number, buffer: Buffer, offset?: number): void;
  drawIndexed(rasterizer: Rasterizer, indices: number, instances?: number, firstIndex?: number, baseVertex?: number, firstInstance?: number, push?: BytesLike): void;
  /** Indexed draws from 20 byte arguments (WebGPU has no draw counts: `drawCount` draws are issued). */
  drawIndexedIndirect(rasterizer: Rasterizer, args: Buffer, offset?: number, drawCount?: number, stride?: number, push?: BytesLike): void;
  /** `Resource.resolveTo`, recorded: outside render passes. */
  resolve(source: Resource, destination: Resource): void;
  copy(source: Resource, destination: Resource, region?: CopyRegion): void;
  /** Make the next use of each resource wait for everything recorded before it. */
  barrier(...resources: Resource[]): void;
  /** Record a timestamp in slot `index` of `queries` (not inside a render pass). */
  writeTimestamp(queries: Timestamps, index: number): void;
  /** Write slots `start` up to, not including, `stop` of `queries` as u64 ticks into `buffer` at
   * `offset` (a multiple of 8). */
  resolveTimestamps(queries: Timestamps, range: [start: number, stop: number], buffer: Buffer, offset?: number): void;
  /** Open a named debug group; close it with `popGroup`. */
  pushGroup(name: string): void;
  popGroup(): void;
  /** A named point in the list. */
  marker(name: string): void;
  setLabel(label: string): void;
  /** Submit the list to the queue of its kind; resolves when its work is done. */
  submit(): Promise<void>;
  /** Close a `reusable` list for reuse (the list cannot be used afterwards). */
  finish(): RecordedList;
}

/**
 * A list recorded once and submitted as often as needed. Each submission runs the commands as
 * recorded (push constants, copy regions, bindings); per-submission data goes through buffer and
 * texture contents. Browsers record the list again from its log at each submission.
 */
export declare class RecordedList {
  readonly device: Device;
  /** Submit once more; resolves when this submission's work is done (queued before it returns). */
  submit(): Promise<void>;
}

/** A graphics pipeline: no vertex buffers, y-up clip space. Triangle lists with back faces culled unless `topology`, `cull` and the other raster state options say otherwise. */
export declare class Rasterizer {
  setLabel(label: string): void;
  constructor(vs: Shader, ps: Shader, options?: RasterizerOptions);
  readonly device: Device;
  /** Queue a draw (runs before any later readback or present). */
  draw(numVertices: number, numInstances?: number, startVertex?: number, startInstance?: number, push?: BytesLike): void;
  drawSubmit(numVertices: number, numInstances?: number, startVertex?: number, startInstance?: number, push?: BytesLike): Fence;
  drawAsync(numVertices: number, numInstances?: number, startVertex?: number, startInstance?: number, push?: BytesLike): Promise<void>;
  /** Queue an indexed draw of `indices` indices of `indexBuffer`. */
  drawIndexed(indexBuffer: Buffer, indices: number, options?: DrawIndexedOptions): void;
  drawIndexedSubmit(indexBuffer: Buffer, indices: number, options?: DrawIndexedOptions): Fence;
  drawIndexedAsync(indexBuffer: Buffer, indices: number, options?: DrawIndexedOptions): Promise<void>;
  /** Queue a clear of the render targets to `color` (default transparent black) and of depth to 1. */
  clear(color?: [number, number, number, number] | number[]): void;
  clearSubmit(color?: [number, number, number, number] | number[]): Fence;
  bindCbv(index: number, resource: Resource): void;
  bindSrv(index: number, resource: Resource): void;
  bindUav(index: number, resource: Resource): void;
}

/** One of the device's queues (`Device.queue`); `CommandList.submit()` is the routed form. */
export declare class Queue {
  readonly device: Device;
  readonly kind: QueueKind;
  /** Submit a list made for this queue's kind (throws otherwise); await the fence for completion. */
  submit(list: CommandList): Fence;
  /** Submit a recorded list made for this queue's kind (throws otherwise, and it stays usable). */
  submitRecorded(recorded: RecordedList): Fence;
  /** Make later submissions on this queue wait for `fence` (nothing to do in browsers). */
  wait(fence: Fence): void;
  /** Nanoseconds per tick of timestamps written on this queue (0 where it cannot write them). */
  readonly timestampPeriodNs: number;
}

export declare class Swapchain {
  /** Present to a canvas; its current width/height is the swapchain size. */
  constructor(canvas: HTMLCanvasElement | OffscreenCanvas, format?: number, numBuffers?: number, device?: Device, colorSpace?: "srgb");
  readonly canvas: HTMLCanvasElement | OffscreenCanvas;
  /** Always "srgb" in the browser. */
  readonly colorSpace: "srgb";
  readonly width: number;
  readonly height: number;
  /** Copy `texture` to the canvas at `(x, y)`, converting its format when needed. */
  present(texture: Texture2D, x?: number, y?: number): void;
}
