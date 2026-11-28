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

/** Bytes for uploads and push constants. */
export type BytesLike = ArrayBufferView | ArrayBuffer | ArrayLike<number> | string;

export interface InitOptions {
  /** URL, Response or bytes of `compushady_wasm_bg.wasm` (default: `dist/` next to the module). */
  wasm?: string | URL | Response | BufferSource | WebAssembly.Module;
}

/** Load the WebAssembly module and open the GPU; await it once before anything else. */
export declare function init(options?: InitOptions): Promise<Device>;
export declare function getCurrentDevice(): Device;
export declare function setCurrentDevice(device: Device): void;
export declare function getDiscoveredDevices(): Device[];
export declare function getBackend(): { name: 'wgpu'; getShaderBinaryType(): 'spirv' };

export declare class Device {
  readonly name: string;
  readonly backend: string;
  /** WebGPU validation errors collected since the last call. */
  debugMessages(): string[];
  /** A new, empty command list. */
  createCommandList(): CommandList;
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
  [camelCase: string]: number | undefined;
}

export declare abstract class Resource {
  readonly device: Device;
  readonly size: number;
  readonly heapSize: number;
  readonly heapType: HeapType;
  readonly rowPitch: number;
  /** Queue a GPU copy (buffer↔buffer, buffer↔texture, texture↔texture). */
  copyTo(destination: Resource, region?: CopyRegion): void;
  copyToSubmit(destination: Resource, region?: CopyRegion): Fence;
  copyToAsync(destination: Resource, region?: CopyRegion): Promise<void>;
}

export interface BufferOptions {
  heap_type?: HeapType;
  heapType?: HeapType;
  stride?: number;
  format?: number;
  device?: Device;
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
}

export interface TextureOptions {
  slices?: number;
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
}

export declare class Texture3D extends Resource {
  constructor(width: number, height: number, depth: number, format: number, options?: { device?: Device });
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
  device?: Device;
}

export declare class Sampler {
  constructor(addressModeU?: number, addressModeV?: number, addressModeW?: number, filterMin?: number, filterMag?: number, device?: Device);
  constructor(options: SamplerOptions);
}

export declare class Shader {
  /** The compiled blob (SPIR-V in compushady's binding model). */
  readonly code: Uint8Array;
}

export interface ShaderCompiler {
  compile(source: string, entryPoint?: string, device?: Device): Shader;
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
  device?: Device;
}

export declare class Compute {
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

export interface RasterizerOptions extends ComputeOptions {
  /** Render targets (`@location(0..)` / `SV_Target0..`): 2D textures of the same size, up to 8. */
  rtv?: Texture2D[];
  /** Depth target: a `D32_FLOAT` texture (depth test less, depth writes). */
  dsv?: Texture2D | null;
  /** Draw triangle edges only (when the adapter supports it). */
  wireframe?: boolean;
  /** Counter-clockwise triangles are front facing (default: clockwise). */
  ccw?: boolean;
}

/** A graphics pipeline: triangle lists, no vertex buffers, back faces culled, y-up clip space. */
/**
 * Many operations recorded, then submitted as one unit; compushady inserts the barriers between
 * them. Each command uses the resources its pipeline is bound to when it is recorded. The list
 * cannot be used after `submit`. No ray tracing on WebGPU.
 */
export declare class CommandList {
  constructor(device?: Device);
  readonly device: Device;
  dispatch(compute: Compute, x: number, y: number, z: number, push?: BytesLike): void;
  dispatchIndirect(compute: Compute, indirectBuffer: Buffer, offset?: number, push?: BytesLike): void;
  draw(rasterizer: Rasterizer, numVertices: number, numInstances?: number, startVertex?: number, startInstance?: number, push?: BytesLike): void;
  drawIndirect(rasterizer: Rasterizer, indirectBuffer: Buffer, offset?: number, drawCount?: number, stride?: number, push?: BytesLike): void;
  clear(rasterizer: Rasterizer, color?: [number, number, number, number] | number[]): void;
  copy(source: Resource, destination: Resource, region?: CopyRegion): void;
  /** Make the next use of each resource wait for everything recorded before it. */
  barrier(...resources: Resource[]): void;
  /** Submit the list; resolves when its work is done. */
  submit(): Promise<void>;
}

export declare class Rasterizer {
  constructor(vs: Shader, ps: Shader, options?: RasterizerOptions);
  readonly device: Device;
  /** Queue a draw (runs before any later readback or present). */
  draw(numVertices: number, numInstances?: number, startVertex?: number, startInstance?: number, push?: BytesLike): void;
  drawSubmit(numVertices: number, numInstances?: number, startVertex?: number, startInstance?: number, push?: BytesLike): Fence;
  drawAsync(numVertices: number, numInstances?: number, startVertex?: number, startInstance?: number, push?: BytesLike): Promise<void>;
  /** Queue a clear of the render targets to `color` (default transparent black) and of depth to 1. */
  clear(color?: [number, number, number, number] | number[]): void;
  clearSubmit(color?: [number, number, number, number] | number[]): Fence;
  bindCbv(index: number, resource: Resource): void;
  bindSrv(index: number, resource: Resource): void;
  bindUav(index: number, resource: Resource): void;
}

export declare class Swapchain {
  /** Present to a canvas; its current width/height is the swapchain size. */
  constructor(canvas: HTMLCanvasElement | OffscreenCanvas, format?: number, numBuffers?: number, device?: Device);
  readonly canvas: HTMLCanvasElement | OffscreenCanvas;
  readonly width: number;
  readonly height: number;
  /** Copy `texture` to the canvas at `(x, y)`, converting its format when needed. */
  present(texture: Texture2D, x?: number, y?: number): void;
}
