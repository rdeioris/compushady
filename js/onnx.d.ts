// Types of compushady/onnx: ONNX vision models on the GPU.
import type { Buffer, CommandList, Device, Fence, Texture2D } from './compushady.js';

/** What the file says of an input or an output. */
export interface ValueInfo {
  name: string;
  /** ONNX's name of it: `'float'`, `'int64'`. */
  elementType: string;
  /** A string for a dimension the model leaves open; null when the file gives no shape. */
  shape: (number | string)[] | null;
}

export interface Operator {
  name: string;
  /** The version of its operator set; 0 when the file does not give it. */
  opset: number;
  /** How many nodes of the model are this operator. */
  count: number;
}

/** A parsed `.onnx` file. */
export declare class Model {
  constructor(source: ArrayBuffer | ArrayBufferView);
  get inputs(): ValueInfo[];
  get outputs(): ValueInfo[];
  get operators(): Operator[];
  /** Give the memory back now. Sessions made from the model keep working. */
  free(): void;
}

/** An input or an output of a `Session`. */
export declare class Tensor {
  private constructor();
  readonly name: string;
  readonly shape: number[];
  /** 32-bit floats in ONNX order. */
  readonly buffer: Buffer;
}

export interface SessionOptions {
  /** The shapes of the inputs whose dimensions the model leaves open. */
  shapes?: Record<string, ArrayLike<number>>;
  device?: Device;
}

/** A model compiled for a device. */
export declare class Session {
  constructor(model: Model, options?: SessionOptions);
  readonly device: Device;
  readonly inputs: Map<string, Tensor>;
  readonly outputs: Map<string, Tensor>;
  get kernelLabels(): string[];
  record(list: CommandList): void;
  run(): Fence;
  runArrays(arrays: Record<string, Float32Array>): Promise<Record<string, Float32Array>>;
  /** Give the pipelines, the weights and the inner buffers back now. */
  free(): void;
}

export type ChannelOrder = 'rgb' | 'bgr';

export interface TextureToTensorOptions {
  fit?: 'stretch' | 'letterbox';
  pad?: number;
  centered?: boolean;
  order?: ChannelOrder;
  mean?: ArrayLike<number>;
  std?: ArrayLike<number>;
}

export interface Placement {
  x: number;
  y: number;
  width: number;
  height: number;
}

/** A texture into an input: resized, normalised, one plane a channel. */
export declare class TextureToTensor {
  constructor(texture: Texture2D, tensor: Tensor, options?: TextureToTensorOptions);
  setTexture(texture: Texture2D): void;
  get placement(): Placement;
  texturePoint(x: number, y: number): [number, number];
  record(list: CommandList): void;
}

export interface TensorToTextureOptions {
  order?: ChannelOrder;
  scale?: ArrayLike<number>;
  offset?: ArrayLike<number>;
}

/** An output of 1, 3 or 4 channels into a texture of its size. */
export declare class TensorToTexture {
  constructor(tensor: Tensor, texture: Texture2D, options?: TensorToTextureOptions);
  setTexture(texture: Texture2D): void;
  record(list: CommandList): void;
}
