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
  /** Give the memory back now, for the next models: the memory of the WebAssembly module never
   * shrinks, and loading takes about twice the file's size of it. Sessions made from the model keep
   * working. The model cannot be used afterwards. */
  free(): void;
}

/** An input or an output of a `Session`. */
export declare class Tensor {
  private constructor();
  readonly name: string;
  readonly shape: number[];
  /** What the buffer holds: 32-bit floats, or 32-bit integers also where the model has int64. */
  readonly elementType: 'float' | 'int32';
  /** In ONNX order. */
  readonly buffer: Buffer;
}

export interface SessionOptions {
  /** The shapes of the inputs whose dimensions the model leaves open: `{ images: [1, 3, 640, 640] }`. */
  shapes?: Record<string, ArrayLike<number>> | ReadonlyMap<string, ArrayLike<number>>;
  /** The current device unless given. */
  device?: Device;
}

/** A model compiled for a device. */
export declare class Session {
  constructor(model: Model, options?: SessionOptions);
  readonly device: Device;
  readonly inputs: Map<string, Tensor>;
  readonly outputs: Map<string, Tensor>;
  /** One label for each dispatch, in order. */
  get kernelLabels(): string[];
  /** Append the model's dispatches to `list`. */
  record(list: CommandList): void;
  /** Queue a run on what the input buffers hold. */
  run(): void;
  /** `run` that returns a `Fence`: await it for completion. */
  runSubmit(): Fence;
  /** Run on an array for each input, by name: a `Float32Array`, or an `Int32Array` where
   * `elementType` is `'int32'`, and so for the outputs. They are typed as `Float32Array`: a model
   * with integer outputs passes the type argument, as `runArrays<{ next: Int32Array }>(...)`.
   * Calls may overlap. */
  runArrays<Outputs extends Record<string, Float32Array | Int32Array> = Record<string, Float32Array>>(
    arrays: Record<string, Float32Array | Int32Array>,
  ): Promise<Outputs>;
  /** Give the pipelines, the weights and the inner buffers back now. The buffers of `inputs` and
   * `outputs` stay. The session cannot be used afterwards. */
  free(): void;
}

export type ChannelOrder = 'rgb' | 'bgr';

export interface TextureToTensorOptions {
  /** `'letterbox'`: as large as the proportions allow, the rest filled with `pad`. The default is
   * `'stretch'`. */
  fit?: 'stretch' | 'letterbox';
  /** A value as the texture gives it, 0 to 1 for the UNORM formats: YOLO models take 114 / 255. The
   * default is 0. */
  pad?: number | null;
  /** A letterboxed picture is in the middle (the default), or at the top left. */
  centered?: boolean;
  /** The order of the input's channels, `'rgb'` unless given. */
  order?: ChannelOrder;
  /** 3 values: the input gets `(value - mean) / std` with the values of the texture, 0 to 1 for the
   * UNORM formats. The default is 0. */
  mean?: ArrayLike<number>;
  /** 3 values, 1 unless given: a model that wants 0 to 255 has a `std` of 1 / 255. */
  std?: ArrayLike<number>;
}

/** Where the picture is in the input, in the input's pixels. */
export interface Placement {
  x: number;
  y: number;
  width: number;
  height: number;
}

/** A texture into an input: resized, normalised, one plane a channel. */
export declare class TextureToTensor {
  constructor(texture: Texture2D, tensor: Tensor, options?: TextureToTensorOptions);
  /** Read another texture of the same size and format from now on. */
  setTexture(texture: Texture2D): void;
  /** All of the input unless letterboxed. */
  get placement(): Placement;
  /** The point of the texture, in its pixels, that is at (`x`, `y`) of the input. */
  texturePoint(x: number, y: number): [number, number];
  /** Append the pass to `list`, before `Session.record`. */
  record(list: CommandList): void;
}

export interface TensorToTextureOptions {
  /** The order of the tensor's channels, `'rgb'` unless given. */
  order?: ChannelOrder;
  /** 4 values, in the order of the tensor's channels: the texture gets `value * scale + offset`. The
   * default is 1. */
  scale?: ArrayLike<number>;
  /** 4 values, as `scale`. The default is 0. */
  offset?: ArrayLike<number>;
}

/** An output of 1, 3 or 4 channels into a texture of its size. */
export declare class TensorToTexture {
  constructor(tensor: Tensor, texture: Texture2D, options?: TensorToTextureOptions);
  /** Write another texture of the same size and format from now on. */
  setTexture(texture: Texture2D): void;
  /** Append the pass to `list`, after `Session.record`. */
  record(list: CommandList): void;
}
