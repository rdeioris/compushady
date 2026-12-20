import type { BytesLike, Shader } from '../compushady.js';
/** Precompiled SPIR-V following compushady's binding model. */
export declare function load(code: BytesLike): Shader;
